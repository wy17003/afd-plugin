# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Cross-check CAM rank, PID, switch order and old-group lifetime after cleanup."""

import json
import re
import sys
from pathlib import Path

from tests.e2e.recovery.config import ATTENTION_REPLICAS, FFN_RANKS
from tests.e2e.recovery.recovery import save
from tests.npu.recovery_a3.special import MP_OPT_IN, PROCESS, STARTUP

ROOT = Path("/results/check")
# Pinned vLLM's process managers, kill_process_tree and MP executor. A
# transport HUP, normal SIGTERM or "MPClient: complete" is not a kill record.
FORCED_SHUTDOWN = re.compile(
    r"\[shutdown\] (?:(?:Process|Subprocess) manager: force killing remaining "
    r"process(?:es count=[1-9]\d*| .+ pid \d+)|force killing sub process .+ pid \d+|"
    r"Executor: workers still running after SIGTERM; sending SIGKILL count=[1-9]\d*)\b"
)


def startup(
    path: Path, slot: dict, identity: dict, profile: dict, attention_ranks: int
) -> dict[str, str]:
    name = slot["name"]
    attention = name.startswith("A")
    generation = "cold" if path.name == "cold" else "replacement"
    mp = slot["tp"] > 1 or (name == "F0" and profile["mp_at"] == generation)
    command = json.loads((path / f"{name}.launch.json").read_bytes())["command"]
    executor = command[command.index("--distributed-executor-backend") + 1]
    if executor != ("mp" if mp else "uni"):
        raise AssertionError(f"{path} {name}: unexpected executor {executor}")
    if attention:
        config = json.loads(command[command.index("--additional-config") + 1])
        if (
            ("--enable-dbo" in command) != profile["dbo"]
            or ("--async-scheduling" in command) != profile["async_scheduling"]
            or config.get("enable_flashcomm1", False) != profile["sp"]
            or ("--speculative-config" in command) != profile["dspark"]
        ):
            raise AssertionError(f"{path} {name}: wrong Attention execution options")
    text = (path / f"{name}.log").read_text(errors="replace")
    matches = re.findall(STARTUP, text)
    role = "attention" if attention else "ffn"
    transport = "PULL" if profile["pull"] else "PUSH"
    first = slot["offset"] * slot["tp"] + (0 if attention else attention_ranks)
    width = len(slot["devices"])
    ranks = range(first, first + width)
    engines, workers = identity["engines"], identity["workers"]
    if (
        sorted((r, int(rank), t) for _, r, rank, t in matches)
        != [(role, rank, transport) for rank in ranks]
        or sorted(pid for pid, *_ in matches) != sorted(workers)
        or len(engines) * slot["tp"] != width
        or (not workers.keys().isdisjoint(engines) if mp else workers != engines)
    ):
        raise AssertionError(
            f"{path} {name}: wrong CAM rank or PID: {matches} {identity}"
        )
    return {rank: pid for pid, _, rank, _ in matches}


def check_shutdown(
    root: Path, logs: dict[str, Path], identities: dict, ffn_graph: bool
) -> list[str]:
    evidence = {}
    known = []
    for name, log in logs.items():
        text = log.read_text(errors="replace")
        exited = re.findall(
            PROCESS + r"\[shutdown\] EngineCore: exiting busy loop\b", text
        )
        forced = [line for line in text.splitlines() if FORCED_SHUTDOWN.search(line)]
        engines = identities[name]["engines"]
        missing = sorted(engines.keys() - set(exited))
        evidence[name] = {"forced": forced, "missing_engine_exit": missing}
        # Historical FULL teardown: the API manager reaps *UniProc* FFN
        # engines after they leave the loop. Never exempt a new MP incident.
        manager = "Process manager: force killing remaining"
        reaped = re.findall(
            rf"{manager} process EngineCore_DP\d+ pid (\d+)\b", "\n".join(forced)
        )
        if (
            ffn_graph
            and name.startswith("F")
            and not missing
            and engines == identities[name]["workers"]
            and len(forced) == len(engines) + 1
            and forced[0].endswith(f"{manager} processes count={len(engines)}")
            and set(reaped) == engines.keys()
            and text.rfind("EngineCore: exiting busy loop") < text.index(forced[0])
        ):
            known.append(name)
    save(root / "shutdown.json", evidence)
    failures = {
        name: item
        for name, item in evidence.items()
        if name not in known and any(item.values())
    }
    if failures:
        raise AssertionError(f"Forced or incomplete vLLM shutdown: {failures}")
    return known


def check_plan(case: str, record: dict) -> None:
    profile = record["profile"]
    if record["status"] != "passed" or record["cleanup"] != {
        "forced": [],
        "errors": [],
    }:
        raise AssertionError(f"Stage failed or outer cleanup forced: {record}")
    timeout = case == "online-timeout"
    rotate = case == "mp-push-sp"
    expected = {
        "mp-push-sp": [[]],
        "uni-to-mp": [["F0"], ["A1"]],
        "promotion": [["F0"], ["A1"], ["F1"]],
        "pull-tp2": [["A1"], ["F1"]],
        "push-multi": [["A1", "F1"]],
    }.get(case, [["A1"]])
    trial = case.startswith("mp-") or case == "uni-to-mp"
    mp_at = "cold" if case.startswith("mp-") or case == "promotion" else None
    if case == "uni-to-mp":
        mp_at = "replacement"
    tp1 = case in {"promotion", "mp-survivor", "uni-to-mp", "online-timeout"}
    decode = case in {"mp-push-sp", "mp-dspark-tp2"}
    if (
        record["replacements"] != expected
        or record["replace"] == (timeout or rotate)
        or record["online_replacement"]
        != ([] if rotate or case == "push-multi" else ["A1"])
        or record.get("stream_last", False)
        != (case in {"promotion", "pull-tp2", "push-multi"})
        or profile["mp_at"] != mp_at
        or record["environment"][MP_OPT_IN] != str(int(trial))
        or profile["tp"] != (1 if tp1 else 2)
        or profile["attention_graph"] != ("FULL_DECODE_ONLY" if decode else None)
        or profile["ffn_graph"] != (decode or case == "mp-dbo-async")
        or profile["pull"] != case.endswith("pull-tp2")
        or profile["dbo"] != (case == "mp-dbo-async")
        or profile["async_scheduling"] != profile["dbo"]
        or profile["dspark"] != (case == "mp-dspark-tp2")
        or profile["sp"] != (case == "mp-push-sp")
    ):
        raise AssertionError(f"Wrong fault plan for {case}")
    if timeout:
        if record["isolated"] != ["A0", "F0", "F1"] or record["completed"]:
            raise AssertionError("Expected isolation, not successful replacement")
    elif record["completed"] != expected:
        raise AssertionError(f"Missing round in {case}")


def check_stage(case: str, record: dict, output_path: Path) -> list[str]:
    profile = record["profile"]
    root = output_path / profile["name"]
    timeout = case == "online-timeout"
    cold = root / "cold"
    if case == "promotion":
        denied = json.loads((cold / "online-denied.json").read_bytes())
        if denied["code"] != 409 or denied["query_code"] != 404:
            raise AssertionError("Expected cold MP rejection without a recorded change")
    slots = {slot["name"]: slot for slot in record["slots"]}
    attention_ranks = ATTENTION_REPLICAS * profile["tp"]
    identities = json.loads((cold / "processes.json").read_bytes())
    names = ("A0", "F0", "F1") if profile["sp"] else ("A0", "A1", "F0", "F1")
    if slots.keys() != set(names) or identities.keys() != slots.keys():
        raise AssertionError("Unexpected cold service layout")
    logs = {name: cold / f"{name}.log" for name in names}
    owners = {
        n: startup(cold, slots[n], identities[n], profile, attention_ranks)
        for n in logs
    }
    if sorted(int(r) for ranks in owners.values() for r in ranks) != list(
        range(attention_ranks + FFN_RANKS)
    ):
        raise AssertionError("CAM ranks do not cover the expected A/F topology")
    previous = None
    seen_epochs: set[str] = set()
    changes: set[str] = set()
    stores: set[tuple[str, int]] = set()
    for index, victims in enumerate(record["replacements"], 1):
        path = root / f"{index}-{'-'.join(victims) or 'rotate'}"
        targets = json.loads((path / "targets.json").read_bytes())
        (change,) = {item["change_id"] for item in targets.values()}
        (store,) = {
            (item["target"]["host"], item["target"]["port"])
            for item in targets.values()
        }
        after = json.loads((path / "processes.json").read_bytes())
        for victim in victims:
            if timeout:
                del logs[victim]
                continue
            logs[victim] = path / f"{victim}.log"
            owners[victim] = startup(
                path, slots[victim], after[victim], profile, attention_ranks
            )
        if (
            targets.keys() != logs.keys()
            or after.keys() != logs.keys()
            or change in changes
            or store in stores
        ):
            raise AssertionError(f"{path}: missing participants or reused change/store")
        stores.add(store)
        changes.add(change)
        online = victims == record["online_replacement"]
        order = ["admission_closed", "ready"]
        if case != "promotion" or index != 1:
            order.insert(0 if online else 1, "candidate")
        epochs: set[str] = set()
        old_epochs: set[str] = set()
        evidence = {}
        for name, log in logs.items():
            survivor = name not in victims
            if survivor and identities[name] != after[name]:
                raise AssertionError(f"{path}: changed survivor identity: {name}")
            text = log.read_text(errors="replace")
            stages = re.findall(
                rf"AFD change={change} stage=(\w+)(?: epoch=(\d+))?", text
            )
            # Each PID must drain and release its own old CAM group before
            # verifying the new one. Different ranks can log in any order.
            events = re.findall(
                PROCESS + rf"AFD (?:retirement|probe) change={change} rank=(\d+) "
                r"(?:epoch=(\d+) stage=(\w+)|execution=(\w+))",
                text,
            )
            history: dict[tuple[str, str], list[str]] = {}
            for pid, rank, epoch, phase, mode in events:
                history.setdefault((pid, rank), []).append(phase or mode)
                if epoch:
                    old_epochs.add(epoch)
            evidence[name] = dict(order=stages, events=events)
            save(path / "order.json", evidence)
            graph = profile["attention_graph" if name.startswith("A") else "ffn_graph"]
            phases = ["prepared", "destroying", "released"] if survivor else []
            phases.append("graph" if graph else "eager")
            if timeout:
                phases = ["retained"]
            if history != {(pid, rank): phases for rank, pid in owners[name].items()}:
                raise AssertionError(
                    f"{path} {name}: wrong rank/worker lifecycle: {history}"
                )
            if survivor and targets[name].get("pause", True) == online:
                raise AssertionError(f"{name}: wrong pause flag")
            if timeout:
                if (
                    any(phase in ("candidate", "ready") for phase, _ in stages)
                    or f"AFD probe change={change} " in text
                    or re.search(
                        rf"AFD retirement change={change} .*stage=(?!retained\b)", text
                    )
                    or (
                        name == "A0"
                        and (
                            f"AFD change={change} stage=failed reason=deadline"
                            not in text
                            or any(phase == "admission_closed" for phase, _ in stages)
                        )
                    )
                ):
                    raise AssertionError(
                        f"{name}: not a safe online timeout: {evidence[name]}"
                    )
                continue
            if [phase for phase, _ in stages] != (order if survivor else ["ready"]):
                raise AssertionError(f"{name}: wrong stage order: {stages}")
            epochs.update(epoch for phase, epoch in stages if phase == "candidate")
        identities = after
        if (
            len(old_epochs) != 1
            or "0" in old_epochs
            or (previous and old_epochs != previous)
            or (not previous and old_epochs & seen_epochs)
        ):
            raise AssertionError(
                f"{path}: previous epoch {old_epochs}, expected {previous}"
            )
        if timeout:
            break
        seen_epochs.update(old_epochs)
        if "candidate" in order and (
            len(epochs) != 1 or "" in epochs or "0" in epochs or epochs & seen_epochs
        ):
            raise AssertionError(f"{path}: inconsistent candidate epoch {epochs}")
        previous = epochs
        seen_epochs.update(epochs)
    # The final generation map excludes every injected victim and includes
    # its replacement (if any). Only these processes undergo normal cleanup.
    known = check_shutdown(root, logs, identities, profile["ffn_graph"])
    if timeout:
        (change,) = changes
        marker = f"AFD online expiry change={change} rank=0 stage=cancel_issued"
        if logs["A0"].read_text(errors="replace").count(marker) != 1:
            raise AssertionError("Expected one local A0 CAM cancellation on expiry")
    return known


def main(case: str, output_path: Path = ROOT) -> None:
    report = json.loads((output_path / "run.json").read_bytes())
    summary = {"case_id": case, "passed": False}
    try:
        if report["case_id"] != case or not report["acceptance_passed"]:
            raise AssertionError("Incomplete or wrong recovery report")
        (record,) = report["configuration"]
        check_plan(case, record)
        summary["full_ffn_forced"] = check_stage(case, record, output_path)
        summary["passed"] = True
    except BaseException as exc:
        summary["error"] = repr(exc)
        raise
    finally:
        save(output_path / "audit.json", summary)
    print(summary)


if __name__ == "__main__":
    main(sys.argv[1])
