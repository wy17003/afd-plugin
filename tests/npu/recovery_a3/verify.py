# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Cross-check CAM rank, PID, switch order and old-group lifetime after cleanup."""

import json
import re
import sys
from pathlib import Path

from tests.e2e.recovery.recovery import save
from tests.npu.recovery_a3.special import PROCESS, STARTUP

ROOT = Path("/results/check")
# Pinned vLLM's process managers, kill_process_tree and MP executor. A
# transport HUP, normal SIGTERM or "MPClient: complete" is not a kill record.
FORCED_SHUTDOWN = re.compile(
    r"\[shutdown\] (?:(?:Process|Subprocess) manager: force killing remaining "
    r"process(?:es count=[1-9]\d*| .+ pid \d+)|force killing sub process .+ pid \d+|"
    r"Executor: workers still running after SIGTERM; sending SIGKILL count=[1-9]\d*)\b"
)


def startup(path: Path, name: str, identity: dict, mp: bool) -> dict[str, str]:
    command = json.loads((path / f"{name}.launch.json").read_bytes())["command"]
    executor = command[command.index("--distributed-executor-backend") + 1]
    if executor != ("mp" if mp else "uni"):
        raise AssertionError(f"{path} {name}: unexpected executor {executor}")
    text = (path / f"{name}.log").read_text(errors="replace")
    matches = re.findall(STARTUP, text)
    role = "attention" if name.startswith("A") else "ffn"
    ranks = {"A0": ["0"], "A1": ["1"], "F0": ["2", "3"], "F1": ["4", "5"]}
    if (
        sorted((r, rank) for _, r, rank in matches) != [(role, r) for r in ranks[name]]
        or sorted(pid for pid, _, _ in matches) != sorted(identity["workers"])
        or mp != (identity["workers"].keys().isdisjoint(identity["engines"]))
    ):
        raise AssertionError(
            f"{path} {name}: wrong CAM rank or PID: {matches} {identity}"
        )
    return {rank: pid for pid, _, rank in matches}


def check_shutdown(root: Path, logs: dict[str, Path], identities: dict) -> None:
    evidence = {}
    for name, log in logs.items():
        text = log.read_text(errors="replace")
        exited = re.findall(
            PROCESS + r"\[shutdown\] EngineCore: exiting busy loop\b", text
        )
        evidence[name] = {
            "forced": [
                line for line in text.splitlines() if FORCED_SHUTDOWN.search(line)
            ],
            "missing_engine_exit": sorted(
                identities[name]["engines"].keys() - set(exited)
            ),
        }
    save(root / "shutdown.json", evidence)
    failures = {name: item for name, item in evidence.items() if any(item.values())}
    if failures:
        raise AssertionError(f"Forced or incomplete vLLM shutdown: {failures}")


def check_stage(case: str, record: dict, output_path: Path) -> None:
    root = output_path / record["profile"]["name"]
    if record["status"] != "passed" or record["cleanup"] != {
        "forced": [],
        "errors": [],
    }:
        raise AssertionError(f"Stage failed or outer cleanup forced: {record}")
    timeout = case == "online-timeout"
    expected = [["F0"], ["A1"]] if case == "uni-to-mp" else [["A1"]]
    if record["replacements"] != expected or record["replace"] == timeout:
        raise AssertionError(f"Wrong fault plan for {case}")
    if timeout:
        if record["isolated"] != ["A0", "F0", "F1"] or record["completed"]:
            raise AssertionError("Expected isolation, not successful replacement")
    elif record["completed"] != expected:
        raise AssertionError(f"Missing round in {root}")
    cold = root / "cold"
    identities = json.loads((cold / "processes.json").read_bytes())
    logs = {name: cold / f"{name}.log" for name in ("A0", "A1", "F0", "F1")}
    owners = {
        n: startup(cold, n, identities[n], case == "mp-survivor" and n == "F0")
        for n in logs
    }
    previous = None
    seen_epochs: set[str] = set()
    changes: set[str] = set()
    stores: set[tuple[str, int]] = set()
    for index, (victim,) in enumerate(expected, 1):
        path = root / f"{index}-{victim}"
        targets = json.loads((path / "targets.json").read_bytes())
        (change,) = {item["change_id"] for item in targets.values()}
        (store,) = {
            (item["target"]["host"], item["target"]["port"])
            for item in targets.values()
        }
        after = json.loads((path / "processes.json").read_bytes())
        if timeout:
            del logs[victim]
        else:
            logs[victim] = path / f"{victim}.log"
            owners[victim] = startup(path, victim, after[victim], victim == "F0")
        if (
            targets.keys() != logs.keys()
            or after.keys() != logs.keys()
            or change in changes
            or store in stores
        ):
            raise AssertionError(f"{path}: missing participants or reused change/store")
        stores.add(store)
        changes.add(change)
        online = victim == "A1"
        order = ["admission_closed", "ready"]
        order.insert(0 if online else 1, "candidate")
        epochs: set[str] = set()
        old_epochs: set[str] = set()
        evidence = {}
        for name, log in logs.items():
            survivor = name != victim
            text = log.read_text(errors="replace")
            stages = re.findall(
                rf"AFD change={change} stage=(\w+)(?: epoch=(\d+))?", text
            )
            probes = re.findall(
                PROCESS + rf"AFD probe change={change} rank=(\d+) execution=(\w+)", text
            )
            retired = re.findall(
                PROCESS + rf"AFD retirement change={change} rank=(\d+) epoch=(\d+) "
                r"stage=(\w+)",
                text,
            )
            evidence[name] = dict(order=stages, probes=probes, retirement=retired)
            save(path / "order.json", evidence)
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
            expected_pids = sorted((pid, rank) for rank, pid in owners[name].items())
            if sorted(probes) != [(pid, rank, "eager") for pid, rank in expected_pids]:
                raise AssertionError(f"{name}: wrong rank or worker in probe: {probes}")
            released = [(p, r, e) for p, r, e, phase in retired if phase == "released"]
            if sorted((p, r) for p, r, _ in released) != (
                expected_pids if survivor else []
            ):
                raise AssertionError(
                    f"{name}: unexpected old-group retirement: {retired}"
                )
            old_epochs.update(epoch for _, _, epoch in released)
        if timeout:
            break
        if (
            len(old_epochs) != 1
            or "0" in old_epochs
            or (previous and old_epochs != previous)
        ):
            raise AssertionError(
                f"{path}: previous epoch {old_epochs}, expected {previous}"
            )
        seen_epochs.update(old_epochs)
        if len(epochs) != 1 or "" in epochs or "0" in epochs or epochs & seen_epochs:
            raise AssertionError(f"{path}: inconsistent candidate epoch {epochs}")
        previous = epochs
        seen_epochs.update(epochs)
    # The final generation map excludes every injected victim and includes
    # its replacement (if any). Only these processes undergo normal cleanup.
    check_shutdown(root, logs, after)
    if timeout:
        (change,) = changes
        marker = f"AFD online expiry change={change} rank=0 stage=cancel_issued"
        if logs["A0"].read_text(errors="replace").count(marker) != 1:
            raise AssertionError("Expected one local A0 CAM cancellation on expiry")


def main(case: str, output_path: Path = ROOT) -> None:
    report = json.loads((output_path / "run.json").read_bytes())
    summary = {"case_id": case, "passed": False}
    try:
        if report["case_id"] != case or not report["acceptance_passed"]:
            raise AssertionError("Incomplete or wrong recovery report")
        (record,) = report["configuration"]
        check_stage(case, record, output_path)
        summary["passed"] = True
    except BaseException as exc:
        summary["error"] = repr(exc)
        raise
    finally:
        save(output_path / "audit.json", summary)
    print(summary)


if __name__ == "__main__":
    main(sys.argv[1])
