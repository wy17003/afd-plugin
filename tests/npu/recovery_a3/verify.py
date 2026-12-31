# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Cross-check CAM rank, PID, switch order and old-group lifetime after cleanup."""

import json
import re
from pathlib import Path

from tests.e2e.recovery.config import ATTENTION_REPLICAS, FFN_RANKS
from tests.e2e.recovery.recovery import save
from tests.npu.recovery_a3.special import PROCESS, STARTUP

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
    mp = slot["tp"] > 1 or (name == "F0" and generation == "replacement")
    launch = json.loads((path / f"{name}.launch.json").read_bytes())
    command = launch["command"]
    if profile["global_dp"]:
        afd = json.loads(command[-1])["afd"]
        if (
            launch["plugins"] != "ascend,afd"
            or launch["task_queue"] != "1"
            or {"ep_rank_offset", "dp_rank_offset", "change_id", "control_timeout_s"}
            & afd.keys()
        ):
            raise AssertionError(f"{name}: unexpected recovery controls")
    elif "afd_recovery" not in launch["plugins"].split(","):
        raise AssertionError(f"{name}: missing endpoint plugin")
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
    if not attention:
        # resolve_ffn_mode rejects mismatched plans rather than falling back.
        # The runner's module logger is not enabled on all vLLM installations.
        full = profile["ffn_graph"]
        if ("--enforce-eager" in command) == full:
            raise AssertionError(f"{name}: incorrect FFN launch mode")
        if full:
            config = json.loads(command[command.index("--compilation-config") + 1])
            if config["cudagraph_mode"] != "FULL":
                raise AssertionError(f"{name}: expected FFN FULL")
        mode = "full" if full else "eager"
        for requested, actual in re.findall(
            r"Async FFN requested=(\w+) mode=(\w+)", text
        ):
            if requested != mode or actual != mode:
                raise AssertionError(f"{name}: {requested=} {actual=}")
    matches = re.findall(STARTUP, text)
    role = "attention" if attention else "ffn"
    transport = "PULL" if profile["pull"] else "PUSH"
    first = (slot["offset"] or 0) * slot["tp"] + (0 if attention else attention_ranks)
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


def audit(root: Path, record: dict) -> list[str]:
    profile = record["profile"]
    expected = [] if profile["global_dp"] else [("F0",), ("A1",)]
    if list(record["replacements"]) != expected or record["completed"] != expected:
        raise AssertionError("Incomplete or unexpected replacement sequence")
    slots = {slot["name"]: slot for slot in record["slots"]}
    attention_ranks = ATTENTION_REPLICAS
    cold = root / "cold"
    identities = json.loads((cold / "processes.json").read_bytes())
    names = ("A", "F") if profile["global_dp"] else ("A0", "A1", "F0", "F1")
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
        path = root / f"{index}-{'-'.join(victims)}"
        targets = json.loads((path / "targets.json").read_bytes())
        (change,) = {item["change_id"] for item in targets.values()}
        (store,) = {
            (item["target"]["host"], item["target"]["port"])
            for item in targets.values()
        }
        after = json.loads((path / "processes.json").read_bytes())
        for victim in victims:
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
        online = index == 2
        order = ["admission_closed", "ready"]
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
            if history != {(pid, rank): phases for rank, pid in owners[name].items()}:
                raise AssertionError(
                    f"{path} {name}: wrong rank/worker lifecycle: {history}"
                )
            if survivor and targets[name].get("pause", True) == online:
                raise AssertionError(f"{name}: wrong pause flag")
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
        seen_epochs.update(old_epochs)
        if len(epochs) != 1 or "" in epochs or "0" in epochs or epochs & seen_epochs:
            raise AssertionError(f"{path}: inconsistent candidate epoch {epochs}")
        previous = epochs
        seen_epochs.update(epochs)
    # The final generation map excludes every injected victim and includes
    # its replacement (if any). Only these processes undergo normal cleanup.
    save(root / "ranks.json", owners)
    return check_shutdown(root, logs, identities, profile["ffn_graph"])
