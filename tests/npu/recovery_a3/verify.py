# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Audit logs after process cleanup; never insert probes into a live production path."""

import json
import re
import sys
from pathlib import Path

from tests.e2e.recovery.recovery import save

ROOT = Path("/results/check")


def check_stage(case: str, record: dict, output_path: Path) -> None:
    profile = record["profile"]
    root = output_path / profile["name"]
    if record["status"] != "passed" or record["cleanup"] != {
        "forced": [],
        "errors": [],
    }:
        raise AssertionError(f"Stage failed or outer cleanup forced: {record}")
    logs = {s["name"]: root / "cold" / (s["name"] + ".log") for s in record["slots"]}
    transport = "PULL" if profile["pull"] else "PUSH"
    # Inspect both cold and replacement processes, including the historical
    # A3 MegaPull transport (not Persistent MegaFFN).
    paths = [*logs.values()]
    if case != "missing-ffn":
        for index, victims in enumerate(record["replacements"], 1):
            folder = root / f"{index}-{'-'.join(victims)}"
            paths.extend(folder / f"{name}.log" for name in victims)
    for path in paths:
        text = path.read_text(errors="replace")
        if not re.search(
            r"CAM version=v1 .+ backend=native .+ transport=" + transport + r"\b", text
        ):
            raise AssertionError(f"{path}: missing native CAM V1 {transport} startup")
    if case == "missing-ffn":
        return
    if record["completed"] != record["replacements"]:
        raise AssertionError(f"Missing round in {root}")
    check_rounds(case, record, root, logs)


def check_rounds(case: str, record: dict, root: Path, logs: dict[str, Path]) -> None:
    profile = record["profile"]
    if case == "push-multi" and (
        record["replacements"] != [["A0", "A1"], ["F0", "F1"], ["A1", "F1"]]
        or not record["stream_last"]
        or record["online_first"]
    ):
        raise AssertionError("Expected paired A, paired F, then loaded A+F faults")
    ranks = {}
    for slot in record["slots"]:
        is_a = slot["name"].startswith("A")
        start = (slot["offset"] or 0) * slot["tp"]
        if not is_a:
            start += sum(
                len(s["devices"]) for s in record["slots"] if s["name"].startswith("A")
            )
        graph = profile["attention_graph"] if is_a else profile["ffn_graph"]
        for rank in range(start, start + len(slot["devices"])):
            ranks[rank] = (slot["name"], "graph" if graph else "eager")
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
        if targets.keys() != logs.keys() or change in changes or store in stores:
            raise AssertionError(
                f"{path}: incomplete participants or reused change/store"
            )
        stores.add(store)
        changes.add(change)
        online = (
            index == 2 if case == "promotion" else index == 1 and record["online_first"]
        )
        expected = ["admission_closed", "ready"]
        if not (case == "promotion" and index == 1):
            expected.insert(0 if online else 1, "candidate")
        epochs: set[str] = set()
        old_epochs: set[str] = set()
        evidence = {}
        for name in logs:
            survivor = name not in victims
            if not survivor:
                logs[name] = path / f"{name}.log"
            text = logs[name].read_text(errors="replace")
            order = re.findall(
                rf"AFD change={change} stage=(admission_closed|candidate|ready)\b"
                r"(?: epoch=(\d+))?",
                text,
            )
            probes = re.findall(
                rf"AFD probe change={change} rank=(\d+) execution=(graph|eager)\b", text
            )
            retired = re.findall(
                rf"AFD retirement change={change} rank=(\d+) epoch=(\d+) "
                r"stage=released\b",
                text,
            )
            evidence[name] = dict(order=order, probes=probes, released=retired)
            save(path / "order.json", evidence)
            if survivor:
                if (
                    targets[name].get("pause", True) == online
                    or [phase for phase, _ in order] != expected
                ):
                    raise AssertionError(f"{name}: wrong pause or stage order: {order}")
                epochs.update(epoch for phase, epoch in order if phase == "candidate")
                old_epochs.update(epoch for _, epoch in retired)
            assigned = sorted(
                (str(r), mode) for r, (owner, mode) in ranks.items() if owner == name
            )
            if sorted(probes) != assigned:
                raise AssertionError(
                    f"{name}: rank probes {probes}, expected {assigned}"
                )
            if sorted(rank for rank, _ in retired) != (
                [r for r, _ in assigned] if survivor else []
            ):
                raise AssertionError(
                    f"{name}: unexpected old-group retirement: {retired}"
                )
        if (
            len(old_epochs) != 1
            or "0" in old_epochs
            or (previous and old_epochs != previous)
        ):
            raise AssertionError(
                f"{path}: inconsistent previous epoch {old_epochs}, expected {previous}"
            )
        seen_epochs.update(old_epochs)
        if "candidate" in expected and (
            len(epochs) != 1 or "" in epochs or "0" in epochs or epochs & seen_epochs
        ):
            raise AssertionError(f"{path}: inconsistent candidate epoch {epochs}")
        seen_epochs.update(epochs)
        previous = epochs


def main(case: str, output_path: Path = ROOT) -> None:
    report = json.loads((output_path / "run.json").read_bytes())
    summary = {"case_id": case, "passed": False}
    try:
        if (
            report["case_id"] != case
            or not report["acceptance_passed"]
            or not report["configuration"]
        ):
            raise AssertionError("Incomplete or wrong recovery report")
        if case == "missing-ffn" and report["isolated"] != ["A0", "A1", "F0"]:
            raise AssertionError("Not every survivor entered failed isolation")
        for record in report["configuration"]:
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
