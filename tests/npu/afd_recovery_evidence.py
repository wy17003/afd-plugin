# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Opt-in A3 evidence. Imported before torch; also usable offline on a CPU host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from contextlib import contextmanager
from functools import wraps
from importlib.machinery import PathFinder
from pathlib import Path

RESULTS = Path("/results")
SOCKET_INTERVAL = 0.25
TP_WIDTH = 2
ATTENTION_MODULE = "afd_plugin.v1.worker.npu.attention_worker"


def stamp():
    return dict(ns=time.monotonic_ns(), wall_ns=time.time_ns())


def append(path, **event):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**stamp(), **event}) + "\n")


class RankTrace:
    """Trace only the replacement or a survivor about to join its new group."""

    def __init__(self, slot, rank, change):
        self.slot, self.rank, self.change = slot, rank, change
        self.file = RESULTS / f"startup-{change}-{rank}-{os.getpid()}.jsonl"
        self.sequence = hashlib.sha256()
        self.calls = 0
        self.restore = []
        self.epoch = None
        self.phase = "initialization"
        self.first = set()

    def emit(self, stage, **details):
        if sys.platform != "linux":
            raise RuntimeError("Rank tracing requires the Linux A3 container")
        append(
            self.file,
            stage=stage,
            slot=self.slot,
            rank=self.rank,
            change_id=self.change,
            epoch=self.epoch,
            pid=os.getpid(),
            pgid=os.getpgrp(),
            tid=threading.get_native_id(),
            visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            tp_calls=self.calls,
            tp_sequence=self.sequence.hexdigest(),
            **details,
        )

    def wrap(self, owner, name, call):
        original = getattr(owner, name)
        self.restore.append((owner, name, vars(owner).get(name)))

        @wraps(original)
        def observed(*args, **kwargs):
            return call(original, *args, **kwargs)

        setattr(owner, name, observed)

    def span(self, owner, name, *, memory=False):
        def invoke(original, *args, **kwargs):
            label = name
            if name == "phase":
                label += "." + args[0]
            if name == "_initialize_graph_startup":
                self.emit("store.returned")
            prior = self.phase
            self.phase = label
            self.emit(label + ".begin")
            try:
                if memory:
                    self.memory(label)
                result = original(*args, **kwargs)
            except Exception as exc:
                self.emit(label + ".error", error=repr(exc))
                raise
            finally:
                self.phase = prior
            if name == "_initialize_graph_startup":
                self.epoch = args[0].session_epoch
            self.emit(label + ".end")
            return result

        self.wrap(owner, name, invoke)

    def memory(self, label):
        # Allocator counters only. Never synchronize or query a failed device.
        import torch

        self.emit(
            label + ".allocator",
            allocated=torch.npu.memory_allocated(),
            reserved=torch.npu.memory_reserved(),
        )

    def watch_tp(self, group, name):
        def trace(original, *args, **kwargs):
            tensor = args[0] if args else kwargs["input_"]
            dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
            signature = [name, list(tensor.shape), str(tensor.dtype), dim]
            self.calls += 1
            self.sequence.update(json.dumps(signature).encode())
            key = (self.phase, name)
            first = key not in self.first
            if first:
                self.first.add(key)
                self.emit("tp.enter", phase=self.phase, signature=signature)
            try:
                result = original(*args, **kwargs)
            except Exception as exc:
                self.emit(
                    "tp.error", phase=self.phase, signature=signature, error=repr(exc)
                )
                raise
            if first:
                self.emit("tp.returned", phase=self.phase, signature=signature)
            return result

        self.wrap(group, name, trace)

    def watch_cam(self, cam):
        def create(original, startup, host, port, change_id):
            self.span(startup, "phase")
            self.span(startup, "confirm_retirement")
            self.emit("store.enter", port=port)
            try:
                result = original(startup, host, port, change_id)
            except Exception as exc:
                self.emit("group.error", error=repr(exc))
                raise
            self.emit("group.returned")
            return result

        self.wrap(cam, "_create_group", create)
        for method in (
            "_initialize_graph_startup",
            "_comm_name",
            "_run_attention_startup",
        ):
            self.span(cam, method)

    def replacement(self, worker, original):
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.platforms import current_platform

        self.span(worker, "_init_worker_distributed_environment")
        self.emit("init_device.begin", tp_rank=worker.rank)
        try:
            result = original(worker)
        except Exception as exc:
            self.emit("init_device.error", error=repr(exc))
            raise
        tp = get_tp_group()
        die = current_platform.visible_device_id_to_physical_device_id(
            worker.device.index
        )
        self.emit("init_device.end", die=die, tp_rank=tp.rank_in_group)
        for name in ("all_reduce", "all_gather", "reduce_scatter"):
            self.watch_tp(tp, name)
        runner = worker.model_runner
        self.watch_cam(runner.connector)
        for name in ("load_model", "profile_run", "capture_model"):
            self.span(runner, name, memory=True)
        for name in (
            "determine_available_memory",
            "initialize_from_config",
            "compile_or_warm_up_model",
        ):
            self.span(worker, name, memory=True)
        return result

    def finish(self):
        self.emit("verified")
        for owner, name, prior in reversed(self.restore):
            if prior is None:
                delattr(owner, name)
            else:
                setattr(owner, name, prior)
        self.restore.clear()


class AttentionImport:
    """Defer hooks until the plugin Worker is loaded by its normal importer."""

    def __init__(self, start):
        self.start = start

    def find_spec(self, fullname, path, target=None):
        if fullname != ATTENTION_MODULE:
            return None
        sys.meta_path.remove(self)
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        execute = spec.loader.exec_module

        def loaded(module):
            execute(module)
            worker = module.AFDNPUAttentionWorker
            original = worker.init_device

            @wraps(original)
            def init_device(instance):
                return self.start(instance, original)

            worker.init_device = init_device

        # This one module's loader is private to the disposable test process.
        spec.loader.exec_module = loaded  # type: ignore[method-assign]
        return spec


def install_evidence(slot, replacement):
    trace = None

    def start(worker, original):
        nonlocal trace
        rank = int(slot[1:]) * TP_WIDTH + worker.rank
        trace = RankTrace(slot, rank, replacement)
        return trace.replacement(worker, original)

    def audit(name, args):
        nonlocal trace
        if name == "afd.worker.graph":
            phase, change, worker = args
            if phase == "finished":
                cam = worker.model_runner.connector
                trace = RankTrace(slot, cam.world_rank, change)
                trace.watch_cam(cam)
                trace.emit("drained", old_epoch=cam.graph_startup.session_epoch)
            elif phase == "verified" and trace is not None:
                trace.finish()
        elif name == "afd.graph.captured" and trace is not None:
            trace.emit("captured", actual_rank=args[0].connector.world_rank)

    if replacement and slot.startswith("A"):
        sys.meta_path.insert(0, AttentionImport(start))
    sys.addaudithook(audit)


def watch_sockets(path, change, port, stop):
    """Sample the kernel tables; never connect a diagnostic TCPStore client."""
    previous = None
    while not stop.is_set():
        sockets = []
        try:
            for table in Path("/proc/net").glob("tcp*"):
                for line in table.read_text().splitlines()[1:]:
                    row = line.split()
                    local, remote = (int(x.split(":")[-1], 16) for x in row[1:3])
                    if port in (local, remote):
                        sockets.append((local, remote, row[3], row[9]))
            sockets.sort()
            if previous != sockets:
                append(path, change_id=change, port=port, sockets=sockets)
                previous = sockets
        except OSError as exc:
            append(path, change_id=change, error=repr(exc))
            return
        stop.wait(SOCKET_INTERVAL)


@contextmanager
def observe_round(path, targets, case):
    owner = targets["A0"]
    stop = threading.Event()
    thread = threading.Thread(
        target=watch_sockets,
        daemon=True,
        args=(
            path / "sockets.jsonl",
            owner["change_id"],
            owner["target"]["port"],
            stop,
        ),
    )
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


def read_rows(path):
    rows = []
    for line in path.read_bytes().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            # A SIGKILL can truncate the final append. Preserve that gap.
            rows.append({"stage": "incomplete_record"})
    return rows


def device_signals(root, change):
    """Keep distinct device reports; repeated Python tracebacks are not new faults."""
    entries: dict[tuple[str, str], dict] = {}
    store = {}
    pc = re.compile(r"pc start: (0x[\da-f]+), current: (0x[\da-f]+)", re.I)
    connected = re.compile(
        rf"(\d\d:\d\d:\d\d).*change={change} rank=(\d+) stage=store_connected"
    )
    for log in sorted(root.glob("*-*/*.log")):
        if log.stem not in ("A0", "A1", "F0", "F1"):
            continue
        with log.open("rb") as stream:
            for number, data in enumerate(stream, 1):
                line = data.decode(errors="replace")
                if match := connected.search(line):
                    store[match[2]] = match[1]
                if not re.search(
                    r"\b507(?:011|899|018)\b|halMemCreate failed|pc start:|"
                    r"RunAicpuRpcSrvLaunchV2_allreduce|Connection reset by peer",
                    line,
                ):
                    continue
                pid = re.search(r"(?:PID: |pid=)(\d+)", line)
                message = line.strip()
                signal = dict(
                    file=str(log.relative_to(root)),
                    line=number,
                    pid=int(pid[1]) if pid else None,
                    text=message[:600],
                )
                if match := pc.search(line):
                    signal["pc_offset"] = hex(int(match[2], 16) - int(match[1], 16))
                # Deduplicate a device record echoed by the executor or frontend.
                key = (log.name, re.split(r"(?:EZ|EL)9999\[PID: ", message)[-1])
                entries.setdefault(key, signal)
    return store, list(entries.values())


def h6_report(path):
    root = path.parent
    targets = json.loads((path / "target.json").read_bytes())
    change = targets["A0"]["change_id"]
    cold = json.loads((root / "00-cold/graph.json").read_bytes())
    old = cold["0"]["epoch"]
    store, signals = device_signals(root, change)
    captures = [
        json.loads(p.read_bytes()) for p in root.glob("graph-*-captured-*.json")
    ]
    new = [row for row in captures if row["epoch"] != old]
    verified = [
        json.loads(p.read_bytes())["rank"]
        for p in root.glob(f"graph-*-verified-{change}.json")
    ]
    traces = {}
    gaps = []
    verification = {}
    for file in sorted(root.glob(f"verify-{change}-*.jsonl")):
        rows = read_rows(file)
        if not rows or any(r.get("change_id") != change for r in rows):
            gaps.append(file.name)
            continue
        rank = rows[0]["rank"]
        identity = rows[0]["pid"], rank, rows[0]["epoch"]
        if not any((r["pid"], r["rank"], r["epoch"]) == identity for r in new):
            gaps.append(file.name)
            continue
        verification[rank] = dict(
            pid=identity[0],
            last=rows[-1]["stage"],
            probe_published=any(r["stage"] == "_publish.end" for r in rows),
            last_progress=next(
                (r["stage"] for r in reversed(rows) if r["stage"] != "stall"), None
            ),
            first_error=next((r for r in rows if r["stage"].endswith(".error")), None),
        )
    for file in sorted(root.glob(f"startup-{change}-*.jsonl")):
        rows = read_rows(file)
        if not rows or any(r.get("change_id") != change for r in rows):
            gaps.append(file.name)
            continue
        rank = rows[0]["rank"]
        if rank in traces or any(
            (r["rank"], r["pid"]) != (rank, rows[0]["pid"]) for r in rows
        ):
            gaps.append(file.name)
            continue
        stages = {r["stage"]: r["ns"] for r in rows}
        if any(r.get("actual_rank", rank) != rank for r in rows):
            gaps.append(f"CAM rank mismatch: {file.name}")
        record = dict(
            pid=rows[0]["pid"],
            last=rows[-1]["stage"],
            file=file.name,
            errors=[r for r in rows if r["stage"].endswith(".error")][:2],
            stages_ns=stages,
        )
        if "store.returned" in stages and "store.enter" in stages:
            record["store_wait_ms"] = (
                stages["store.returned"] - stages["store.enter"]
            ) / 1e6
        traces[rank] = record
    expected = {int(rank) for rank in cold}
    sockets = path / "sockets.jsonl"
    samples = read_rows(sockets) if sockets.exists() else []
    listening = [
        r["ns"] for r in samples if any(s[2] == "0A" for s in r.get("sockets", []))
    ]
    if not listening:
        gaps.append("no observed new Store listener")
    comparison = {}
    pair = [
        targets[path.name.split("-", 1)[1]]["target"]["dp_rank_offset"] * TP_WIDTH + i
        for i in range(TP_WIDTH)
    ]
    if all(rank in traces for rank in pair):
        sequences = [
            {
                r["stage"]: (r["tp_calls"], r["tp_sequence"])
                for r in read_rows(root / traces[rank]["file"])
                if r["stage"] in ("store.enter", "profile_run.end", "verified")
            }
            for rank in pair
        ]
        for key in sorted(sequences[0].keys() & sequences[1].keys()):
            comparison[key] = (
                sequences[0][key] == sequences[1][key]
                if all(s[key][0] for s in sequences)
                else None
            )
    return dict(
        change_id=change,
        old_epoch=old,
        new_epochs=sorted({r["epoch"] for r in new}),
        captured=sorted(r["rank"] for r in new),
        verified=sorted(verified),
        store_connected=store,
        first_listener_sample_ns=min(listening, default=None),
        startup=traces,
        verification=verification,
        missing_startup=sorted(expected - traces.keys()),
        tp_host_prefix_equal=comparison,
        gaps=gaps,
        signals=signals,
        root_cause="unassigned",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path, help="One 01-A0 or 01-A1 directory")
    args = parser.parse_args()
    if (
        args.round.name not in ("01-A0", "01-A1")
        or len(list(args.round.parent.glob("*/target.json"))) != 1
    ):
        parser.error(
            "Select a single change directory; multi-generation logs are ambiguous"
        )
    print(json.dumps(h6_report(args.round), indent=2))


if __name__ == "__main__":
    main()
