# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Opt-in A3 evidence. Imported before torch; also usable offline on a CPU host."""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from functools import wraps
from importlib.machinery import PathFinder
from itertools import pairwise
from pathlib import Path

RESULTS = Path("/results")
SOCKET_INTERVAL = 0.25
TP_WIDTH = 2
ATTENTION_MODULE = "afd_plugin.v1.worker.npu.attention_worker"
ACL_D2H = 2
SYSTEM_SECONDS = 180
PROFILER_START_SECONDS = 15
# CANN exports the full system trace automatically, after sampling ends.
# Bound that work separately; this is not a service or recovery deadline.
EXPORT_BUDGET_SECONDS = 15 * 60
MAX_SAMPLE_GAP_US = 1_000_000
REVIEW_BYTES = 32 * 1024 * 1024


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


def snapshot(cam, trace, label):
    """Read only this Worker's still-owned input range, before candidate publication."""
    import acl
    from afd_async_common import (
        ALIGNMENT,
        INT32_BYTES,
        MAX_AIV_COUNT,
        HarnessConfig,
        window_requirements,
    )

    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_window import (
        query_hccl_window,
    )

    config = HarnessConfig(
        attn_ranks=cam.attn_size,
        moe_ranks=cam.ffn_size,
        tp_size=cam.tp_size,
        experts_per_rank=cam.expert_per_rank,
        top_k=cam.topk,
        hidden_size=cam.hidden_size,
        dynamic_quant=cam.dynamic_quant,
        max_seq_len=cam.max_num_batched_tokens,
    )
    attention = trace.rank < config.attn_ranks
    window = query_hccl_window(cam.group_name, trace.rank)
    size = window_requirements(config)[
        "attention_min_bytes" if attention else "moe_min_bytes"
    ]
    if not 0 < size <= window.size:
        raise RuntimeError("Invalid local compact CAM range")
    buf = ctypes.create_string_buffer(size)
    begin = time.monotonic_ns()
    status = acl.rt.memcpy(ctypes.addressof(buf), size, window.address, size, ACL_D2H)
    end = time.monotonic_ns()
    if status:
        raise RuntimeError(f"Old CAM observation failed: acl.rt.memcpy {status}")
    # A contains local dispatch statistics, per-F ready words and a shared
    # routed payload. The F layout instead has one disjoint region per A.
    data = memoryview(buf).cast("B")
    flags = None
    if attention:
        offset = INT32_BYTES * (config.moe_ranks + config.total_experts) * MAX_AIV_COUNT
        if offset % ALIGNMENT or config.moe_ranks * INT32_BYTES > ALIGNMENT:
            raise RuntimeError("Unexpected A3 Combine layout")
        flags = struct.unpack_from(f"<{config.moe_ranks}I", data, offset)
        parts = {"cs_payload": data[offset + ALIGNMENT : size - ALIGNMENT]}
    else:
        stride = (size - ALIGNMENT) // config.attn_ranks
        parts = {
            f"ds_{i}": data[i * stride : (i + 1) * stride]
            for i in range(config.attn_ranks)
        }
    trace.emit(
        "window." + label,
        old_epoch=cam.graph_startup.session_epoch,
        comm=cam.group_name,
        address=window.address,
        size=window.size,
        begin_ns=begin,
        end_ns=end,
        flags=flags,
        digests={
            key: hashlib.sha256(value).hexdigest() for key, value in parts.items()
        },
    )


def observe_destroy(cam, trace):
    import torch

    def destroy(original, *args, **kwargs):
        group = args[0] if args else kwargs.get("group")
        if group is None or group is not cam.cam_pg:
            return original(*args, **kwargs)
        trace.emit("destroy.begin", old_epoch=cam.graph_startup.session_epoch)
        result = original(*args, **kwargs)
        trace.emit("destroy.returned", old_epoch=cam.graph_startup.session_epoch)
        return result

    trace.wrap(torch.distributed, "destroy_process_group", destroy)


def observe_victim(runner):
    # No extra device calls. Only persist events for the armed round.
    original = runner._complete_graph
    cam = runner.connector
    folder = RESULTS / "01-stream-F1"
    path = folder / f"victim-{cam.world_rank}-{os.getpid()}.jsonl"

    def complete():
        active = folder.is_dir()
        if active:
            append(
                path,
                stage="pending",
                epoch=cam.graph_startup.session_epoch,
                replays=runner._graph_replay_count,
            )
        result = original()
        if active:
            append(
                path,
                stage="synchronized",
                epoch=cam.graph_startup.session_epoch,
                replays=runner._graph_replay_count,
            )
        return result

    runner._complete_graph = complete


def install_evidence(slot, replacement):
    trace = None
    old_cam = None
    windows = bool(os.environ.get("AFD_A3_TRACE_GRAPH"))

    def start(worker, original):
        nonlocal trace
        rank = int(slot[1:]) * TP_WIDTH + worker.rank
        trace = RankTrace(slot, rank, replacement)
        return trace.replacement(worker, original)

    def audit(name, args):
        nonlocal trace, old_cam
        if name == "afd.worker.graph":
            phase, change, worker = args
            if phase == "bind" and windows and slot == "F1" and not replacement:
                observe_victim(worker.model_runner)
            elif phase == "finished":
                cam = worker.model_runner.connector
                trace = RankTrace(slot, cam.world_rank, change)
                trace.watch_cam(cam)
                trace.emit("drained", old_epoch=cam.graph_startup.session_epoch)
                if windows:
                    old_cam = cam
                    snapshot(cam, trace, "local_sync")
                    observe_destroy(cam, trace)
            elif phase == "verified" and trace is not None:
                trace.finish()
                old_cam = None
        elif name in ("afd.cam.window", "afd.cam.candidate") and old_cam is not None:
            if trace is None or (args[0], args[1]) != (trace.change, trace.rank):
                raise RuntimeError("Mismatched CAM window observation")
            snapshot(
                old_cam, trace, "quiescent" if name == "afd.cam.window" else "candidate"
            )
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
def system_profile(path):
    """One independent sampler, not a dynamic attach to the dying F1."""
    folder = path / "system"
    folder.mkdir()
    devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    cmd = [
        "msprof",
        f"--output={folder}",
        f"--sys-devices={devices}",
        f"--sys-period={SYSTEM_SECONDS}",
        "--sys-hardware-mem=on",
    ]
    events = folder / "collector.jsonl"
    append(events, stage="launch", command=cmd)
    deadline = time.monotonic() + SYSTEM_SECONDS + EXPORT_BUDGET_SECONDS
    with (folder / "msprof.log").open("wb") as log:
        process = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        reason = "observation_interrupted"
        monitor = None
        try:
            # Wait outside the injection interval. The output directory is
            # only a startup observation, not evidence of a device sample.
            limit = time.monotonic() + PROFILER_START_SECONDS
            while not any(folder.glob("PROF_*")) and time.monotonic() < limit:
                if process.poll() is not None:
                    break
                time.sleep(SOCKET_INTERVAL)
            if process.poll() is not None:
                raise RuntimeError(
                    "System profiler exited before injection; see msprof.log"
                )
            append(
                events,
                stage="armed",
                pid=process.pid,
                output_seen=any(folder.glob("PROF_*")),
            )

            def wait_for_exit():
                append(events, stage="exit", pid=process.pid, returncode=process.wait())

            monitor = threading.Thread(target=wait_for_exit, daemon=True)
            monitor.start()
            yield
            monitor.join(timeout=max(0, deadline - time.monotonic()))
            reason = "profiler_deadline"
        finally:
            if process.poll() is None:
                append(events, stage="kill_requested", pid=process.pid, reason=reason)
                # msprof also starts exporter children in this private session.
                if sys.platform == "linux":
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            process.wait()
            if monitor is not None:
                monitor.join()
            append(
                events, stage="reaped", pid=process.pid, returncode=process.returncode
            )


@contextmanager
def observe_round(path, targets, case):
    if case == "stream-F1":
        with system_profile(path):
            yield
        return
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
                    r"""\berr(?:or)?[ _]?code["']?\s*(?:is\s+|[:=]\s*["']?)"""
                    r"507(?:011|899|018)\b(?!\.\d)|halMemCreate failed|pc start:|"
                    r"RunAicpuRpcSrvLaunchV2_allreduce|Connection reset by peer",
                    line,
                    re.I,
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


def window_changes(path, timeline, worker):
    rank, pid = worker["rank"], worker["pid"]
    change, old = timeline["change_id"], timeline["old_epoch"]
    file = path.parent / f"startup-{change}-{rank}-{pid}.jsonl"
    if not file.is_file():
        return {"gap": "missing snapshots"}
    rows = [
        r for r in read_rows(file) if r["stage"].startswith(("window.", "destroy."))
    ]
    if [r["stage"] for r in rows] != [
        "window.local_sync",
        "window.quiescent",
        "window.candidate",
        "destroy.begin",
        "destroy.returned",
    ] or any(
        (r["pid"], r["rank"], r["change_id"], r["old_epoch"])
        != (pid, rank, change, old)
        for r in rows
    ):
        return {"gap": "incomplete or mismatched old session"}
    local, quiet, candidate, begin, end = rows
    for sample in (local, quiet, candidate):
        if (sample["address"], sample["size"], sample["comm"]) != (
            worker["address"],
            worker["bytes"],
            worker["comm"],
        ):
            return {"gap": "old window identity mismatch"}
    last_sync = max(w["finished"]["ns"] for w in timeline["workers"] if "finished" in w)
    if not (
        worker["finished"]["ns"] <= local["begin_ns"] <= local["end_ns"]
        and max(local["end_ns"], last_sync)
        <= quiet["begin_ns"]
        <= quiet["end_ns"]
        <= worker["released"]["ns"]
        <= candidate["begin_ns"]
        <= candidate["end_ns"]
        <= begin["ns"]
        <= end["ns"]
    ):
        return {"gap": "invalid fence or sample order"}

    def delta(left, right):
        changed = [k for k, v in left["digests"].items() if v != right["digests"][k]]
        if left["flags"] is not None:
            changed.extend(
                f"cs_flag_from_{i}"
                for i, (a, b) in enumerate(
                    zip(left["flags"], right["flags"], strict=True),
                    start=sum(w["slot"].startswith("A") for w in timeline["workers"]),
                )
                if a != b
            )
        return changed

    return dict(
        local_to_quiescent=delta(local, quiet),
        quiescent_to_candidate=delta(quiet, candidate),
        first_read_after_all_sync=local["begin_ns"] >= last_sync,
        destroy_call_ns=[begin["ns"], end["ns"]],
        destroy_returned_wall_ns=end["wall_ns"],
    )


def export_status(log, profile):
    if not log.is_file():
        return "not_recorded"
    text = log.read_text(encoding="utf-8", errors="replace")
    if f"Export all data in {profile} done." in text:
        return "completed"
    if f"Start export data in {profile}." in text:
        return "started_without_completion"
    return "unconfirmed"


def system_samples(path, timeline, windows, gaps):
    """Only classify observed memory counters, never DMA or mapping lifetime."""
    workers = timeline["workers"]
    profiles = {name for w in workers for name in w["profiles"]}
    devices = {w["device"] for w in workers}
    if len(profiles) != 1 or len(devices) != len(workers):
        gaps.append("ambiguous or missing system profile / DIE mapping")
        return {}
    profile = profiles.pop()
    if not re.fullmatch(r"PROF_[A-Za-z0-9_]+", profile):
        raise ValueError("Invalid system profile name")
    system = path / "system"
    exports = dict(
        automatic=export_status(system / "msprof.log", profile),
        independent=export_status(path.parent.parent / "h8-export.log", profile),
    )
    report = dict(profile=profile, exports=exports, coverage="incomplete")
    if "completed" not in exports.values():
        gaps.append("no confirmed export for this profile")
    output = system / profile / "mindstudio_profiler_output"
    files = sorted(output.glob("npu_mem_*.csv"))
    if not files:
        gaps.append("missing exported npu_mem CSV")
        return report
    # Do not combine different export attempts or infer coverage from raw files.
    samples: dict[int, list[float]] = {device: [] for device in devices}
    try:
        with files[-1].open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["event"] == "Device":
                    timestamp = float(row["timestamp(us)"])
                    if not math.isfinite(timestamp) or int(row["hbm(KB)"]) < 0:
                        raise ValueError("invalid memory sample")
                    samples[int(row["Device_id"])].append(timestamp)
    except (OSError, csv.Error, KeyError, TypeError, ValueError) as exc:
        gaps.append(f"invalid {files[-1].name}: {exc}")
        return report
    if any("gap" in window for window in windows.values()):
        gaps.append("missing old group destruction boundary")
        return report
    start = timeline["fault"]["sent_wall_ns"] / 1000
    end = max(window["destroy_returned_wall_ns"] for window in windows.values()) / 1000
    ranges = {}
    for device, times in sorted(samples.items()):
        times.sort()
        # Check only intervals intersecting the requested window.
        gap = max(
            (b - a for a, b in pairwise(times) if a < end and b > start), default=None
        )
        covered = bool(
            times
            and times[0] <= start < end <= times[-1]
            and gap is not None
            and gap <= MAX_SAMPLE_GAP_US
        )
        ranges[device] = dict(
            samples=len(times),
            max_gap_us=gap,
            covered=covered,
            first_us=times[0] if times else None,
            last_us=times[-1] if times else None,
        )
        if not covered:
            gaps.append(f"insufficient counter coverage for DIE {device}")
    report.update(csv=files[-1].name, devices=ranges, start_us=start, end_us=end)
    if all(item["covered"] for item in ranges.values()):
        report["coverage"] = "counters_only"
    return report


def h8_report(path):
    summary = path.parent / "summary.json"
    service = json.loads(summary.read_bytes()) if summary.exists() else None
    if not (path / "timeline.json").is_file():
        return dict(
            device_timeline="incomplete",
            gaps=["missing timeline.json"],
            service=service,
            remote_write_completion="unproven",
        )
    timeline = json.loads((path / "timeline.json").read_bytes())
    fault = timeline["fault"]
    change = timeline["change_id"]
    stopped = json.loads((path / "stopped.json").read_bytes())
    targets = json.loads((path / "target.json").read_bytes())
    cold = json.loads((path.parent / "00-cold/graph.json").read_bytes())
    windows = {}
    victims = {}
    gaps = []
    if (
        sorted(w["rank"] for w in timeline["workers"]) != list(range(8))
        or {w["rank"] for w in timeline["workers"] if w["slot"] == "F1"} != {6, 7}
        or timeline["old_epoch"] == timeline["new_epoch"]
        or stopped["change_id"] != change
        or stopped["groups"]["F1"] != fault
        or {t["change_id"] for t in targets.values()} != {change}
    ):
        raise ValueError("Invalid H8 rank set, fault identity or epoch transition")
    for worker in timeline["workers"]:
        rank = worker["rank"]
        original = cold[str(rank)]
        if (
            original["epoch"] != timeline["old_epoch"]
            or any(
                original[k] != worker[k] for k in ("pid", "address", "bytes", "comm")
            )
            or (worker["slot"] == "F1" and original["pgid"] != fault["pgid"])
        ):
            raise ValueError(f"Old session mismatch for rank {rank}")
        if not worker["profiles"]:
            gaps.append(f"no raw device data for DIE {worker['device']}")
        if worker["slot"] != "F1":
            windows[rank] = window_changes(path, timeline, worker)
            if "gap" in windows[rank]:
                gaps.append(f"rank {rank}: {windows[rank]['gap']}")
            continue
        file = path / f"victim-{rank}-{worker['pid']}.jsonl"
        rows = read_rows(file) if file.is_file() else []
        if any(r["stage"] == "incomplete_record" for r in rows):
            gaps.append(f"truncated receiver evidence for rank {rank}")
        valid = [
            r
            for r in rows
            if r.get("epoch") == timeline["old_epoch"] and r["ns"] <= fault["sent_ns"]
        ]
        victims[rank] = valid[-2:]
        if not valid:
            gaps.append(f"no pre-kill receiver event for rank {rank}")
    collector = path / "system/collector.jsonl"
    events = read_rows(collector) if collector.is_file() else []
    stages = {row["stage"]: row for row in events}
    exited = stages.get("exit", stages.get("reaped", {}))
    requested = stages.get("kill_requested")
    profiler = dict(
        returncode=exited.get("returncode"),
        termination_request=requested,
    )
    last_sync = max(w["finished"]["ns"] for w in timeline["workers"] if "finished" in w)
    if not (
        "armed" in stages
        and stages["armed"]["pid"] == exited.get("pid")
        and stages["armed"]["ns"]
        < fault["sent_ns"]
        < fault["empty_ns"]
        < last_sync
        < exited["ns"]
    ):
        gaps.append("no independent collector spanning F1 exit and survivor drain")
    elif any(
        sample["destroy_call_ns"][1] >= exited["ns"]
        for sample in windows.values()
        if "destroy_call_ns" in sample
    ):
        gaps.append("collector ended before old group destruction returned")
    if timeline.get("collector") == "system":
        profiler.update(system_samples(path, timeline, windows, gaps))
    return dict(
        change_id=change,
        service=service,
        old_epoch=timeline["old_epoch"],
        new_epoch=timeline["new_epoch"],
        fault=fault,
        gaps=gaps,
        survivor_windows=windows,
        changed_after_quiescence=[
            rank
            for rank, values in windows.items()
            if values.get("quiescent_to_candidate")
        ],
        victim_host_tail=victims,
        collector=events,
        profiler=profiler,
        remote_write_completion="unproven",
        device_timeline="incomplete" if gaps else "needs_review",
    )


def system_archive_report(archive):
    """Stage only the small H8 records needed by the directory reader."""
    allowed = re.compile(
        r"[^/]+/(h8-export\.log|h8/(?:summary\.json|00-cold/graph\.json|"
        r"startup-[\da-f-]+\.jsonl|01-stream-F1/(?:"
        r"(?:target|stopped|timeline)\.json|victim-\d+-\d+\.jsonl|"
        r"system/(?:collector\.jsonl|msprof\.log|"
        r"PROF_[\w]+/mindstudio_profiler_output/npu_mem_\d+\.csv))))"
    )
    remaining = REVIEW_BYTES
    with tempfile.TemporaryDirectory() as folder:
        for entry in archive:
            match = allowed.fullmatch(entry.name)
            if not match or not entry.isfile():
                continue
            remaining -= entry.size
            if remaining < 0:
                raise ValueError("Oversize H8 review; select the round directory")
            target = Path(folder) / match[1]
            target.parent.mkdir(exist_ok=True, parents=True)
            handle = archive.extractfile(entry)
            if handle is None:
                raise ValueError(f"Unreadable evidence: {entry.name}")
            with handle, target.open("xb") as output:
                output.write(handle.read())
        return h8_report(Path(folder) / "h8/01-stream-F1")


def review_events(path, report):
    """Recheck only the supplied error candidates, not the original multi-GB trace."""
    with tarfile.open(path, "r:gz") as archive:
        records = {}
        for entry in archive:
            key = Path(entry.name).name
            if key not in ("summary.json", "examples-error.json") or not entry.isfile():
                continue
            if key in records or entry.size > REVIEW_BYTES:
                raise ValueError(f"Ambiguous or oversize event review: {key}")
            handle = archive.extractfile(entry)
            if handle is None:
                raise ValueError(f"Unreadable evidence: {entry.name}")
            with handle:
                records[key] = json.load(handle)
    summary = records["summary.json"]
    if any(summary[k] != report[k] for k in ("change_id", "old_epoch", "new_epoch")):
        raise ValueError("msprof review belongs to a different CAM change")
    examples = records["examples-error.json"]
    errors = []
    for item in examples:
        event = item["event"]
        if event.get("ph") in ("C", "M"):
            continue
        for key, value in {**event, **event.get("args", {})}.items():
            if re.fullmatch(r"(?:acl)?err(?:or)?[ _]?code", key, re.I) and re.fullmatch(
                r"507(?:011|899|018)", str(value)
            ):
                errors.append(item)
                break
    return dict(
        phases=summary["phases"],
        candidates=summary["matches"]["error"],
        inspected=len(examples),
        structured_errors=errors,
    )


def archive_report(path):
    """Review a compact system or dynamic capture, never unpack raw device data."""
    exports = {}
    timeline = None
    with tarfile.open(path, "r:gz") as archive:
        if any(a.name.endswith("/h8/01-stream-F1/timeline.json") for a in archive):
            return system_archive_report(archive)
        for entry in archive:
            if not entry.isfile() or entry.size > 1024 * 1024:
                continue
            match = re.search(
                r"/01-stream-F1/(F1-\d+)/[^/]+/mindstudio_profiler_output/msprof_\d+\.json$",
                entry.name,
            )
            if not match and not entry.name.endswith("/01-stream-F1/timeline.json"):
                continue
            handle = archive.extractfile(entry)
            if handle is None:
                raise ValueError(f"Unreadable evidence: {entry.name}")
            with handle:
                rows = json.load(handle)
            if match:
                if match[1] in exports:
                    raise ValueError(f"Ambiguous exports for {match[1]}")
                exports[match[1]] = dict(
                    bytes=entry.size,
                    records=len(rows),
                    metadata_only=all(
                        row.get("ph") == "M" or row.get("name") == "AI Core Freq"
                        for row in rows
                    ),
                )
            elif timeline is None:
                timeline = rows
            else:
                raise ValueError("Ambiguous archive: more than one timeline")
    if not timeline:
        raise ValueError("No H8 timeline in archive")
    victims = {
        w["directory"]: exports.get(w["directory"])
        for w in timeline["workers"]
        if w["slot"] == "F1"
    }
    return dict(
        change_id=timeline["change_id"],
        victim_exports=victims,
        remote_write_completion="unproven",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "round", type=Path, help="One H6/H8 round directory or an H8 review tar.gz"
    )
    parser.add_argument(
        "--msprof-review", type=Path, help="Matching H8 event review tar.gz"
    )
    args = parser.parse_args()
    if args.round.name.endswith(".tar.gz") or args.round.name == "01-stream-F1":
        report = (
            h8_report(args.round) if args.round.is_dir() else archive_report(args.round)
        )
        if args.msprof_review:
            if "old_epoch" not in report:
                parser.error("--msprof-review requires the H8 system timeline")
            report["event_review"] = review_events(args.msprof_review, report)
        print(json.dumps(report, indent=2))
        return
    if args.msprof_review:
        parser.error("--msprof-review is only valid for H8")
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
