# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Single-flight AsyncPush peer-loss probes for afd_tp_recovery_a3.py."""

from __future__ import annotations

import ctypes
import hashlib
import json
import multiprocessing as mp
import os
import struct
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING or __package__:
    from .afd_async_common import (
        ALIGNMENT,
        INT32_BYTES,
        MAX_AIV_COUNT,
        HarnessConfig,
        NativeHarness,
        window_requirements,
    )
    from .afd_recovery_a3 import RESULTS, save
else:
    from afd_async_common import (
        ALIGNMENT,
        INT32_BYTES,
        MAX_AIV_COUNT,
        HarnessConfig,
        NativeHarness,
        window_requirements,
    )
    from afd_recovery_a3 import RESULTS, save

ROWS = 32768
HIDDEN = 2048
LAYER = 2
WINDOW_MB = 256
ACL_D2H = 2
HEADER = struct.Struct("<5q")
READY = struct.Struct("<I")
MASTER_PORT = 29400
PEER_TIMEOUT = 30
KILLED_EXIT = -9  # Linux multiprocessing exit code for SIGKILL.


def config_for(case: str, timeout: int) -> HarnessConfig:
    # A positive batch and top-k are mandatory. Only the sparse control needs
    # another F: F0 takes every token and F1 receives a zero-token DS header.
    return HarnessConfig(
        attn_ranks=1,
        moe_ranks=2 if "empty" in case else 1,
        tp_size=1,
        experts_per_rank=1,
        top_k=1,
        hidden_size=HIDDEN,
        lengths=(ROWS,),
        dtype="bf16",
        dynamic_quant=1,
        routing="sparse",
        capacity=ROWS,
        max_seq_len=ROWS,
        window_mb=WINDOW_MB,
        cancel_receives=True,
        timeout_seconds=timeout,
    )


def endpoints(case: str) -> tuple[int, int, int]:
    # Sender, watched payload destination, fault victim.
    sender, watch = (0, 1) if case.startswith("ds") else (1, 0)
    target = 2 if "empty" in case else watch
    return sender, watch, sender if case.endswith("source") else target


def stamp() -> dict:
    return dict(ns=time.monotonic_ns(), wall_ns=time.time_ns())


def record(rank: int, stage: str, **fields) -> None:
    with (RESULTS / f"rank-{rank}.jsonl").open("a") as out:
        print(
            json.dumps(
                dict(**stamp(), stage=stage, pid=os.getpid(), rank=rank, **fields)
            ),
            file=out,
        )


class LocalWindow:
    """Only the owning receiver reads or initializes this live compact layout."""

    def __init__(self, h: NativeHarness, address: int, size: int):
        import acl

        self.rt = acl.rt
        self.address = address
        self.ds = h.rank != 0
        self.empty = h.rank == 2
        self.flag = HEADER if self.ds else READY
        self.flag_offset = (
            0
            if self.ds
            else (
                INT32_BYTES
                * MAX_AIV_COUNT
                * (h.config.moe_ranks + h.config.total_experts)
            )
        )
        # DS: aligned batch header, one aligned expert count and chunk flag.
        self.payload = (
            (HEADER.size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT + 2 * ALIGNMENT
            if self.ds
            else self.flag_offset + ALIGNMENT
        )
        self.row_bytes = HIDDEN + ALIGNMENT if self.ds else HIDDEN * 2
        self.size = (
            window_requirements(h.config)[
                "moe_min_bytes" if self.ds else "attention_min_bytes"
            ]
            - ALIGNMENT
        )
        if not self.payload + ROWS * self.row_bytes <= self.size <= size:
            raise RuntimeError("unexpected compact CAM bounds")
        self.small = ctypes.create_string_buffer(max(HEADER.size, ALIGNMENT))
        self.full = ctypes.create_string_buffer(self.size)

    def read(self, offset: int, length: int) -> memoryview:
        buf = self.full if length == self.size else self.small
        if offset < 0 or offset + length > self.size or length > len(buf):
            raise ValueError("out of range local CAM read")
        status = self.rt.memcpy(
            ctypes.addressof(buf), len(buf), self.address + offset, length, ACL_D2H
        )
        if status:
            raise RuntimeError(f"local CAM D2H failed: {status}")
        return memoryview(buf).cast("B")[:length]

    def clear_idle(self) -> None:
        # Only between synchronized calibration rounds, never after arming.
        status = self.rt.memset(self.address, self.size, 0, self.size)
        if (
            status
            or any(self.read(self.flag_offset, self.flag.size))
            or any(self.read(self.payload, ALIGNMENT))
        ):
            raise RuntimeError(f"cannot initialize idle local CAM range: {status}")

    def observe(self, prefix: bytes) -> dict:
        limit = time.monotonic() + PEER_TIMEOUT
        while self.read(self.payload, ALIGNMENT) != prefix:
            if time.monotonic() >= limit:
                return dict(payload_seen_ns=None, ready=None, ready_read_ns=None)
        seen = time.monotonic_ns()
        ready = self.flag.unpack(self.read(self.flag_offset, self.flag.size))[0]
        return dict(
            payload_seen_ns=seen, ready=ready, ready_read_ns=time.monotonic_ns()
        )

    def sample(self, *, control: bool = False) -> dict:
        import numpy as np

        begin = stamp()
        data = self.read(0, self.size)
        end = stamp()
        header = self.flag.unpack_from(data, self.flag_offset)
        # Quantization stores the scale after the int8 row. Do not compare
        # uninitialized bytes in the rest of the 32-byte scale block.
        body = np.frombuffer(
            data, dtype=np.uint8, count=ROWS * self.row_bytes, offset=self.payload
        ).reshape(ROWS, self.row_bytes)
        digest = hashlib.sha256(data[self.flag_offset : self.payload])
        if control:
            if not self.ds:
                # BF16 1.0 encoded as little-endian uint16.
                valid = header == (1,) and np.all(body.view("<u2") == 0x3F80)
            else:
                count = 0 if self.empty else ROWS
                expected = (count + 1, 0, LAYER, ROWS - count, 0)
                counts = struct.unpack_from("<i", data, self.payload - 2 * ALIGNMENT)
                chunk = struct.unpack_from("<i", data, self.payload - ALIGNMENT)
                valid = header == expected and counts == (count,) and chunk == (0,)
                if self.empty:
                    valid = (
                        valid
                        and not np.frombuffer(
                            data, dtype=np.uint8, offset=self.payload
                        ).any()
                    )
                else:
                    offsets = np.frombuffer(
                        data, dtype="<u2", offset=self.payload + ROWS * self.row_bytes
                    )
                    scales = body[:, HIDDEN : HIDDEN + INT32_BYTES].view("<f4")
                    valid = (
                        valid
                        and np.all(body[:, :HIDDEN] == 127)
                        and np.allclose(scales, 1 / 127)
                        and np.array_equal(offsets, np.arange(ROWS))
                    )
            if not valid:
                raise AssertionError(f"invalid control publication: {header}")
        if self.ds:
            digest.update(body[:, : HIDDEN + INT32_BYTES].tobytes())
            digest.update(data[self.payload + ROWS * self.row_bytes :])
        else:
            digest.update(body)
        return dict(
            begin=begin,
            end=end,
            header=header,
            digest=digest.hexdigest(),
            prefix=bytes(data[self.payload : self.payload + ALIGNMENT]).hex(),
        )


def capture(h: NativeHarness):
    """Capture exactly one production sender, no delay kernel or trailing work."""
    torch, c = h.torch, h.config
    x = torch.ones((ROWS, HIDDEN), device=h.device, dtype=h.dtype)
    common = (
        HIDDEN,
        c.top_k,
        c.moe_ranks,
        c.attn_ranks,
        c.experts_per_rank,
        h.rank,
        c.world_size,
    )
    args: tuple
    if h.rank == 0:
        ids = torch.zeros((ROWS, c.top_k), device=h.device, dtype=torch.int32)
        op = h.operations["dispatch_send"]
        args = (
            x,
            ids,
            h.comm_args,
            0,
            ROWS,
            ROWS,
            *common,
            LAYER,
            c.tp_size,
            c.dynamic_quant,
            h.group_name,
        )
    else:
        # Compact DR metadata: rows, source, layer, first/last expert,
        # prefix for TP rank 0, then the sole expert's row count.
        info = torch.tensor(
            [ROWS, 0, LAYER, 0, 0, 0, ROWS], device=h.device, dtype=torch.int64
        )
        op = h.operations["combine_send"]
        args = (x, h.comm_args, info, 0, ROWS, *common, c.tp_size, h.group_name)
    warmup = op(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        result = op(*args)
    tail = torch.npu.Event()
    tail.record()
    tail.synchronize()
    return graph, tail, (args, warmup, result)


def calibrate(h: NativeHarness, window: LocalWindow | None, graph) -> dict:
    barrier = h.dist.barrier
    barrier()
    if window:
        window.sample(control=True)
        window.clear_idle()
    barrier()
    if graph is not None:
        graph.replay()
        h.torch.npu.synchronize()
    barrier()
    reference = {}
    if window:
        reference = window.sample(control=True)
        window.clear_idle()
    record(h.rank, "control", reference=reference)
    barrier()
    return reference


def probe(
    h: NativeHarness,
    case: str,
    die: int,
    trial: str,
    ctrl: Connection,
    progress: Connection | None,
) -> None:
    from vllm.platforms import current_platform

    from afd_plugin.compat.npu.ops import ensure_push_graph_recovery_available
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_window import (
        query_hccl_window,
    )

    ensure_push_graph_recovery_available()
    rank = h.rank
    sender, watch, _ = endpoints(case)
    if current_platform.visible_device_id_to_physical_device_id(rank) != die:
        raise RuntimeError(f"rank {rank} did not resolve to DIE {die}")
    local = query_hccl_window(h.group_name, rank)
    window = None if rank == sender else LocalWindow(h, local.address, local.size)
    identity = dict(
        trial=trial,
        case=case,
        rank=rank,
        die=die,
        pid=os.getpid(),
        address=hex(local.address),
        size=local.size,
        group=h.group_name,
        stream=h.torch.npu.current_stream().npu_stream,
    )
    if window:
        identity.update(
            flag_offset=window.flag_offset,
            payload_offset=window.payload,
            row_bytes=window.row_bytes,
            layout_bytes=window.size,
        )
    libs = sorted(
        {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if any(
                lib in line
                for lib in ("libhccl", "libascendcl", "libascend_hal", "libcust_opapi")
            )
        }
    )
    record(
        rank, "identity", identity=identity, environment=h.environment(), libraries=libs
    )
    h.torch.npu.synchronize()
    if window:
        window.clear_idle()
    h.dist.barrier()
    graph = tail = None
    if rank == sender:
        graph, tail, keepalive = capture(h)
    reference = calibrate(h, window, graph)
    ctrl.send(dict(identity=identity, reference=reference))
    if ctrl.recv() != "arm":
        raise RuntimeError("unexpected probe command")
    if rank == watch:
        assert window and progress
        ctrl.send("watching")
        progress.send(window.observe(bytes.fromhex(reference["prefix"])))
    elif rank == sender:
        assert graph and tail and progress
        launch = time.monotonic_ns()
        graph.replay()
        tail.record()
        recorded = time.monotonic_ns()
        observed = progress.recv()
        pending = not tail.query()
        ctrl.send(
            dict(
                **observed,
                launch_ns=launch,
                recorded_ns=recorded,
                pending=pending,
                checked_ns=time.monotonic_ns(),
            )
        )

    command = ctrl.recv()
    report = dict(rank=rank, command=command, notified=stamp())
    if command == "cancel":
        if tail is not None:
            report["pending_after_signal"] = not tail.query()
            report["after_signal_query"] = stamp()
        h.session.stop_submitting()
        cancel = h.session.issue_cancel_copy()
        report["cancel_issued"] = stamp()
        cancel.synchronize()
        report["cancel_copied"] = stamp()
        if tail is not None:
            report["pending_after_copy"] = not tail.query()
            report["after_copy_query"] = stamp()
        if window:
            report["early_header"] = window.flag.unpack(
                window.read(window.flag_offset, window.flag.size)
            )
            report["early_read_end"] = stamp()
    elif command != "miss":
        raise RuntimeError(f"unexpected decision {command}")
    record(rank, "sync_begin", report=report)
    h.torch.npu.synchronize()
    report["synchronized"] = stamp()
    if tail is not None and not tail.query():
        raise RuntimeError("sender tail pending after local device synchronization")
    record(rank, "drained", report=report)
    ctrl.send(report)
    # The supervisor confirms victim exit and all local fences before sampling.
    # No distributed operation, peer lookup or remote access after arming.
    if ctrl.recv() != "inspect":
        raise RuntimeError("missing drain confirmation")
    samples = []
    if window:
        for _ in range(2):
            sample = window.sample()
            samples.append(sample)
            record(rank, "snapshot", sample=sample)
    ctrl.send(samples)
    if ctrl.recv() != "finish":
        raise RuntimeError("missing probe completion")
    # Keep graph inputs, outputs and the group alive through the final sample.
    # No collective teardown against a missing rank on process exit.
    if command == "cancel":
        os._exit(0)
    if graph is not None:
        graph.reset()
        del keepalive


def worker(
    rank: int,
    die: int,
    case: str,
    config: HarnessConfig,
    trial: str,
    ctrl: Connection,
    progress: Connection | None,
) -> None:
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank))
    try:
        with NativeHarness(config) as h:
            stream = h.torch.npu.Stream(device=h.device)
            with h.torch.inference_mode(), h.torch.npu.stream(stream):
                try:
                    probe(h, case, die, trial, ctrl, progress)
                except BaseException:
                    # Do not unwind NPU contexts or destroy a live communicator.
                    record(rank, "error", error=traceback.format_exc())
                    traceback.print_exc()
                    os._exit(1)
    except BaseException:
        record(rank, "error", error=traceback.format_exc())
        raise


def eligible(event: dict) -> bool:
    return (
        event["pending"] is True
        and event["ready"] == 0
        and event["payload_seen_ns"] is not None
        and event["launch_ns"]
        <= event["payload_seen_ns"]
        <= event["ready_read_ns"]
        <= event["checked_ns"]
        and event["launch_ns"] <= event["recorded_ns"] <= event["checked_ns"]
    )


def supervise(config: HarnessConfig, case: str, devices: tuple[int, ...]) -> None:
    """Own just this trial's children. No elastic launcher or post-loss PG calls."""
    ctx = mp.get_context("spawn")
    trial = uuid4().hex
    sender, watch, victim = endpoints(case)
    plog = RESULTS / "plog"
    plog.mkdir()
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(MASTER_PORT),
        WORLD_SIZE=str(config.world_size),
        ASCEND_PROCESS_LOG_PATH=str(plog),
    )
    read, write = ctx.Pipe(duplex=False)
    controls = {}
    children = {}
    evidence = dict(
        case=case,
        trial=trial,
        rows=ROWS,
        hidden=HIDDEN,
        layer=LAYER,
        sender=sender,
        watcher=watch,
        victim=victim,
        remote_write_completion="unproven",
    )
    path = RESULTS / "evidence.json"
    try:
        for rank, die in enumerate(devices):
            controls[rank], child = ctx.Pipe()
            progress = {sender: read, watch: write}.get(rank)
            process = ctx.Process(
                target=worker, args=(rank, die, case, config, trial, child, progress)
            )
            process.start()
            children[rank] = process
            child.close()
        read.close()
        write.close()
        ranks = [ctrl.recv() for ctrl in controls.values()]
        for rank, info in enumerate(ranks):
            if info["identity"]["pid"] != children[rank].pid:
                raise RuntimeError("unexpected child identity")
        evidence.update(ranks=ranks, armed=stamp())
        save(path, evidence)
        # The observer starts polling before the only fault-trial Replay.
        controls[watch].send("arm")
        if controls[watch].recv() != "watching":
            raise RuntimeError("receiver not armed")
        for rank, ctrl in controls.items():
            if rank != watch:
                ctrl.send("arm")
        event = controls[sender].recv()
        inject = eligible(event)
        survivors = list(controls)
        if inject:
            before = stamp()
            children[victim].kill()
            after = stamp()
            survivors.remove(victim)
            evidence.update(
                signal_begin=before, signal_end=after, victim_pid=children[victim].pid
            )
        for rank in survivors:
            controls[rank].send("cancel" if inject else "miss")
        evidence.update(trigger=event, injected=inject)
        save(path, evidence)
        if inject:
            children[victim].join(PEER_TIMEOUT)
            evidence.update(reaped=stamp(), victim_exit=children[victim].exitcode)
            save(path, evidence)
            if children[victim].exitcode != KILLED_EXIT:
                raise RuntimeError("victim exit by SIGKILL not confirmed")
        drained = [controls[r].recv() for r in survivors]
        evidence.update(drained=drained, inspect=stamp())
        save(path, evidence)
        for rank in survivors:
            controls[rank].send("inspect")
        for rank in survivors:
            ranks[rank]["samples"] = controls[rank].recv()
        for rank in survivors:
            controls[rank].send("finish")
        for rank in survivors:
            children[rank].join(PEER_TIMEOUT)
            if children[rank].exitcode != 0:
                raise RuntimeError(f"survivor {rank} failed or did not exit")
        evidence.update(exits=[p.exitcode for p in children.values()], finished=stamp())
        save(path, evidence)
    finally:
        for process in children.values():
            if process.is_alive():
                process.kill()
            process.join(PEER_TIMEOUT)
        for ctrl in controls.values():
            ctrl.close()


def summarize(evidence: dict, case: str, devices: tuple[int, ...]) -> dict:
    """Validate control, trigger and surviving observations as separate facts."""
    sender, watch, victim = endpoints(case)
    ranks = evidence["ranks"]
    event = evidence["trigger"]
    injected = eligible(event)
    expected_exits = [0] * len(devices)
    survivors = list(range(len(devices)))
    if injected:
        survivors.remove(victim)
        expected_exits[victim] = KILLED_EXIT
        if not (
            event["checked_ns"]
            <= evidence["signal_begin"]["ns"]
            <= evidence["signal_end"]["ns"]
            <= evidence["reaped"]["ns"]
            <= evidence["inspect"]["ns"]
            and evidence["victim_pid"] == ranks[victim]["identity"]["pid"]
            and evidence["victim_exit"] == expected_exits[victim]
        ):
            raise ValueError("inconsistent signal or reap evidence")
    if (
        evidence["case"] != case
        or evidence["injected"] is not injected
        or (evidence["sender"], evidence["watcher"], evidence["victim"])
        != (sender, watch, victim)
        or evidence["exits"] != expected_exits
        or len(ranks) != len(devices)
        or len({r["identity"]["pid"] for r in ranks}) != len(devices)
        or [r["rank"] for r in evidence["drained"]] != survivors
        or evidence["remote_write_completion"] != "unproven"
    ):
        raise ValueError("inconsistent peer loss evidence")
    for report in evidence["drained"]:
        if not (
            report["command"] == ("cancel" if injected else "miss")
            and report["synchronized"]["ns"] <= evidence["inspect"]["ns"]
        ):
            raise ValueError("missing survivor fence")
        if injected and not (
            evidence["signal_end"]["ns"]
            <= report["notified"]["ns"]
            <= report["cancel_issued"]["ns"]
            <= report["cancel_copied"]["ns"]
            <= report["synchronized"]["ns"]
        ):
            raise ValueError("invalid survivor cancellation order")
    observations = {}
    timing = {}
    if injected:
        timing["query_to_signal_ns"] = (
            evidence["signal_begin"]["ns"] - event["checked_ns"]
        )
        timing["signal_to_reap_ns"] = (
            evidence["reaped"]["ns"] - evidence["signal_begin"]["ns"]
        )
        if sender in survivors:
            tx = evidence["drained"][survivors.index(sender)]
            timing.update(
                pending_after_signal=tx["pending_after_signal"],
                pending_after_copy=tx["pending_after_copy"],
                pending_observed_after_reap=any(
                    tx[flag] and tx[when]["ns"] >= evidence["reaped"]["ns"]
                    for flag, when in (
                        ("pending_after_signal", "notified"),
                        ("pending_after_copy", "cancel_copied"),
                    )
                ),
            )
    review = []
    for rank, info in enumerate(ranks):
        identity = info["identity"]
        if (identity["trial"], identity["case"], identity["rank"], identity["die"]) != (
            evidence["trial"],
            case,
            rank,
            devices[rank],
        ):
            raise ValueError("rank, device or trial mismatch")
        if rank == sender:
            continue
        ref = info["reference"]
        if not ref["digest"] or not ref["header"][0]:
            raise ValueError("missing normal publication")
        if rank not in survivors:
            observations[rank] = "victim_unobservable"
            continue
        first, last = info["samples"]
        if not (
            evidence["inspect"]["ns"]
            <= first["begin"]["ns"]
            <= first["end"]["ns"]
            <= last["begin"]["ns"]
            <= last["end"]["ns"]
            <= evidence["finished"]["ns"]
        ):
            raise ValueError("invalid snapshot interval")
        if first["digest"] != last["digest"]:
            observations[rank] = "changed_between_samples"
            review.append(rank)
        elif injected and evidence["drained"][survivors.index(rank)]["early_header"][
            0
        ] not in (0, last["header"][0]):
            observations[rank] = "publication_changed"
            review.append(rank)
        elif last["digest"] == ref["digest"]:
            observations[rank] = "matches_control"
        elif not last["header"][0] and injected:
            observations[rank] = "not_published"
        else:
            observations[rank] = "publication_mismatch"
            review.append(rank)
    return dict(
        status="needs_review" if review else "observed" if injected else "inconclusive",
        trial=evidence["trial"],
        injected=injected,
        victim=victim,
        trigger=event,
        timing=timing,
        observations=observations,
        witness="other_destination" if "empty" in case else "payload_destination",
        remote_write_completion="unproven",
    )
