# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Loaded as sitecustomize only in the selected A3 service's process tree."""

import hashlib
import json
import os
import signal
import sys
import threading
import time
import weakref
from pathlib import Path

SKEW_DIR = Path("/results/skew")
GATE_SECONDS = 60
POLL_SECONDS = 0.01


def mark(stage: str, rank: int, change: str, **details) -> None:
    """Publish a complete record before a peer is allowed to cross the gate."""
    record = dict(
        ns=time.monotonic_ns(),
        wall_ns=time.time_ns(),
        pid=os.getpid(),
        tid=threading.get_native_id(),
        rank=rank,
        change_id=change,
        stage=stage,
        **details,
    )
    path = SKEW_DIR / f"{rank}-{stage}.json"
    if path.exists():
        raise RuntimeError(f"Duplicate skew evidence: {path}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)


def wait_for_marker(rank: int, stage: str, deadline: float) -> None:
    path = SKEW_DIR / f"{rank}-{stage}.json"
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing TP{rank} {stage}")
        time.sleep(POLL_SECONDS)


def install_skew(worker, rank: int):
    """A0 only. Interpose on one real decode, never synthesize a collective."""
    import torch

    from afd_plugin.connectors.npu.async_cam_runtime import async_cam_layout

    connector = worker.model_runner.connector
    session = connector.ffn_session()
    execute = worker.execute_model
    sample = worker.sample_tokens
    cancel = session.issue_cancel_copy
    gather = async_cam_layout.tensor_model_parallel_all_gather
    arm = SKEW_DIR / "arm.json"
    change: str | None = None
    completed = torch.npu.Event()

    def issue_cancel():
        del session.issue_cancel_copy
        stream = cancel()
        if change is not None:
            mark("cancel_issued", rank, change, stream=stream.npu_stream)
        return stream

    def gather_once(tensor, dim):
        if change is None:
            raise RuntimeError("AllGather outside the armed decode")
        # The layout helper calls this after the first Push Combine. Restore
        # the normal binding immediately for every subsequent layer.
        async_cam_layout.tensor_model_parallel_all_gather = gather
        deadline = time.monotonic() + GATE_SECONDS
        prior = torch.npu.Event()
        prior.record()
        mark(
            "before_gather",
            rank,
            change,
            shape=list(tensor.shape),
            dim=dim,
            dtype=str(tensor.dtype),
            stream=torch.npu.current_stream().npu_stream,
        )
        if rank == 1:
            wait_for_marker(0, "pending_after_cancel", deadline)
        mark("submit", rank, change)
        result = gather(tensor, dim)
        completed.record()
        mark("submitted", rank, change, shape=list(result.shape))
        if rank == 0:
            # Exclude a stall in an earlier Combine or shared expert. Do not
            # synchronize the stream: its next event depends on the held peer.
            while not prior.query():
                if time.monotonic() >= deadline:
                    raise TimeoutError("TP0 did not reach the AllGather boundary")
                time.sleep(POLL_SECONDS)
            if completed.query():
                raise RuntimeError("TP0 already complete without TP1")
            mark("pending", rank, change)
            for peer in (0, 1):
                wait_for_marker(peer, "cancel_issued", deadline)
            if completed.query():
                raise RuntimeError("TP0 did not remain pending across Cancel")
            mark("pending_after_cancel", rank, change)
        return result

    def execute_once(scheduler_output):
        nonlocal change
        tokens = scheduler_output.num_scheduled_tokens
        if list(tokens.values()) != [1] or not arm.is_file():
            return execute(scheduler_output)
        change = json.loads(arm.read_text())["change_id"]
        if not isinstance(change, str) or not change:
            raise RuntimeError("Missing skew change ID")
        del worker.execute_model
        mark(
            "execute",
            rank,
            change,
            request=next(iter(tokens)),
            epoch=connector.graph_startup.session_epoch,
        )
        async_cam_layout.tensor_model_parallel_all_gather = gather_once
        try:
            output = execute(scheduler_output)
        finally:
            async_cam_layout.tensor_model_parallel_all_gather = gather
        if output is not None:
            raise RuntimeError("Expected paired sample_tokens for held decode")
        mark("forward_done", rank, change)
        return output

    def sample_once(grammar_output):
        if change is None:
            return sample(grammar_output)
        del worker.sample_tokens
        mark("sample", rank, change)
        output = sample(grammar_output)
        mark("sample_done", rank, change)
        return output

    def finished(round_id):
        if change is None or change != round_id or not completed.query():
            raise RuntimeError("Old AllGather not complete at the TP device fence")
        mark("synced", rank, change)

    worker.execute_model = execute_once
    worker.sample_tokens = sample_once
    session.issue_cancel_copy = issue_cancel
    return finished


def record_tp(phase, change, worker) -> int:
    # sitecustomize also runs in the CLI and spawn helper. Only import the
    # runtime inside an initialized TP Worker, never during Python startup.
    from vllm.distributed.parallel_state import get_tp_group

    if sys.platform != "linux":
        raise RuntimeError("A3 TP evidence requires the Linux test container")
    tp = get_tp_group()
    rank = tp.rank_in_group
    runner = worker.model_runner
    group = tp.device_group
    backend = group._get_backend(worker.device)
    comm = backend.get_hccl_comm_name(rank, init_comm=False)
    if not comm or rank != worker.rank or tp.world_size != 2:
        raise RuntimeError("Expected the existing local TP2 communicator")
    addresses = [
        (name, param.data_ptr())
        for name, param in runner.model.named_parameters()
        if param.device.type == "npu" and param.numel()
    ]
    if not addresses:
        raise RuntimeError("No resident NPU model parameters")
    record = {
        "pid": os.getpid(),
        "pgid": os.getpgrp(),
        "tp_rank": rank,
        "cam_rank": runner.connector.world_rank,
        "epoch": runner.connector.graph_startup.session_epoch,
        "phase": phase,
        "change_id": change,
        "native": {
            "runner": id(runner),
            "model": id(runner.model),
            "group": id(group),
            "comm": comm,
            "handle": backend.get_hccl_comm(rank),
            "parameters": len(addresses),
            "addresses": hashlib.sha256(repr(addresses).encode()).hexdigest(),
        },
    }
    label = phase if phase == "bind" else f"{phase}-{change}"
    path = Path("/results") / f"tp-{os.getpgrp()}-{rank}-{label}.json"
    with path.open("x") as stream:
        json.dump(record, stream)
    return rank


def graph_record(rank, epoch, label, **fields):
    if sys.platform != "linux":
        raise RuntimeError("A3 graph evidence requires the Linux test container")
    pgid = os.getpgrp()
    path = Path("/results") / f"graph-{pgid}-{rank}-{label}.json"
    record = dict(
        pid=os.getpid(),
        pgid=pgid,
        rank=rank,
        epoch=epoch,
        ns=time.monotonic_ns(),
        wall_ns=time.time_ns(),
        **fields,
    )
    with path.open("x") as stream:
        json.dump(record, stream)


def graph_capture(runner, rank, epoch):
    # This event runs on the graph owner, never on the Cancel thread.
    import torch

    attention = runner.afd_expected_role == "attention"
    native: dict[str, int | str] = dict(runner=id(runner), model=id(runner.model))
    config = runner.vllm_config.compilation_config
    if attention:
        manager = runner.cudagraph_manager
        native["manager"] = id(manager)
        buckets = sorted({int(desc.num_tokens) for desc in manager.graphs})
        addresses = [
            (name, p.data_ptr())
            for name, p in runner.model.named_parameters()
            if p.device.type == "npu" and p.numel()
        ]
    else:
        executor = runner._layered_executor
        native["layered"] = id(executor)
        buckets = []
        addresses = [
            t.data_ptr()
            for table in (
                executor.w13,
                executor.w2,
                executor.w13_scale,
                executor.w2_scale,
                executor.w13_bias,
                executor.w2_bias,
            )
            for t in table
        ]
        if runner._graph_capture_count != 1 or runner._graph is None:
            raise RuntimeError("Expected one live FFN graph")
    if not addresses:
        raise RuntimeError("Missing graph weight storage")
    native["weights"] = hashlib.sha256(repr(addresses).encode()).hexdigest()
    trace = {}
    if os.environ.get("AFD_A3_TRACE_GRAPH"):
        # Query on the graph owner while this communicator is live.
        from afd_plugin.connectors.npu.async_cam_runtime.async_cam_window import (
            query_hccl_window,
        )

        group = runner.connector.group_name
        window = query_hccl_window(group, rank)
        trace = {"comm": group, "address": window.address, "bytes": window.size}
    graph_record(
        rank,
        epoch,
        f"captured-{epoch}",
        native=native,
        buckets=buckets,
        mode=config.cudagraph_mode.name,
        allocated=torch.npu.memory_allocated(),
        reserved=torch.npu.memory_reserved(),
        **trace,
    )


def graph_observer():
    bound: weakref.ReferenceType | None = None
    recorded = set()

    def observe(name, args):
        nonlocal bound
        if name == "afd.graph.released":
            change, rank, epoch = args
            graph_record(rank, epoch, f"released-{change}")
            return
        if name == "afd.worker.graph":
            phase, change, worker = args
            runner = worker.model_runner
            if phase == "bind":
                bound = weakref.ref(runner)
                return
        elif name == "afd.worker.cancel":
            if bound is None or bound() is None:
                raise RuntimeError("Cancel without a live graph worker")
            runner = bound()
            phase, change = "cancel", args[0]
        elif name in ("afd.graph.captured", "afd.graph.replay"):
            runner = args[0]
        else:
            return
        rank = runner.connector.world_rank
        epoch = runner.connector.graph_startup.session_epoch
        if name == "afd.graph.captured":
            graph_capture(runner, rank, epoch)
        elif name == "afd.graph.replay":
            size = int(args[1].num_tokens)
            key = (epoch, size)
            # Ignore capture warmup and the recovery _dummy_run. The driver
            # opens the interval only around its post-ready HTTP requests.
            if key not in recorded and (
                Path("/results/graph-requests").exists()
                or Path(f"/results/graph-requests-{size}").exists()
            ):
                graph_record(rank, epoch, f"request-{epoch}-{size}", size=size)
                recorded.add(key)
        else:
            details: dict[str, int | bool] = {}
            if runner.afd_expected_role == "ffn":
                details.update(
                    pending=runner._graph_pending,
                    replays=runner._graph_replay_count,
                    exited=runner._graph_receiver_exited,
                )
            graph_record(rank, epoch, f"{phase}-{change}", **details)

    return observe


def install(event: str | None, selected_rank: int | None) -> None:
    tp_rank = None
    slot = os.environ.get("AFD_A3_SKEW")
    finished = None

    def inject(name: str, args: tuple) -> None:
        nonlocal tp_rank, finished
        if name == "afd.worker.tp":
            tp_rank = record_tp(*args)
            if slot == "A0":
                phase, change, worker = args
                if phase == "bind":
                    finished = install_skew(worker, tp_rank)
                elif phase == "finished":
                    if finished is None:
                        raise RuntimeError("Missing TP2 skew gate")
                    finished(change)
                    finished = None
            return
        if slot and name == "afd.cam.candidate":
            # Conservative host bound: all ranks still have to complete the
            # candidate handshake before any old CAM group can be destroyed.
            change, rank, _ = args
            mark("candidate", rank, change, slot=slot)
            return
        if slot == "A0" and name == "afd.worker.cancel":
            if tp_rank is None:
                raise RuntimeError("Cancel before A0 TP binding")
            mark("cancel_begin", tp_rank, args[0])
            return
        if name != event:
            return
        if sys.platform != "linux":
            raise RuntimeError("A3 injection requires the Linux test container")
        change, rank, deadline = args
        if selected_rank is not None and rank != selected_rank:
            return
        reached = time.monotonic()
        if reached >= deadline:
            raise TimeoutError(f"Missed injection boundary: {event}")
        if event == "afd.worker.cancel":
            # Both ranks share the same DP index. Check that the other rank
            # reached Prepare before TP0's held command expired.
            if tp_rank == 1:
                peer = Path("/results") / f"peer-{change}.json"
                peer.write_text(
                    json.dumps(
                        {
                            "pid": os.getpid(),
                            "pgid": os.getpgrp(),
                            "tp_rank": tp_rank,
                            "reached": reached,
                            "deadline": deadline,
                        }
                    )
                )
                return
            # Hold the accepted command, not the API thread or the whole process.
            time.sleep(max(0, deadline - time.monotonic()))
        record = {
            "change_id": change,
            "event": event,
            "rank": rank,
            "tp_rank": tp_rank,
            "pid": os.getpid(),
            "pgid": os.getpgrp(),
            "reached": reached,
            "deadline": deadline,
            "observed": time.monotonic(),
        }
        path = Path("/results") / f"hit-{rank}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record) + "\n")
        temporary.replace(path)
        if event == "afd.cam.candidate":
            # Both F1 workers must be inside their new group before the driver
            # kills the private process group. Neither may publish candidate.
            os.kill(os.getpid(), signal.SIGSTOP)
            raise RuntimeError("Stopped replacement unexpectedly resumed")
        if event != "afd.worker.cancel":
            raise RuntimeError(f"A3 injected failure: {event}")

    if os.environ.get("AFD_A3_GRAPH"):
        sys.addaudithook(graph_observer())
    sys.addaudithook(inject)


if __name__ == "sitecustomize":
    install(*json.loads(os.environ.get("AFD_A3_INJECTION", "[null, null]")))
