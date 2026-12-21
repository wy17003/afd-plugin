# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A3 service sitecustomize, or a standalone native TP rank when run directly."""

import ctypes
import hashlib
import json
import os
import signal
import struct
import sys
import threading
import time
import traceback
import weakref
from pathlib import Path

SKEW_DIR = Path("/results/skew")
GATE_SECONDS = 60
POLL_SECONDS = 0.01
STALL_SAMPLE_SECONDS = 45
STALL_SAMPLES = 2
DISPATCH_HEADER = struct.Struct("<5q")
ACL_MEMCPY_DEVICE_TO_HOST = 2
TP_WIDTH = 2
TP_PROBE_ELEMENTS = 32


def physical_die() -> int:
    import torch
    from vllm.platforms import current_platform

    return current_platform.visible_device_id_to_physical_device_id(
        torch.npu.current_device()
    )


def native_tp_rank(rank: int, generation: int, address: str, folder: Path) -> None:
    """Exercise a real vLLM TP group without loading weights or joining CAM."""
    import torch
    import torch_npu  # noqa: F401
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm_ascend.ascend_config import init_ascend_config

    if sys.platform != "linux":
        raise RuntimeError("Native TP rank requires the Linux test container")
    record: dict = dict(
        pid=os.getpid(), rank=rank, generation=generation, address=address
    )

    def trace(stage: str) -> None:
        row = dict(record, stage=stage, ns=time.monotonic_ns(), wall_ns=time.time_ns())
        print(json.dumps(row), flush=True)

    trace("device.begin")
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    record["die"] = physical_die()
    if record["die"] != int(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")[rank]):
        raise RuntimeError(f"Unexpected physical DIE: {record}")
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=TP_WIDTH,
            distributed_executor_backend="mp",
            disable_custom_all_reduce=True,
        )
    )
    with set_current_vllm_config(config):
        init_ascend_config(config)
        trace("world.begin")
        parallel_state.init_distributed_environment(
            TP_WIDTH, rank, address, rank, backend="hccl"
        )
        trace("tp.begin")
        parallel_state.initialize_model_parallel(TP_WIDTH, backend="hccl")
        tp = parallel_state.get_tp_group()
        if tp.world_size != TP_WIDTH or tp.rank_in_group != rank:
            raise RuntimeError("Unexpected native TP assignment")
        trace("tp.created")
        values = [generation * TP_WIDTH + i + 1 for i in range(TP_WIDTH)]
        local = torch.full(
            (TP_PROBE_ELEMENTS,), values[rank], dtype=torch.bfloat16, device=device
        )
        torch.npu.synchronize()
        trace("all_reduce.begin")
        reduced = tp.all_reduce(local.clone())
        torch.npu.synchronize()
        if reduced.cpu().tolist() != [sum(values)] * TP_PROBE_ELEMENTS:
            raise RuntimeError("Native TP AllReduce mismatch")
        trace("all_gather.begin")
        gathered = tp.all_gather(local, dim=0)
        torch.npu.synchronize()
        if gathered.cpu().tolist() != [
            v for v in values for _ in range(TP_PROBE_ELEMENTS)
        ]:
            raise RuntimeError("Native TP AllGather mismatch")
        backend = tp.device_group._get_backend(device)
        comm = backend.get_hccl_comm_name(rank, init_comm=False)
        if not comm:
            raise RuntimeError("No HCCL communicator after TP collectives")
        record.update(
            comm=comm,
            stream=backend.get_coll_stream_id(device),
            reduced=sum(values),
            gathered=values,
            ns=time.monotonic_ns(),
        )
        trace("checked")
        path = folder / f"rank-{rank}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(path)
        if generation == 0:
            # Keep the first communicator alive until both ranks are SIGKILLed.
            signal.pause()
            raise RuntimeError("Unexpected wakeup of original TP rank")
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()
        trace("closed")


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
    if os.environ.get("AFD_A3_CHECK_DIE") and phase == "bind":
        record["die"] = physical_die()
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
    if os.environ.get("AFD_A3_CHECK_DIE"):
        native["die"] = physical_die()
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


def dispatch_headers(runner):
    """Read only the current F's compact headers, never payloads or peer memory."""
    # sitecustomize also runs in non-Worker processes without an NPU context.
    import acl
    import torch
    from afd_async_common import ALIGNMENT, HarnessConfig, window_requirements

    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_window import (
        query_hccl_window,
    )

    cam = runner.connector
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
    torch.npu.set_device(runner.device)
    window = query_hccl_window(cam.group_name, cam.world_rank)
    size = window_requirements(config)["moe_min_bytes"]
    stride = (size - ALIGNMENT) // cam.attn_size
    if size > window.size or stride < DISPATCH_HEADER.size:
        raise RuntimeError("Invalid local DispatchRecv layout")
    buf = ctypes.create_string_buffer(DISPATCH_HEADER.size)
    headers = []
    for source in range(cam.attn_size):
        status = acl.rt.memcpy(
            ctypes.addressof(buf),
            len(buf),
            window.address + source * stride,
            len(buf),
            ACL_MEMCPY_DEVICE_TO_HOST,
        )
        if status:
            raise RuntimeError(f"DispatchRecv header read failed: {status}")
        headers.append(DISPATCH_HEADER.unpack(buf.raw))
    return headers


def diagnose_graph(runner, slot, change, rank, epoch):
    """Observe one newly captured generation; never gate or advance recovery."""
    cam = runner.connector
    attention = slot.startswith("A")
    path = Path("/results") / f"verify-{change}-{rank}.jsonl"
    done = threading.Event()
    overrides = []

    def emit(stage, **details):
        row = dict(
            ns=time.monotonic_ns(),
            wall_ns=time.time_ns(),
            pid=os.getpid(),
            tid=threading.get_native_id(),
            slot=slot,
            rank=rank,
            epoch=epoch,
            change_id=change,
            stage=stage,
            **details,
        )
        if not attention:
            row.update(
                replays=runner._graph_replay_count, pending=runner._graph_pending
            )
        with path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def sample():
        # A failed device can block a D2H copy. Persist all CPU evidence first
        # and keep the sampler off the verification and receiver threads.
        for _ in range(STALL_SAMPLES):
            if done.wait(STALL_SAMPLE_SECONDS):
                return
            frames = sys._current_frames()
            stacks = {
                thread.native_id: [
                    f"{Path(f.filename).name}:{f.name}:{f.lineno}"
                    for f in traceback.extract_stack(frames[thread.ident])
                ]
                for thread in threading.enumerate()
                if thread.ident in frames
            }
            del frames
            emit("stall", stacks=stacks)
            if (
                not attention
                and not done.is_set()
                and runner._graph_pending
                and not os.environ.get("AFD_A3_FORENSICS")
            ):
                try:
                    emit("headers.begin")
                    emit("headers.end", headers=dispatch_headers(runner))
                except Exception as exc:
                    emit("headers.error", error=str(exc))
                    return

    def profile(frame, event, arg):
        # Trace only the direct device fence of verify_afd_graph, not every
        # torch.npu.synchronize in the process or an extra diagnostic fence.
        if (
            event in ("call", "return")
            and frame.f_code.co_name == "synchronize"
            and frame.f_back
            and frame.f_back.f_code.co_name == "verify_afd_graph"
        ):
            emit(f"synchronize.{event}")
        elif (
            event in ("c_call", "c_return", "c_exception")
            and arg.__name__ == "item"
            and frame.f_code.co_name == "verify_afd_graph"
        ):
            emit(f"finite_item.{event}")

    def watch(owner, method):
        original = getattr(owner, method)

        def observed(*args, **kwargs):
            if method in ("_publish", "phase") and args[0] != "probe":
                return original(*args, **kwargs)
            emit(method + ".begin")
            trace = method == "verify_afd_graph"
            if trace:
                prior = sys.getprofile()
                sys.setprofile(profile)
            try:
                result = original(*args, **kwargs)
            except Exception as exc:
                emit(method + ".error", error=str(exc))
                raise
            finally:
                if trace:
                    sys.setprofile(prior)
            emit(method + ".end")
            return result

        overrides.append((owner, method, vars(owner).get(method)))
        setattr(owner, method, observed)

    def finish():
        done.set()
        for owner, method, prior in reversed(overrides):
            if prior is None:
                delattr(owner, method)
            else:
                setattr(owner, method, prior)
        emit("verified")

    emit("captured")
    watch(cam.graph_startup, "_publish")
    watch(cam.graph_startup, "phase")
    watch(cam, "verify_session")
    if attention:
        watch(runner, "verify_afd_graph")
        watch(runner, "_dummy_run")
        watch(runner.cudagraph_manager, "run_fullgraph")
        watch(cam, "_run_attention_startup")
        watch(cam, "send_attn_output")
        watch(cam, "recv_ffn_output")
        watch(cam, "wait_graph_device")
    else:
        watch(runner, "_submit_graph")
        watch(runner, "_complete_graph")
    threading.Thread(target=sample, name="A3GraphDiagnostic", daemon=True).start()
    return finish


def observe_startup_error(change, rank, event):
    """Record receipt from the real Store, not an RPC or a log substring."""
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
        AsyncCAMGraphStartup,
    )

    check = AsyncCAMGraphStartup._check_store_failure
    lock = threading.Lock()
    observed = False

    def checked(startup):
        nonlocal observed
        try:
            check(startup)
        except Exception as exc:
            if str(exc) == f"A3 injected failure: {event}":
                with lock:
                    if not observed:
                        graph_record(
                            rank,
                            startup.session_epoch,
                            f"received-{change}",
                            error=str(exc),
                        )
                        observed = True
            raise

    AsyncCAMGraphStartup._check_store_failure = checked


def inject_profile_failure(change, rank, deadline, event, inject):
    from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
        AFDNPUAttentionModelRunnerV2,
    )

    def profile(runner, *args, **kwargs):
        startup = runner.connector.graph_startup
        publish = startup.fail
        owner = threading.get_ident()

        def hold_owner(error):
            publish(error)
            if (
                threading.get_ident() != owner
                or str(error) != f"A3 injected failure: {event}"
            ):
                return
            # Keep the TCPStore owner alive until the driver has verified all
            # surviving services. A disconnect cannot substitute for delivery.
            graph_record(rank, startup.session_epoch, f"holding-{change}")
            release = Path("/results") / f"release-{change}"
            limit = min(deadline, time.monotonic() + GATE_SECONDS)
            while not release.exists() and time.monotonic() < limit:
                time.sleep(POLL_SECONDS)

        startup.fail = hold_owner
        inject(event, (change, rank, deadline))

    AFDNPUAttentionModelRunnerV2.profile_run = profile


def inject_receiver_failure(runner, change, rank, event, inject):
    startup = runner.connector.graph_startup
    wait = startup._wait
    probing = threading.Event()

    def waiting(keys, deadline=None):
        if any("/probe/" in key for key in keys):
            probing.set()
        return wait(keys, deadline)

    def complete():
        if not runner._service_announced or not probing.wait(GATE_SECONDS):
            raise RuntimeError("Receiver did not reach the graph probe wait")
        graph_record(
            rank,
            startup.session_epoch,
            f"probing-{change}",
            pending=runner._graph_pending,
            replays=runner._graph_replay_count,
        )
        inject(event, (change, rank, startup.deadline))

    startup._wait = waiting
    runner._complete_graph = complete


def graph_observer():
    bound: weakref.ReferenceType | None = None
    recorded = set()
    slot = os.environ.get("AFD_A3_DIAGNOSE_GRAPH")
    finish = None

    def observe(name, args):
        nonlocal bound, finish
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
            if slot and runner.connector._recovery.change_id:
                finish = diagnose_graph(
                    runner, slot, runner.connector._recovery.change_id, rank, epoch
                )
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
            if phase == "verified" and finish is not None:
                finish()
                finish = None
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
    propagation = os.environ.get("AFD_A3_PROPAGATION")
    finished = None

    def inject(name: str, args: tuple) -> None:
        nonlocal tp_rank, finished
        if propagation and name == "afd.cam.candidate":
            change, rank, deadline = args
            observe_startup_error(change, rank, propagation)
            if event == "profile-A0" and rank == selected_rank:
                inject_profile_failure(change, rank, deadline, event, inject)
            return
        if event == "receiver-F1" and name == "afd.graph.captured":
            runner = args[0]
            change = runner.connector._recovery.change_id
            rank = runner.connector.world_rank
            if change and rank == selected_rank:
                inject_receiver_failure(runner, change, rank, event, inject)
            return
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
    if os.environ.get("AFD_A3_FORENSICS"):
        from afd_recovery_evidence import install_evidence

        install_evidence(
            os.environ["AFD_A3_FORENSICS"], os.getenv("AFD_A3_REPLACEMENT")
        )
elif __name__ == "__main__":
    native_tp_rank(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
