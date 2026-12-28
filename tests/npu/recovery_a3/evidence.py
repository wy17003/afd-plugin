# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One line per actual execution path and CAM epoch, outside graph capture."""

import hashlib
import json
import os
import time
import weakref
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event

# int64 word offsets in afd_pull_layout.h. Read only at the completed probe.
PULL_EPOCH = 0
PULL_INBOX_STRIDE = 10
PULL_COMPLETED = 96
PULL_STOP = 104


def trace(change, stage, rank=None, epoch=None, **fields):
    record = dict(
        ns=time.monotonic_ns(),
        pid=os.getpid(),
        change=str(change),
        service=os.environ["AFD_E2E_PROCESS_ROLE"].split("-")[0],
        stage=stage,
        rank=rank,
        epoch=epoch,
        **fields,
    )
    with Path("/results/stages.jsonl").open("a") as out:
        out.write(json.dumps(record) + "\n")


def cam_stage(cam, change, stage, startup=None):
    fields = {}
    if stage == "probe" and os.environ["AFD_SWITCH_CASE"].startswith(
        ("p7-", "p9-pull", "p10-seq")
    ):
        import torch

        state = cam.comm_args.view(torch.int64)
        fields["device_epoch"] = int(state[PULL_EPOCH].item())
        fields["inbox_stride"] = int(state[PULL_INBOX_STRIDE].item())
        fields["stop"] = int(state[PULL_STOP].item())
        if cam.world_rank >= cam.attn_size:
            fields["completed"] = int(state[PULL_COMPLETED].item())
    if stage == "candidate" and startup is not None:
        # Both windows are live here. This snapshot includes non-allocator memory.
        import torch

        fields["free"] = torch.npu.mem_get_info()[0]
    trace(
        change,
        stage,
        cam.world_rank,
        (startup or cam.graph_startup).session_epoch,
        **fields,
    )


def graph_resources(runner, stage):
    # Read the native handles, not just the manager's requested pool.
    import torch

    target = runner.cudagraph_manager
    draft = runner._draft_graph_manager()
    pools = {}
    for role, manager in (("target", target), ("draft", draft)):
        if manager is not None:
            ids = {tuple(graph.pool()) for graph in manager.graphs.values()}
            if ids != {tuple(manager.pool)}:
                raise RuntimeError(f"Inconsistent {role} graph pools: {ids}")
            pools[role] = ids.pop()
    if stage == "old":
        # Do not keep captured outputs alive or snapshot a serving allocator.
        runner._a3_outputs = [
            weakref.ref(t) for t in (target.hidden_states, *target.aux_hidden_states)
        ]
        return {"graph_pools": pools}

    refs = vars(runner).pop("_a3_outputs", [])
    usage: dict[str, dict[str, int]] = {}
    device = torch.npu.current_device()
    for segment in torch.npu.memory_snapshot():
        pool = tuple(segment["segment_pool_id"])
        if pool == (0, 0) or segment["device"] != device:
            continue
        sizes = usage.setdefault(str(pool), {})
        for key in ("allocated_size", "active_size", "total_size"):
            sizes[key] = sizes.get(key, 0) + segment[key]
    return {
        "graph_pools": pools,
        "old_outputs_alive": [i for i, ref in enumerate(refs) if ref() is not None],
        "pool_bytes": usage,
    }


def resources(worker, command, stage):
    # Only the isolated Worker has initialized the native groups.
    import torch
    from vllm.distributed.parallel_state import get_tp_group, get_world_group

    runner = worker.model_runner
    if (
        stage == "old"
        and os.environ["AFD_SWITCH_CASE"] == "p5-g1"
        and worker.afd_expected_role == "ffn"
    ):
        if not (runner._service_announced and runner._graph_pending):
            raise RuntimeError("Missing idle FULL receiver during preparation")
        cam_stage(runner.connector, command.change_id, "idle_receiver")
    model = runner.get_model()
    addresses = [p.data_ptr() for p in model.parameters()]
    if not addresses:
        raise RuntimeError("Missing model parameters")
    tp = get_tp_group()
    native = [id(get_world_group()), id(tp), id(model)]
    pull = {}
    case = os.environ["AFD_SWITCH_CASE"]
    if worker.afd_expected_role == "attention" and case in (
        "p9-target",
        "p9-graphs",
        "p5-g3",
    ):
        pull.update(graph_resources(runner, stage))
    if case.startswith("p9-"):
        ffn = worker.afd_expected_role == "ffn"
        draft = runner.draft_model if ffn else runner.speculator.model
        layers = tuple(draft.get_experts_layer_indices())
        if not layers or layers != runner.connector.graph_startup.draft_layers:
            raise RuntimeError(f"DSpark model/plan mismatch: {layers}")
        native.append(id(draft))
        addresses.extend(p.data_ptr() for p in draft.parameters())
        if ffn:
            executor = runner._mega_executor or runner._layered_executor
            if (
                executor.quantization != "W4A8"
                or executor.layer_ids != runner.layer_ids
                or not set(layers) < set(executor.layer_ids)
            ):
                raise RuntimeError("DSpark requires a combined W4A8 expert table")
            native.append(id(executor))
            addresses.extend(w.data_ptr() for w in (*executor.w13, *executor.w2))
        pull["draft_layers"] = layers
    if case.startswith(("p7-", "p9-pull", "p10-seq")):
        cam = runner.connector
        pull.update(state=cam.comm_args.data_ptr(), group=cam.group_name)
        if worker.afd_expected_role == "ffn":
            mega = runner._mega_executor
            if (
                runner.session is not cam.ffn_session()
                or mega.comm_args is not cam.comm_args
                or mega.group_name != cam.group_name
                or mega.quantization != "W4A8"
            ):
                raise RuntimeError("Mega executor is not bound to the live Pull state")
            native.extend(
                [id(mega), mega.scratch.data_ptr(), mega.layer_map.data_ptr()]
            )
    if tp.world_size > 1:
        group = tp.device_group
        backend = group._get_backend(worker.device)
        comm = backend.get_hccl_comm_name(tp.rank_in_group, init_comm=False)
        if not comm or worker.rank != tp.rank_in_group:
            raise RuntimeError("Missing original TP communicator")
        native.extend([id(group), comm])
        # On local DP2 the handle lookup can initialize another communicator
        # because both replicas use TP ranks 0 and 1. Only observe the name.
        if os.environ["AFD_SWITCH_CASE"] != "p6-sp":
            native.append(backend.get_hccl_comm(tp.rank_in_group))
    trace(
        command.change_id,
        stage,
        runner.connector.world_rank,
        native=native,
        weights=hashlib.sha256(json.dumps(addresses).encode()).hexdigest(),
        free=torch.npu.mem_get_info()[0],
        **pull,
    )


def candidate_plan(cam, change):
    plan = cam.graph_startup.plan
    trace(change, "prepare", cam.world_rank, cam.graph_startup.session_epoch)
    cam._a3_attempt = change
    cam._a3_rejected = False
    if (
        cam.world_rank == cam.attn_size + cam.ffn_size // 2
        and Path(f"/results/reject-{change}").exists()
    ):
        trace(change, "rejected", cam.world_rank)
        return replace(plan, executor_error="F1 rejected candidate")
    return plan


def before_capture(runner):
    # All ranks have finished paired warmup. Fail on a TP1 FFN worker before
    # native capture so no Attention TP peer is stranded in a collective.
    command = runner.afd_recovery.command
    cam = runner.connector
    if (
        command is not None
        and os.environ["AFD_SWITCH_CASE"] == "p5-g6"
        and cam.world_rank == cam.attn_size + cam.ffn_size // 2
    ):
        cam_stage(cam, command.change_id, "recapture_injected")
        raise RuntimeError("P5 injected FFN recapture failure")


def captured(runner):
    state = runner.afd_recovery
    change = state.command.change_id if state.command else state.replacement
    if change:
        cam_stage(runner.connector, change, "f_captured")


def hold_before_cs(cam, header):
    # The parent kills the entire F1 process group after observing this
    # transaction. Never let a missed injection silently release the CS.
    if (
        os.environ["AFD_SWITCH_CASE"] == "p3-s3"
        and cam.world_rank == cam.attn_size + cam.ffn_size // 2
        and os.environ["AFD_E2E_PROCESS_ROLE"] == "F1-cold"
        and Path("/results/armed").exists()
    ):
        source, layer = header[1:3].cpu().tolist()
        Path("/results/selected").write_text(
            json.dumps([source, layer, time.monotonic_ns()])
        )
        Event().wait(timeout=60)
        raise TimeoutError("P3 missed the F1 kill point")


SKEW = Path("/results/skew")
GATE_TIMEOUT = 60
POLL_INTERVAL = 0.01


def before_candidate(cam, change):
    # Fail inside the existing Store error propagation scope, before ACK.
    if os.environ["AFD_SWITCH_CASE"] == "p4-t5" and cam.world_rank == 1:
        trace(change, "injected", cam.world_rank)
        raise RuntimeError("P4 injected A0 TP1 candidate failure")


def skew_mark(rank, stage, **details):
    path = SKEW / f"{rank}-{stage}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(ns=time.monotonic_ns(), pid=os.getpid(), **details)))
    tmp.replace(path)


def arm_gather(worker, schedule):
    # As in the Step 2.1 D+ probe, hold the original call, never add a collective.
    if (
        os.environ["AFD_SWITCH_CASE"] not in ("p4-t3", "p4-seq", "p10-seq")
        or os.environ["AFD_E2E_PROCESS_ROLE"] != "A0-cold"
        or list(schedule.num_scheduled_tokens.values()) != [1]
        or "_a3_gather" in vars(worker)
        or not SKEW.is_dir()
    ):
        return
    import torch

    from afd_plugin.connectors.npu.async_cam_runtime import async_cam_layout

    rank = worker.rank
    gather = async_cam_layout.tensor_model_parallel_all_gather
    done = worker._a3_gather = torch.npu.Event()
    cam = worker.model_runner.connector

    def wait_until(ready):
        deadline = time.monotonic() + GATE_TIMEOUT
        while not ready():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Missing TP{rank} skew gate")
            time.sleep(POLL_INTERVAL)

    hold_combine = rank == 1 and os.environ["AFD_SWITCH_CASE"] == "p10-seq"
    if hold_combine:
        session = cam.ffn_session()
        combine = session.combine

        def delayed_combine(stage, **args):
            del session.combine
            torch.npu.current_stream().synchronize()
            if not cam.has_pending_attention:
                raise RuntimeError("Missing published TP1 shard")
            skew_mark(
                rank,
                "before",
                request=next(iter(schedule.num_scheduled_tokens)),
                epoch=cam.graph_startup.session_epoch,
                shape=[args["batch_size"], args["hidden_size"]],
                dtype=str(args["expand_x"].dtype),
                dim=0,
            )
            wait_until((SKEW / "0-held.json").is_file)
            return combine(stage, **args)

        session.combine = delayed_combine

    def gather_once(tensor, dim):
        async_cam_layout.tensor_model_parallel_all_gather = gather
        prior = torch.npu.Event()
        prior.record()
        if hold_combine:
            if cam.has_pending_attention or tensor.count_nonzero().item():
                raise RuntimeError("Cancelled Pull shard was not neutral")
            skew_mark(
                rank,
                "neutral",
                shape=list(tensor.shape),
                dtype=str(tensor.dtype),
                dim=dim,
            )
        else:
            skew_mark(
                rank,
                "before",
                request=next(iter(schedule.num_scheduled_tokens)),
                epoch=cam.graph_startup.session_epoch,
                shape=list(tensor.shape),
                dtype=str(tensor.dtype),
                dim=dim,
            )
            if rank == 1:
                wait_until((SKEW / "0-held.json").is_file)
        skew_mark(rank, "submit")
        output = gather(tensor, dim)
        done.record()
        if rank == 0:
            wait_until(prior.query)
            if done.query():
                raise RuntimeError("AllGather already completed without TP1")
            skew_mark(rank, "pending")
            for peer in (0, 1):
                wait_until((SKEW / f"{peer}-cancel.json").is_file)
            if done.query():
                raise RuntimeError("AllGather not pending through both Cancels")
            skew_mark(rank, "held")
        return output

    async_cam_layout.tensor_model_parallel_all_gather = gather_once


def hold_draft(cam, layer):
    if (
        os.environ["AFD_SWITCH_CASE"] != "p9-pull"
        or cam.world_rank != 0
        or layer not in cam.graph_startup.draft_layers
        or vars(cam).get("_a3_batch") is None
        or "_a3_draft_gate" in vars(cam)
        or not Path("/results/armed").exists()
    ):
        return
    # At an actual business proposal: Dispatch has published but Python has
    # not entered Combine. Release only through the real cancellation channel.
    import torch

    torch.npu.current_stream().synchronize()
    cam._a3_draft_gate = Event()
    Path("/results/selected").write_text(
        json.dumps(
            dict(
                pid=os.getpid(),
                epoch=cam.graph_startup.session_epoch,
                layer=layer,
                ns=time.monotonic_ns(),
            )
        )
    )
    if not cam._a3_draft_gate.wait(GATE_TIMEOUT):
        raise TimeoutError("Draft publication did not receive cancellation")


def skew_progress(worker, command, phase):
    cam = worker.model_runner.connector
    gate = vars(cam).get("_a3_draft_gate")
    if gate is not None:
        if not cam.has_pending_attention:
            raise RuntimeError("Draft publication lost before the device fence")
        cam_stage(cam, command.change_id, f"draft_{phase}")
        if phase == "cancel":
            cam._a3_cancel_change = command.change_id
            gate.set()
    done = vars(worker).get("_a3_gather")
    if done is None:
        return
    if phase == "synced" and not done.query():
        raise RuntimeError("Incomplete TP AllGather after device sync")
    skew_mark(worker.rank, phase, change=command.change_id)


def shutdown(stage):
    line = f"AFD_EXIT pid={os.getpid()} stage={stage} at={time.monotonic():.9f}"
    os.write(1, (line + "\n").encode())


def report(owner, epoch, rank, feature, detail=""):
    seen = vars(owner).setdefault("_a3_seen", set())
    if (epoch, feature) not in seen:
        seen.add((epoch, feature))
        line = f"AFD_PROOF epoch={epoch} rank={rank} feature={feature} {detail}"
        os.write(1, (line + "\n").encode())


def experts(runner, header):
    # Only sample eager results until all draft layers have handled real rows.
    # Empty Pull scans carry the first target ID, never count them as drafts.
    cam = runner.connector
    epoch = cam.graph_startup.session_epoch
    layers = cam.graph_startup.draft_layers
    seen = vars(cam).setdefault("_a3_experts", {}).setdefault(epoch, set())
    if len(seen) == len(layers):
        return
    rows, _, layer = header[:3].cpu().tolist()
    if rows > 0 and layer in layers:
        seen.add(layer)
        if len(seen) == len(layers):
            emit(cam, "draft_experts", sorted(seen))
            emit(cam, (runner._mega_executor or runner._layered_executor).quantization)


def emit(connector, feature, detail=""):
    case = os.environ.get("AFD_SWITCH_CASE", "")
    if case.startswith(("p6-", "p9-")):
        if feature == "target_replay" and vars(connector).get("_a3_rejected", False):
            feature = "rejected_replay"
        change = vars(connector).get("_a3_attempt", connector.afd_config.change_id)
        epoch = connector.graph_startup.session_epoch
        seen = vars(connector).setdefault("_a3_seen", set())
        key = (change, epoch, feature)
        if key not in seen:
            seen.add(key)
            trace(change or "cold", feature, connector.world_rank, epoch, detail=detail)
        return
    if case.startswith("p5-"):
        if feature in ("target_replay", "ffn_replay"):
            change = vars(connector).get("_a3_attempt", connector.afd_config.change_id)
            rejected = vars(connector).get("_a3_rejected", False)
            key = (change, connector.graph_startup.session_epoch, rejected)
            if vars(connector).get("_a3_replay") != key:
                connector._a3_replay = key
                cam_stage(
                    connector,
                    change or "cold",
                    "rejected_replay" if rejected else feature,
                )
        return
    report(
        connector,
        connector.graph_startup.session_epoch,
        connector.world_rank,
        feature,
        detail,
    )


@contextmanager
def batch(state, req_ids):
    # Only actual Worker execute/sample invocations enter this scope, never
    # profile, capture or recovery's dummy decode. Join both DBO threads first.
    connector = state.connector
    if not req_ids or state.command is not None:
        yield
        return
    observed: dict[str, str] = {}
    connector._a3_batch = observed
    try:
        yield
        if state.command is None:
            emit(connector, "model")
            if all(
                f"{event}{i}" in observed for i in (0, 1) for event in ("hook", "recv")
            ):
                emit(connector, "dbo", "hooks=0,1 receives=0,1")
            for key in ("sp", "target_replay", "draft_replay", "proposal"):
                if key in observed:
                    emit(connector, key, observed[key])
    finally:
        connector._a3_batch = None


def mark(connector, feature, detail=""):
    current = vars(connector).get("_a3_batch")
    if current is not None:
        current[feature] = detail


def stage(connector, index):
    mark(connector, f"hook{index}")


def received(connector, index):
    mark(connector, f"recv{index}")


def shard(connector, layout, output):
    if (
        layout.tp_size == 2
        and not layout.requires_tp_all_gather
        and layout.local_tokens == output.shape[0] > 0
    ):
        mark(connector, "sp", f"tp={layout.tp_rank} rows={layout.local_tokens}")


def queued(sentinel, queue):
    if not sentinel.engine.vllm_config.scheduler_config.async_scheduling:
        return
    requests = {
        rid
        for future, schedule, _ in queue
        if not future.done()
        for rid in schedule.num_scheduled_tokens
    }
    if len(requests) > 1:
        if os.environ.get("AFD_SWITCH_CASE", "").startswith("p6-"):
            generation = sentinel._generation
            change = vars(sentinel).get("_a3_attempt", "scheduler")
            if vars(sentinel).get("_a3_queue") != (change, generation):
                sentinel._a3_queue = (change, generation)
                trace(
                    change,
                    "async",
                    sentinel.engine.engine_index,
                    generation=generation,
                    batches=len(queue),
                    requests=len(requests),
                )
            return
        report(
            sentinel,
            sentinel._generation,
            sentinel.engine.engine_index,
            "async",
            f"batches={len(queue)} requests={len(requests)}",
        )
