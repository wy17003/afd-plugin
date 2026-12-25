# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One line per actual execution path and CAM epoch, outside graph capture."""

import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event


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
    trace(change, stage, cam.world_rank, (startup or cam.graph_startup).session_epoch)


def resources(worker, command, stage):
    # Only the isolated Worker has initialized the native groups.
    import torch
    from vllm.distributed.parallel_state import get_tp_group, get_world_group

    runner = worker.model_runner
    model = runner.get_model()
    addresses = [p.data_ptr() for p in model.parameters()]
    if not addresses:
        raise RuntimeError("Missing model parameters")
    trace(
        command.change_id,
        stage,
        runner.connector.world_rank,
        native=[id(get_world_group()), id(get_tp_group()), id(model)],
        weights=hashlib.sha256(json.dumps(addresses).encode()).hexdigest(),
        free=torch.npu.mem_get_info()[0],
    )


def candidate_plan(cam, change):
    plan = cam.graph_startup.plan
    trace(change, "prepare", cam.world_rank, cam.graph_startup.session_epoch)
    if cam.world_rank == 4 and Path(f"/results/reject-{change}").exists():
        trace(change, "rejected", cam.world_rank)
        return replace(plan, executor_error="P3 F1 rejected candidate")
    return plan


def hold_before_cs(cam, header):
    # The parent kills the entire F1 process group after observing this
    # transaction. Never let a missed injection silently release the CS.
    if (
        os.environ["AFD_P3_CASE"] == "p3-s3"
        and cam.world_rank == 4
        and os.environ["AFD_E2E_PROCESS_ROLE"] == "F1-cold"
        and Path("/results/armed").exists()
    ):
        source, layer = header[1:3].cpu().tolist()
        Path("/results/selected").write_text(
            json.dumps([source, layer, time.monotonic_ns()])
        )
        Event().wait(timeout=60)
        raise TimeoutError("P3 missed the F1 kill point")


def shutdown(stage):
    line = f"AFD_EXIT pid={os.getpid()} stage={stage} at={time.monotonic():.9f}"
    os.write(1, (line + "\n").encode())


def report(owner, epoch, rank, feature, detail=""):
    seen = vars(owner).setdefault("_a3_seen", set())
    if (epoch, feature) not in seen:
        seen.add((epoch, feature))
        line = f"AFD_PROOF epoch={epoch} rank={rank} feature={feature} {detail}"
        os.write(1, (line + "\n").encode())


def emit(connector, feature, detail=""):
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
        report(
            sentinel,
            sentinel._generation,
            sentinel.rank(),
            "async",
            f"batches={len(queue)} requests={len(requests)}",
        )
