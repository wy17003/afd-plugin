# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Device-only AsyncPush subgraph probes launched by afd_tp_recovery_a3.py."""

from __future__ import annotations

import os
from dataclasses import asdict
from datetime import timedelta

import torch
import torch_npu
from afd_async_common import NativeHarness
from async_cam_runtime import LAYERS, SyntheticModel

from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered import (
    AsyncCAMLayeredExecutor,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_session import PushCAMSession
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_window import (
    ensure_independent_windows,
    query_hccl_window,
)

QUEUED_REPLAYS = 3
NEW_INPUTS = (1, 0, 1, 0)


def barrier(h: NativeHarness) -> None:
    h.dist.barrier(group=h.control_group)


def cancel_batch(h: NativeHarness, graph, outputs, trace, count: int) -> dict:
    """Only the A ranks replay in the recapture case; F withholds its reply."""
    markers = []
    snapshots = []
    ready = torch.npu.Event()
    if graph is not None:
        snapshots = [[torch.empty_like(t) for t in outputs] for _ in range(count)]
        markers = [torch.npu.Event() for _ in range(count)]
    ready.record()
    torch.npu.synchronize()
    barrier(h)
    trace("queue_begin", count=len(markers))
    for marker, buffers in zip(markers, snapshots, strict=True):
        for tensor in outputs:
            tensor.fill_(1)
        graph.replay()
        for dst, src in zip(buffers, outputs, strict=True):
            dst.copy_(src)
        marker.record()
    barrier(h)
    if not ready.query():
        raise RuntimeError("pre-replay event did not complete")
    pending = [not marker.query() for marker in markers]
    trace("before_cancel", ready=True, pending=pending)
    # No rank may send Cancel before every participant has sampled its events.
    barrier(h)
    h.session.stop_submitting()
    cancel = h.session.issue_cancel_copy()
    trace("cancel_issued")
    torch.npu.synchronize()
    if not cancel.query() or not all(marker.query() for marker in markers):
        raise RuntimeError("cancel or old graph still pending after device fence")
    for buffers in snapshots:
        if any(torch.count_nonzero(t).item() for t in buffers):
            raise AssertionError("cancelled CR or TP AllGather returned nonzero data")
    barrier(h)
    trace("drained", completed=len(markers))
    return {"pending": pending, "completed": len(markers), "hit": all(pending)}


def drain(h: NativeHarness, tp, trace) -> dict:
    name, args = h._last_receive
    attention = h.rank < h.config.attn_ranks
    if name != ("combine_recv" if attention else "dispatch_recv"):
        raise RuntimeError(f"unexpected baseline receive: {name}")
    counter = torch.zeros(1, device=h.device, dtype=torch.int32)
    if attention:
        gathered = torch.empty(
            (sum(h.config.lengths), h.config.hidden_size),
            device=h.device,
            dtype=h.dtype,
        )
        local = torch.full_like(gathered[: h.config.lengths[h.rank]], h.rank + 1)
        h.dist.all_gather_into_tensor(gathered, local, group=tp)
        for rank, rows in enumerate(gathered.cpu().chunk(h.config.tp_size)):
            if not (rows == rank + 1).all().item():
                raise AssertionError("incorrect BF16 gather warmup")
    graph = torch.npu.NPUGraph()
    pool = torch.npu.graph_pool_handle()
    trace("capture_receive", op=name)
    with torch.npu.graph(graph, pool=pool, stream=torch.npu.current_stream()):
        received = h.operations[name](*args)
        if attention:
            h.dist.all_gather_into_tensor(gathered, received, group=tp)
        # A cancelled DR does not define valid offsets for GMM or Combine Send.
        counter.add_(1)
    outputs = (received, gathered) if attention else ()
    result = cancel_batch(h, graph, outputs, trace, QUEUED_REPLAYS)
    result.update(receive=name, replay_count=counter.item())
    if result["replay_count"] != QUEUED_REPLAYS:
        raise AssertionError("not all graph tails executed")
    barrier(h)
    graph.reset()
    return result


def switch_cam(h: NativeHarness, trace) -> dict:
    """Install a fresh payload group while the caller pins the old one."""
    old = query_hccl_window(h.group_name, h.rank)
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_buffer_size": h.config.window_mb}
    group = h.dist.new_group(
        ranks=list(range(h.config.world_size)),
        backend="hccl",
        pg_options=options,
        timeout=timedelta(seconds=h.config.timeout_seconds),
    )
    name = group._get_backend(h.device).get_hccl_comm_name(h.rank, init_comm=True)
    new = query_hccl_window(name, h.rank)
    ensure_independent_windows(old, new)
    session = PushCAMSession(h.dtype, recovery=True)
    session.initialize(str(h.device), name)
    assert session.comm_args is not None
    if name == h.group_name or session.comm_args.data_ptr() == h.comm_args.data_ptr():
        raise AssertionError("CAM group or cancel word was reused")
    evidence = {
        "old": [h.group_name, asdict(old), h.comm_args.data_ptr()],
        "new": [name, asdict(new), session.comm_args.data_ptr()],
    }
    h.payload_group, h.group_name = group, name
    h.session, h.comm_args = session, session.comm_args
    barrier(h)
    trace("cam_switched", **evidence)
    return evidence


class Transaction:
    """One A TP2 request, one full DR → Layered GMM → CS per F shard."""

    def __init__(self, h: NativeHarness, tp, trace):
        self.h, self.tp, self.trace = h, tp, trace
        c = h.config
        self.attention = h.rank < c.attn_ranks
        self.common = (
            c.hidden_size,
            c.top_k,
            c.moe_ranks,
            c.attn_ranks,
            c.experts_per_rank,
            h.rank,
            c.world_size,
        )
        self.graph: torch.npu.NPUGraph | None = None
        self.retained: list[torch.Tensor] = []
        if self.attention:
            rows = c.lengths[h.rank]
            self.x = torch.empty((rows, c.hidden_size), device=h.device, dtype=h.dtype)
            # Exactly one assignment per token per F, so a single DR suffices.
            self.ids = torch.tensor(
                [[0, c.experts_per_rank]] * rows, dtype=torch.int32, device=h.device
            )
            self.weights = torch.full(
                self.ids.shape, 0.5, device=h.device, dtype=torch.float32
            )
            self.gathered = torch.empty(
                (sum(c.lengths), c.hidden_size), device=h.device, dtype=h.dtype
            )
        else:
            model = SyntheticModel(h.device, per_channel=True)
            layers, _ = model.get_quantized_expert_weights()
            self.executor = AsyncCAMLayeredExecutor(layers)

    def weight_addresses(self) -> list[int]:
        if self.attention:
            return []
        f = self.executor
        return [
            t.data_ptr()
            for table in (f.w13, f.w2, f.w13_scale, f.w2_scale, f.w13_bias, f.w2_bias)
            for t in table
        ]

    def forward(self, name, args, keep):
        h = self.h
        c, ops = h.config, h.operations
        if self.attention:
            rows = c.lengths[h.rank]
            sent = ops["dispatch_send"](
                self.x,
                self.ids,
                args,
                0,
                c.max_seq_len,
                rows,
                *self.common,
                LAYERS[0],
                c.tp_size,
                c.dynamic_quant,
                name,
            )
            out = ops["combine_recv"](
                h.anchor,
                self.ids,
                self.weights,
                args,
                0,
                rows,
                *self.common,
                name,
            )
            h.dist.all_gather_into_tensor(self.gathered, out, group=self.tp)
            keep.extend((sent, out))
            return out
        payload, scales, info, counts = ops["dispatch_recv"](
            h.anchor,
            args,
            0,
            c.max_seq_len,
            *self.common,
            c.tp_size,
            c.dynamic_quant,
            name,
        )
        keep.extend((payload, scales, info, counts))
        result = self.executor(payload, scales, counts, info, retained_tensors=keep)
        keep.append(
            ops["combine_send"](
                result,
                args,
                info,
                0,
                c.max_seq_len,
                *self.common,
                c.tp_size,
                name,
            )
        )
        return result

    def run(self, step: int, replay: str, *, peer=None, expected=None):
        h = self.h
        use_graph = replay == "both" or replay == ("A" if self.attention else "F")
        self.trace("transaction", step=step, replay=replay, old_peer=peer is not None)
        if self.attention:
            self.x.fill_(1 + h.rank + step * h.config.tp_size)
            self.gathered.zero_()
        keep: list[torch.Tensor] = []
        if use_graph:
            if self.graph is None:
                raise RuntimeError("replay requires a captured graph")
            if self.attention:
                self.output.zero_()
            self.graph.replay()
            output = self.output
        else:
            name, args = peer if peer is not None else (h.group_name, h.comm_args)
            output = self.forward(name, args, keep)
        torch.npu.synchronize()
        barrier(h)
        if self.attention:
            actual = self.gathered.cpu()
            if not torch.isfinite(actual).all() or not actual.count_nonzero():
                raise AssertionError("invalid transaction output")
            chunks = actual.chunk(h.config.tp_size)
            torch.testing.assert_close(chunks[h.rank], output.cpu(), rtol=0, atol=0)
            if torch.equal(*chunks):
                raise AssertionError("indistinguishable A rank outputs")
            if expected is not None:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.trace(
                "checked_output", step=step, values=[float(x[0, 0]) for x in chunks]
            )
            return actual

    def capture_pair(self, references):
        h = self.h
        if self.graph is not None:
            raise RuntimeError("old graph still live")
        # F captures first, then serves a real A eager request before A captures.
        for role in ("F", "A"):
            if self.attention == (role == "A"):
                self.trace("capture_begin", role=role, cam=h.group_name)
                self.pool = torch.npu.graph_pool_handle()
                self.graph = torch.npu.NPUGraph()
                with torch.npu.graph(
                    self.graph, pool=self.pool, stream=torch.npu.current_stream()
                ):
                    self.output = self.forward(h.group_name, h.comm_args, self.retained)
                self.trace("capture_end", role=role, cam=h.group_name)
            barrier(h)
            if role == "F":
                self.run(0, "F", expected=references[0])
        self.run(1, "both", expected=references[1])

    def reset(self):
        if self.graph is None:
            raise RuntimeError("no captured graph to reset")
        torch.npu.synchronize()
        barrier(self.h)
        self.graph.reset()
        self.graph = None
        self.retained.clear()
        del self.pool, self.output
        barrier(self.h)
        self.trace("graph_reset")


def probe(h: NativeHarness, group, case: str, trace) -> dict:
    evidence = {"rank": h.rank, "pid": os.getpid(), "aborted": [], "hit": True}
    barrier(h)
    if case == "graph-drain":
        evidence.update(drain(h, group, trace))
        return evidence

    tx = Transaction(h, group, trace)
    weights = tx.weight_addresses()
    refs = [tx.run(step, "eager") for step in (0, 1)]
    if tx.attention and torch.equal(*refs):
        raise AssertionError("indistinguishable eager references")
    tx.capture_pair(refs)
    old_group, old_session = h.payload_group, h.session
    old_peer = (h.group_name, h.comm_args)
    if case == "graph-binding":
        evidence["cam"] = switch_cam(h, trace)
        tx.run(0, "eager", expected=refs[0])
        # Replaying both old graphs together would not distinguish the windows.
        # Anchor the opposite peer explicitly in the still-live old window.
        tx.run(1, "A", peer=old_peer, expected=refs[1])
        tx.run(0, "F", peer=old_peer, expected=refs[0])
        evidence["binding"] = "old"
        tx.reset()
    elif case == "graph-recapture":
        # Do not run a cancelled DR into the unguarded Layered GMM/CS tail.
        outputs = (tx.output, tx.gathered) if tx.attention else ()
        evidence.update(
            cancel_batch(h, tx.graph if tx.attention else None, outputs, trace, 1)
        )
        tx.reset()
        evidence["cam"] = switch_cam(h, trace)
    else:
        raise ValueError(case)
    barrier(h)
    h.dist.destroy_process_group(old_group)
    old_session.release()
    barrier(h)
    trace("old_group_retired")
    tx.run(0, "eager", expected=refs[0])
    if case == "graph-recapture":
        tx.capture_pair(refs)
        for step in NEW_INPUTS:
            tx.run(step, "both", expected=refs[step])
        tx.reset()
        evidence["new_inputs"] = NEW_INPUTS
    if weights != tx.weight_addresses():
        raise AssertionError("FFN weight storage changed")
    evidence["weight_addresses"] = {"before": weights, "after": tx.weight_addresses()}
    return evidence
