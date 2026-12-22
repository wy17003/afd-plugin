# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Device-only AsyncPush subgraph probes launched by afd_tp_recovery_a3.py."""

from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import time
from dataclasses import asdict
from datetime import timedelta

import acl
import torch
import torch_npu
from afd_async_common import (
    ALIGNMENT,
    INT32_BYTES,
    MAX_AIV_COUNT,
    NativeHarness,
    window_requirements,
)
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
GUARDED_WARMUP_STEPS = 3  # Eager, F-only replay, then both sides replay.
NEW_INPUTS = (1, 0, 1, 0)
ACL_MEMCPY_DEVICE_TO_HOST = 2
HEADER_TIMEOUT = 10
DISPATCH_HEADER = struct.Struct("<5q")


def barrier(h: NativeHarness) -> None:
    h.dist.barrier(group=h.control_group)


def window_snapshot(h: NativeHarness) -> bytes:
    """Read only the local compact CAM layout, never peer or retired memory."""
    window = query_hccl_window(h.group_name, h.rank)
    layout = window_requirements(h.config)
    size = layout[
        "attention_min_bytes" if h.rank < h.config.attn_ranks else "moe_min_bytes"
    ]
    if not 0 < size <= window.size:
        raise RuntimeError("CAM layout exceeds local HCCL window")
    buf = ctypes.create_string_buffer(size)
    status = acl.rt.memcpy(
        ctypes.addressof(buf), size, window.address, size, ACL_MEMCPY_DEVICE_TO_HOST
    )
    if status:
        raise RuntimeError(f"CAM window snapshot failed: {status}")
    return buf.raw


class EmptyTransaction:
    """G4 selects an empty tail; production probes only observe raw DR outputs."""

    def __init__(self, h: NativeHarness, production: bool):
        self.production = production
        c = h.config
        if not production and c.experts_per_rank < 2:
            raise ValueError("G4 needs a nonterminal expert for the empty CS")
        # Zero counts suppress payload DMA. End expert 0 is *not* the last,
        # so CS also skips publishing a completion flag to the peer.
        header = [0, 0, LAYERS[0], 0, 0] + [0] * (c.tp_size * (1 + c.experts_per_rank))
        self.empty_info = torch.tensor(header, device=h.device, dtype=torch.int64)
        self.cancelled = torch.zeros(1, device=h.device, dtype=torch.int32)
        self.tails = torch.zeros_like(self.cancelled)
        self.invalid = torch.zeros_like(self.cancelled)

    def select(self, args, payload, scales, info, counts):
        # The DR output may still contain the previous valid request. Use one
        # device-side snapshot for all four selections, never a Python branch.
        stopped = args.view(torch.int32) != 0
        self.cancelled.add_(stopped.to(torch.int32))
        if self.production:
            self.info, self.counts = info, counts
            invalid = (
                (info != self.empty_info).any()
                | (counts != 0).any()
                | (payload != 0).any()
                | (scales != 1).any()
            )
            self.invalid.add_((stopped & invalid).to(torch.int32))
            return payload, scales, info, counts
        self.info = torch.where(stopped, self.empty_info, info)
        self.counts = torch.where(stopped, torch.zeros_like(counts), counts)
        return (
            torch.where(stopped, torch.zeros_like(payload), payload),
            torch.where(stopped, torch.ones_like(scales), scales),
            self.info,
            self.counts,
        )


def cancel_batch(
    h: NativeHarness, graph, outputs, trace, count: int, *, observe=None
) -> dict:
    """An idle peer can sample its live CAM window before releasing Cancel."""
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
    if observe is not None:
        observe()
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

    def __init__(self, h: NativeHarness, tp, trace, *, production: bool):
        self.production = production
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
        self.guard: EmptyTransaction | None = None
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
            model = SyntheticModel(
                h.device,
                per_channel=True,
                hidden=c.hidden_size,
                intermediate=c.hidden_size,
                experts=c.experts_per_rank,
            )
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

    def dispatch(self, name, args, layer):
        h, c = self.h, self.h.config
        return h.operations["dispatch_send"](
            self.x,
            self.ids,
            args,
            0,
            c.max_seq_len,
            c.lengths[h.rank],
            *self.common,
            layer,
            c.tp_size,
            c.dynamic_quant,
            name,
        )

    def forward(self, name, args, keep, *, layer=LAYERS[0], gathered=None):
        h = self.h
        c, ops = h.config, h.operations
        if self.attention:
            rows = c.lengths[h.rank]
            sent = self.dispatch(name, args, layer)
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
            h.dist.all_gather_into_tensor(
                self.gathered if gathered is None else gathered, out, group=self.tp
            )
            keep.extend((sent, out))
            return out
        result, info = self.compute(name, args, keep)
        keep.append(self.combine(result, args, info, name))
        if self.guard is not None:
            self.guard.tails.add_(1)
        return result

    def compute(self, name, args, keep):
        h = self.h
        c, ops = h.config, h.operations
        payload, scales, info, counts = ops["dispatch_recv"](
            h.anchor,
            args,
            0,
            c.max_seq_len,
            *self.common,
            c.tp_size,
            c.dynamic_quant,
            name,
            **({"empty_layer_id": LAYERS[0]} if self.production else {}),
        )
        keep.extend((payload, scales, info, counts))
        if self.guard is not None:
            payload, scales, info, counts = self.guard.select(
                args, payload, scales, info, counts
            )
            keep.extend((payload, scales, info, counts))
        result = self.executor(payload, scales, counts, info, retained_tensors=keep)
        return result, info

    def combine(self, result, args, info, name):
        h, c = self.h, self.h.config
        return h.operations["combine_send"](
            result,
            args,
            info,
            0,
            c.max_seq_len,
            *self.common,
            c.tp_size,
            name,
        )

    def run(self, step: int, replay: str, *, peer=None, expected=None, layer=LAYERS[0]):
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
            output = self.forward(name, args, keep, layer=layer)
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


def ffn_tail(tx: Transaction) -> dict:
    h, trace = tx.h, tx.trace
    refs = [tx.run(step, "eager") for step in (0, 1)]
    if not tx.attention:
        tx.guard = EmptyTransaction(h, tx.production)
    tx.run(0, "eager", expected=refs[0])
    calibration = window_snapshot(h) if tx.attention else b""
    barrier(h)
    tx.capture_pair(refs)
    before = window_snapshot(h) if tx.attention else b""
    if tx.attention:
        # CR clears the status words but keeps the CS payload. Prove that
        # each F shard changed its own rows for the second positive input.
        c = h.config
        offset = INT32_BYTES * MAX_AIV_COUNT * (c.moe_ranks + c.total_experts)
        stride = c.lengths[h.rank] * c.hidden_size * tx.x.element_size()
        if any(before[offset : offset + INT32_BYTES * c.moe_ranks]):
            raise AssertionError("stale CS status before cancellation")
        for shard in range(c.moe_ranks):
            start = offset + ALIGNMENT + shard * stride
            if calibration[start : start + stride] == before[start : start + stride]:
                raise AssertionError(f"CS window calibration failed for shard {shard}")
        trace("cs_window_calibrated", shards=c.moe_ranks)
    else:
        assert tx.guard is not None
        if tx.guard.cancelled.item() or tx.guard.tails.item() != GUARDED_WARMUP_STEPS:
            raise AssertionError("guarded eager and two live replays did not complete")
        tx.guard.tails.zero_()
    evidence = cancel_batch(
        h, None if tx.attention else tx.graph, (), trace, QUEUED_REPLAYS
    )
    if tx.attention:
        after = window_snapshot(h)
        evidence["observation"] = {
            "rank": h.rank,
            "bytes": len(before),
            "before": hashlib.sha256(before).hexdigest(),
            "after": hashlib.sha256(after).hexdigest(),
        }
        trace("cs_window_checked", observation=evidence["observation"])
        if before != after:
            raise AssertionError("idle A window changed during cancelled F replays")
    else:
        assert tx.guard is not None
        guard = tx.guard
        evidence.update(
            cancelled=guard.cancelled.item(),
            tails=guard.tails.item(),
            invalid=guard.invalid.item(),
            info=guard.info.cpu().tolist(),
            counts=guard.counts.cpu().tolist(),
        )
        trace("ffn_tail_checked", **evidence)
        if (
            evidence["cancelled"] != QUEUED_REPLAYS
            or evidence["tails"] != QUEUED_REPLAYS
            or evidence["invalid"]
            or evidence["info"] != guard.empty_info.cpu().tolist()
            or any(evidence["counts"])
        ):
            raise AssertionError("cancelled F replay did not finish empty")
    tx.reset()
    return evidence


def dispatch_headers(h: NativeHarness) -> list[tuple[int, ...]]:
    # DS SetFlags publishes a compact header per source TP rank, flag last.
    raw = window_snapshot(h)
    stride = (len(raw) - ALIGNMENT) // h.config.attn_ranks
    return [
        DISPATCH_HEADER.unpack_from(raw, rank * stride)
        for rank in range(h.config.attn_ranks)
    ]


def attention_layers(tx: Transaction) -> dict:
    h, trace = tx.h, tx.trace
    refs = [
        tx.run(step if tx.production else 0, "eager", layer=layer)
        for step, layer in enumerate(LAYERS)
    ]
    outputs: list[torch.Tensor] = []
    keep: list[torch.Tensor] = []
    if tx.attention:
        if torch.equal(*refs):
            raise AssertionError("layer references must differ")
        gathers = [torch.empty_like(tx.gathered) for _ in LAYERS]
        # Distinct scales expose a payload-only late DS even if the final
        # publication is suppressed. Keep the historical G5 inputs unchanged.
        inputs = [tx.x] * len(LAYERS)
        if tx.production:
            inputs[0] = torch.full_like(tx.x, 1 + h.rank)
        word = h.comm_args.view(torch.int32)
        samples = [torch.full_like(word, -1) for _ in LAYERS]
        tx.pool = torch.npu.graph_pool_handle()
        tx.graph = torch.npu.NPUGraph()
        with torch.npu.graph(tx.graph, pool=tx.pool, stream=torch.npu.current_stream()):
            for layer, gathered, sample, x in zip(
                LAYERS, gathers, samples, inputs, strict=True
            ):
                tx.x = x
                sample.copy_(word)
                out = tx.forward(
                    h.group_name,
                    h.comm_args,
                    tx.retained,
                    layer=layer,
                    gathered=gathered,
                )
                outputs.extend((out, gathered))
    barrier(h)
    # One graph launch, two real F replies. No host fence between layers.
    if tx.attention:
        assert tx.graph is not None
        tx.graph.replay()
    else:
        for _ in LAYERS:
            tx.forward(h.group_name, h.comm_args, keep)
    torch.npu.synchronize()
    barrier(h)
    if tx.attention:
        if any(sample.item() != 0 for sample in samples):
            raise AssertionError("live graph did not observe clear cancel words")
        for sample in samples:
            sample.fill_(-1)
        for out, gathered, ref in zip(outputs[::2], outputs[1::2], refs, strict=True):
            torch.testing.assert_close(gathered.cpu(), ref, rtol=0, atol=0)
            torch.testing.assert_close(
                out.cpu(), ref.chunk(h.config.tp_size)[h.rank], rtol=0, atol=0
            )
    elif any(any(header) for header in dispatch_headers(h)):
        raise AssertionError("F slots were not cleared by the matched control")
    trace("layers_checked", layers=LAYERS)
    observation: dict = {"rank": h.rank}

    before = b""

    def first_dispatch():
        nonlocal before
        # F is idle. Require both A sources to have published the first DS
        # before any rank issues Cancel. No DR consumes either slot.
        deadline = time.monotonic() + HEADER_TIMEOUT
        while True:
            headers = dispatch_headers(h)
            if all(header[0] for header in headers):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"first DS not observed: {headers}")
        for rank, header in enumerate(headers):
            rows = h.config.lengths[rank]
            if header != (
                rows + 1,
                rank,
                LAYERS[0],
                rows * (h.rank - h.config.attn_ranks),
                0,
            ):
                raise AssertionError(f"unexpected first dispatch: {headers}")
        before = window_snapshot(h)
        observation["before"] = headers
        trace("first_dispatch", headers=headers)

    evidence = cancel_batch(
        h, tx.graph, outputs, trace, 1, observe=None if tx.attention else first_dispatch
    )
    if tx.attention:
        evidence["cancel_before_ds"] = [sample.item() for sample in samples]
        trace("cancel_samples", samples=evidence["cancel_before_ds"])
        if evidence["cancel_before_ds"] != [0, 1]:
            raise AssertionError("Cancel did not land between the two dispatches")
    else:
        after = dispatch_headers(h)
        observation["after"] = after
        trace("last_dispatch", headers=after)
        if tx.production:
            if after != observation["before"] or before != window_snapshot(h):
                raise AssertionError("post-cancel DS changed the old F window")
        else:
            for first, last in zip(observation["before"], after, strict=True):
                if last != (*first[:2], LAYERS[-1], *first[3:]):
                    raise AssertionError(
                        f"later DS not observed in old window: {after}"
                    )
        observation["post_cancel_dispatch"] = not tx.production
        evidence["observation"] = observation
    barrier(h)
    if tx.graph is not None:
        tx.graph.reset()
    barrier(h)
    return evidence


def combine_boundary(tx: Transaction, case: str, *, trial: int = 1) -> dict:
    """Separate an already successful DR from the CS admission decision."""
    h, c = tx.h, tx.h.config
    tx.run(1, "eager")
    reference = window_snapshot(h) if tx.attention else b""
    barrier(h)
    tx.run(0, "eager")
    keep = []
    empty = case == "push-empty-cs"
    race = case == "push-send-race"
    if tx.attention:
        tx.x.fill_(1 + h.rank + c.tp_size)
        keep.append(tx.dispatch(h.group_name, h.comm_args, LAYERS[0]))
    else:
        result, info = tx.compute(h.group_name, h.comm_args, keep)
        if info[:5].cpu().tolist() != [
            sum(c.lengths),
            0,
            LAYERS[0],
            0,
            c.experts_per_rank - 1,
        ]:
            raise AssertionError("expected one complete, non-empty DR before CS")
        if empty:
            info.zero_()
            info[2], info[4] = LAYERS[0], c.experts_per_rank - 1
        graph = torch.npu.NPUGraph()
        marker = torch.npu.Event()
        if race:
            # Allocate the event before measuring the short CS -> Cancel gap.
            marker.record()
            marker.synchronize()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            keep.append(tx.combine(result, h.comm_args, info, h.group_name))
    torch.npu.synchronize()
    barrier(h)
    offset = INT32_BYTES * MAX_AIV_COUNT * (c.moe_ranks + c.total_experts)
    flags = struct.Struct(f"<{c.moe_ranks}I")
    evidence: dict = {"round": trial} if race else {}
    if tx.attention:
        before = window_snapshot(h)
        if any(flags.unpack_from(before, offset)):
            raise AssertionError("stale CS flags before replay")
        stride = c.lengths[h.rank] * c.hidden_size * tx.x.element_size()
        payloads = [
            slice(start, start + stride)
            for start in (offset + ALIGNMENT + i * stride for i in range(c.moe_ranks))
        ]
        if any(before[part] == reference[part] for part in payloads):
            raise AssertionError("CS calibration did not distinguish every shard")
    barrier(h)
    if not tx.attention:
        if not empty:
            h.session.stop_submitting()
        if race:
            graph.replay()
            marker.record()
            pending = not marker.query()
        if not empty:
            h.session.issue_cancel_copy().synchronize()
        if race:
            evidence["hit"] = pending
            evidence["pending_after_cancel_copy"] = not marker.query()
        if not race:
            graph.replay()
            marker.record()
        torch.npu.synchronize()
        if not marker.query():
            raise AssertionError("CS replay did not drain")
    barrier(h)
    if tx.attention:
        after = window_snapshot(h)
        ready = flags.unpack_from(after, offset)
        evidence["ready"] = ready
        if empty:
            expected = bytearray(before)
            flags.pack_into(expected, offset, *([1] * c.moe_ranks))
            if after != expected:
                raise AssertionError("live empty CS must publish only ready flags")
        elif race:
            for shard, flag in enumerate(ready):
                if flag not in (0, 1 + c.lengths[h.rank] * shard):
                    raise AssertionError("invalid racing CS publication")
                part = payloads[shard]
                if flag and after[part] != reference[part]:
                    raise AssertionError("CS published an incomplete payload")
        elif before != after:
            raise AssertionError("cancelled CS changed the A window")
    barrier(h)
    if race:
        if not tx.attention:
            # Distinct data makes a second post-cancel payload write visible.
            result.fill_(-7)
            graph.replay()
            torch.npu.synchronize()
        barrier(h)
        if tx.attention and after != window_snapshot(h):
            raise AssertionError("A window changed after CS drain")
    barrier(h)
    if not tx.attention:
        graph.reset()
    tx.trace("combine_boundary", case=case, **evidence)
    return evidence


def send_race(tx: Transaction, rounds: int) -> dict:
    """Keep old windows pinned: a racing CS may leave unread ready flags."""
    h = tx.h
    samples = []
    retired = []
    for trial in range(1, rounds + 1):
        if trial > 1:
            # The previous replay was fenced and reset on both F workers.
            barrier(h)
            retired.append((h.payload_group, h.session))
            switch_cam(h, tx.trace)
        samples.append(combine_boundary(tx, "push-send-race", trial=trial))
    barrier(h)
    for group, session in retired:
        h.dist.destroy_process_group(group)
        session.release()
    barrier(h)
    return {
        "samples": samples,
        "hit": not tx.attention and any(sample["hit"] for sample in samples),
    }


def probe(h: NativeHarness, group, case: str, trace, *, race_rounds: int) -> dict:
    evidence = {"rank": h.rank, "pid": os.getpid(), "aborted": [], "hit": True}
    barrier(h)
    if case == "graph-drain":
        evidence.update(drain(h, group, trace))
        return evidence

    production = case.startswith("push-")
    if production:
        from afd_plugin.compat.npu.ops import ensure_push_graph_recovery_available

        ensure_push_graph_recovery_available()
    tx = Transaction(h, group, trace, production=production)
    weights = tx.weight_addresses()
    if case in ("graph-ffn-tail", "push-ffn-tail", "push-single-expert"):
        evidence.update(ffn_tail(tx))
    elif case.endswith("attn-layers"):
        evidence.update(attention_layers(tx))
    elif case == "push-send-race":
        evidence.update(send_race(tx, race_rounds))
    elif production:
        evidence.update(combine_boundary(tx, case))
    else:
        replace_cam(tx, case, evidence)
    if weights != tx.weight_addresses():
        raise AssertionError("FFN weight storage changed")
    evidence["weight_addresses"] = {"before": weights, "after": tx.weight_addresses()}
    return evidence


def replace_cam(tx: Transaction, case: str, evidence: dict) -> None:
    h, trace = tx.h, tx.trace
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
