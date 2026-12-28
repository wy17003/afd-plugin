# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Device work for the isolated Async CAM probes."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

from afd_plugin.compat.npu.ops import ensure_afd_async_ops_available
from afd_plugin.config import parse_afd_config
from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata
from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered import (
    AsyncCAMLayeredExecutor,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_mega import (
    AsyncCAMMegaExecutor,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_session import (
    PULL_CANCELLED,
    PULL_FAILURE_INDEX,
    PULL_INBOX_STRIDE_INDEX,
    PULL_STOP_INDEX,
    PUSH_CANCEL_FP16_ELEMENTS,
    CAMReceiverStoppedError,
    PullCAMSession,
    PushCAMSession,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    AsyncCAMGraphStartup,
    FFNGraphPlan,
    remaining_seconds,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_window import (
    ensure_independent_windows,
    query_hccl_window,
)
from afd_plugin.model_executor.ffn.npu.expert_weights import expert_weight_signature
from afd_plugin.v1.worker.npu.recovery_streams import ensure_host_queue_drained
from afd_plugin.validation import cam_receive_capacity
from tests.npu.async_cam_runtime import EXPERTS, HIDDEN, LAYERS, SyntheticModel

ATTENTION = 2
WORLD = 4
TOKENS = 7
TOP_K = 2
MAX_TOKENS = 16
DEVICE = "npu:0"
INJECTED = "P1 injected F1 candidate plan failure"
# One automatic startup transfer and one reference per layer from each A.
PRIMED = ATTENTION * (1 + len(LAYERS))
# Cam::Pull::State word offsets in afd_pull_layout.h.
PULL_EPOCH = 0
PULL_ACTIVE_SEQUENCE = 40
PULL_COMPLETED = 96
PULL_LAST_SEQUENCE = 112
PULL_WORDS_PER_LINE = 8
PULL_SWITCH_CASES = ("p7-pull-", "p8-pull-", "p10-")
TP2_REFERENCE = "p10-reference"
# 2d175f60 p7-pull-switch: SHA-256 of the two raw BF16 storages per A,
# ordered exactly as reference-{rank}.pt (both F, then empty F1).
P7_DIGESTS = (
    (
        "faddb28b4393dbba9a80ef62476fee3c2ea79ef68a21e81f54fb2b97e442c2f6",
        "230d68577bbc4c759c12f3068a83bf116a001bdd890298d81e9ca4ab0986303c",
    ),
    (
        "828f37c576724975919a1303d737527ebc166095af80ed5b326e9f74d37e8011",
        "ded772f3ba27e4cf71ff717a7491524d357a7a26c33c182ef070979de4192cb5",
    ),
)
TARGET_PORT = int(os.environ["AFD_E2E_AFD_PORT"]) + 1
COMM_SAMPLE_S = 0.1  # Sample inside the ~240 ms interval seen in debug1.


class SwitchConnector(CAMAsyncAFDConnector):
    """Observe the production call without intercepting operator submissions."""

    data_stream: torch.npu.Stream | None = None
    timing: dict[str, int | bool] | None = None

    def _comm_name(self, group):
        timing = self.timing
        if timing is None:
            return super()._comm_name(group)
        timer = None
        if self.data_stream is not None and self.world_rank < ATTENTION:
            marker = torch.npu.Event()
            marker.record(self.data_stream)

            def sample():
                timing["host_sample"] = time.monotonic_ns()
                torch.npu.set_device(DEVICE)
                timing["data_event_complete"] = marker.query()
                timing["query_done"] = time.monotonic_ns()

            timer = threading.Timer(COMM_SAMPLE_S, sample)
            timer.start()
        timing["pg"] = time.monotonic_ns()
        try:
            return super()._comm_name(group)
        finally:
            timing["comm"] = time.monotonic_ns()
            if timer is not None:
                timer.cancel()
                timer.join()
            print("communicator", timing, flush=True)


def connector_for(
    rank: int, case: str, replacement: str | None
) -> CAMAsyncAFDConnector:
    tp = 2 if case.startswith("p10-") else 1
    attention = rank < ATTENTION * tp
    offset = rank if attention else rank - ATTENTION * tp
    local_tp = tp if attention else 1
    config = SimpleNamespace(
        additional_config={
            "afd": {
                "connector": "CAMAsyncAFDConnector",
                "role": "attention" if attention else "ffn",
                "async_dp": True,
                "compute_gate_on_attention": True,
                "num_attention_ranks": ATTENTION * tp,
                "num_ffn_ranks": WORLD - ATTENTION,
                "dp_rank_offset" if attention else "ep_rank_offset": offset // local_tp,
                "host": os.environ["HCCL_IF_IP"],
                "port": TARGET_PORT
                if replacement
                else int(os.environ["AFD_E2E_AFD_PORT"]),
                "change_id": replacement,
                "connector_extra_config": {
                    "dynamicQuant": 1,
                    "ffn_mega_moe": case.startswith(("p6-pull-", *PULL_SWITCH_CASES)),
                    "attn_ranks_per_dp": tp,
                    "hccl_buffer_size": int(os.environ["HCCL_BUFFSIZE"]),
                },
            }
        },
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enforce_eager=True,
            hf_text_config=SimpleNamespace(model_type="deepseek_v4"),
            hf_config=SimpleNamespace(
                hidden_size=HIDDEN,
                num_experts_per_tok=TOP_K,
                n_routed_experts=EXPERTS * (WORLD - ATTENTION),
            ),
        ),
        parallel_config=SimpleNamespace(
            distributed_executor_backend="mp" if local_tp > 1 else "uni",
            nnodes_within_dp=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
            enable_dbo=False,
            use_ubatching=False,
            use_sequence_parallel_moe=False,
            tensor_parallel_size=local_tp,
            data_parallel_size=1,
            data_parallel_size_local=1,
            _api_process_count=1,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=MAX_TOKENS, async_scheduling=False
        ),
        speculative_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        lora_config=None,
        kv_transfer_config=None,
    )
    factory = (
        SwitchConnector
        if case.startswith(("p2-", *PULL_SWITCH_CASES))
        else CAMAsyncAFDConnector
    )
    return factory(rank, 0, config, parse_afd_config(config), offset)


def memory() -> dict:
    free, total = torch.npu.mem_get_info()
    return dict(
        free=free,
        total=total,
        allocated=torch.npu.memory_allocated(),
        reserved=torch.npu.memory_reserved(),
        peak=torch.npu.max_memory_allocated(),
    )


class Candidate(AsyncCAMGraphStartup):
    """Only measure construction. Never vote to retire or replace the active group."""

    def initialize(self, store, transport_signature):
        self.connected_ns = time.monotonic_ns()
        print("store", self.connected_ns, flush=True)
        super().initialize(store, transport_signature + ":p1-construction-only")
        self.negotiated_ns = time.monotonic_ns()
        print("plan", self.negotiated_ns, flush=True)

    def confirm_retirement(self, previous_epoch, deadline):
        # The production Store callback requires a drained old group. P1 has
        # no retirement phase: never publish a false quiescent acknowledgement.
        remaining_seconds(deadline)

    def phase(self, stage, deadline=None):
        if stage == "pull-initialized":
            self.initialized_ns = time.monotonic_ns()
            print("pull_local_ready", self.initialized_ns, flush=True)
        super().phase(stage, deadline)


class Probe:
    def __init__(
        self,
        rank: int,
        case: str,
        path: Path,
        replacement: str | None,
        turns: Connection | None,
    ):
        self.rank, self.case, self.path = rank, case, path
        self.turns = turns
        self.gate = threading.Event()
        self.stop = threading.Event()
        self.pending = threading.Event()
        self.held = threading.Event()
        self.victim_selected = threading.Event()
        self.traffic: list[int] = []
        self.old_count = 0
        self.warmups = PRIMED
        self.candidate: (
            tuple[
                dist.ProcessGroup,
                PushCAMSession | PullCAMSession,
                Candidate,
                torch.npu.Stream,
            ]
            | None
        ) = None
        self.work = 0
        self.idle_returns = 0
        self.stream = None
        self.thread: threading.Thread | None = None
        torch.npu.set_device(DEVICE)
        torch.npu.config.allow_internal_format = True
        if (
            get_ascend_device_type() != AscendDeviceType.A3
            or torch.npu.device_count() != 1
        ):
            raise RuntimeError("Expected one isolated A3 DIE per process")
        ensure_host_queue_drained()
        ensure_afd_async_ops_available()
        # No shared native rendezvous, launcher or watchdog can kill survivors.
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        self.cam = cam = connector_for(rank, case, replacement)
        self.ffn = rank >= cam.attn_size
        self.session = cam.ffn_session()
        self.pull = case.startswith(("p6-pull-", *PULL_SWITCH_CASES))
        expected = PullCAMSession if self.pull else PushCAMSession
        if not isinstance(self.session, expected) or self.session.recovery != (
            case != TP2_REFERENCE
        ):
            raise RuntimeError("Unexpected CAM transport or recovery mode")
        if self.ffn:
            layers = SyntheticModel(DEVICE, True, weight_seed=rank).layers
            signature = expert_weight_signature(layers, cam_receive_capacity())
            if self.pull:
                self.mega = AsyncCAMMegaExecutor(
                    layers,
                    topology=cam.topology,
                    max_num_batched_tokens=MAX_TOKENS,
                    topk=TOP_K,
                    tp_size=cam.tp_size,
                    capacity=cam_receive_capacity(),
                )
                signature = "native_mc2:" + signature
            else:
                self.executor = AsyncCAMLayeredExecutor(layers)
            cam.graph_startup.plan = FFNGraphPlan(
                signature=signature,
                layer_ids=LAYERS,
                quantization=self.mega.quantization
                if self.pull
                else self.executor.quantization,
            )
        if not replacement:
            cam.init_afd_connector()
            if case.startswith(PULL_SWITCH_CASES):
                self.check_inbox()
        self.epoch = cam.graph_startup.session_epoch
        self.old = None if replacement else query_hccl_window(cam.group_name, rank)
        if case.endswith("-h2d"):
            # Keep the pinned source alive across the asynchronous copy.
            self.host_zero = torch.zeros(
                1, dtype=torch.int32, device="cpu", pin_memory=True
            )
            if not self.host_zero.is_pinned():
                raise RuntimeError("H2D zero source is not pinned")
        if self.ffn:
            if not replacement:
                self.start_receiver()
        else:
            self.inputs = []
            for layer in LAYERS:
                hidden = torch.arange(TOKENS * HIDDEN).reshape(TOKENS, HIDDEN)
                hidden = torch.sin(hidden.float() * (rank + 1) + layer).to(
                    DEVICE, torch.bfloat16
                )
                # Dense stripes on the first layer, F1 empty on the second.
                modulus = EXPERTS * (WORLD - ATTENTION) if layer == LAYERS[0] else TOP_K
                ids = torch.arange(TOKENS * TOP_K).reshape(TOKENS, TOP_K) % modulus
                weights = torch.full((TOKENS, TOP_K), 1 / TOP_K, device=DEVICE)
                self.inputs.append((hidden, ids.to(DEVICE, torch.int32), weights))
            if replacement:
                self.references = torch.load(
                    path / f"reference-{rank}.pt", weights_only=True
                )

    def check_inbox(self):
        state = self.session.comm_args.view(torch.int64)
        stride = int(state[PULL_INBOX_STRIDE_INDEX].item())
        if self.case == TP2_REFERENCE:
            if stride != 0:
                raise RuntimeError("Reference must use the original Attention window")
            print("legacy TP2 window", flush=True)
            return
        if stride <= 0 or stride != self.session.inbox_stride:
            raise RuntimeError("Missing FFN-local publication slots")
        print("inbox_stride", stride, flush=True)

    def start_receiver(self):
        self.retiring = False
        if self.pull:
            self.mega.bind_communication(self.cam.comm_args, self.cam.group_name)
        self.thread = threading.Thread(
            target=self.serve_pull if self.pull else self.serve, daemon=True
        )
        self.thread.start()

    @torch.inference_mode()
    def serve_pull(self):
        torch.npu.set_device(DEVICE)
        self.stream = torch.npu.current_stream().npu_stream
        session = self.session
        assert isinstance(session, PullCAMSession)
        session.before_first_step()
        completed = session.comm_args.view(torch.int64)[PULL_COMPLETED]

        def receive():
            self.mega()
            torch.npu.synchronize()
            session.after_step()
            self.work = int(completed.item())

        while not self.stop.is_set():
            previous = self.work
            receive()
            if previous == self.work == PRIMED and not session.pull_has_active_source():
                self.idle_returns += 1
                self.pending.set()
                if (
                    self.case in ("p8-pull-published", "p10-published")
                    and not self.gate.is_set()
                ):
                    self.held.set()
                    self.gate.wait()
                    receive()
                    state = session.comm_args.view(torch.int64)
                    last = PULL_LAST_SEQUENCE + PULL_WORDS_PER_LINE
                    self.orphan_sequence = int(state[last].item())
                    if (
                        self.orphan_sequence != PRIMED // ATTENTION + 1
                        or self.work != PRIMED + 1
                        or session.pull_has_active_source()
                    ):
                        raise RuntimeError("A1 publication did not finish after exit")
                    self.victim_selected.set()
        # The supervisor has joined both Attention senders. Finish an active
        # source on its original executor before the quiet/stopped handshake.
        if not self.retiring:
            session.drain(receive)

    @torch.inference_mode()
    def serve(self):
        torch.npu.set_device(DEVICE)
        self.stream = torch.npu.current_stream().npu_stream
        try:
            while True:
                if self.work == PRIMED and self.case == "p0-published":
                    self.held.set()
                    self.gate.wait()
                # Insert a real stream marker directly after DR, before the
                # normal eager receive fence. No second receive is submitted.
                if self.work == PRIMED:
                    torch.npu.current_stream().synchronize()
                payload = self.cam.recv_attn_output(capturing=True)
                if self.work == PRIMED:
                    self.marker = torch.npu.Event()
                    self.marker.record()
                    self.pending.set()
                self.session.check_receiver()
                state = payload.context.states
                header = state.token_nums_rankid_layeridx
                output = self.executor(
                    payload.hidden_states,
                    state.dynamic_scales,
                    state.group_list,
                    header,
                )
                if self.work == PRIMED and self.case in (
                    "p0-published",
                    "p0-before-cs",
                ):
                    torch.npu.current_stream().synchronize()
                    source = header[1:3].cpu().tolist()
                    print("pre_cs", time.monotonic_ns(), source, flush=True)
                    if source != [1, LAYERS[0]]:
                        raise RuntimeError("Wrong victim transaction before CS")
                    self.victim_selected.set()
                    if self.case == "p0-before-cs":
                        self.held.set()
                        self.gate.wait()
                self.cam.send_ffn_output(output, payload.context)
                self.work += 1
                if self.work % len(LAYERS) == 0:
                    torch.npu.synchronize()
        except CAMReceiverStoppedError as exc:
            if not self.stop.is_set() or exc.session is not self.session:
                raise

    def exchange(self, slot: int, *, publish_only: bool = False):
        hidden, ids, weights = self.inputs[slot]
        context = AFDTransferContext(AFDTransferMetadata(LAYERS[slot], 0, [TOKENS]))
        self.cam.send_attn_output(hidden, context, topk_ids=ids, topk_weights=weights)
        if publish_only:
            torch.npu.current_stream().synchronize()
            return None
        return self.cam.recv_ffn_output(hidden, context=context).cpu()

    @torch.inference_mode()
    def load(self):
        torch.npu.set_device(DEVICE)
        self.stream = torch.npu.current_stream().npu_stream
        if isinstance(self.cam, SwitchConnector) and not self.pull:
            self.cam.data_stream = torch.npu.current_stream()
        while True:
            slot = len(self.traffic) % len(LAYERS)
            if self.turns is not None and self.turns.readable:
                turn = self.turns.recv()
                if turn is None:
                    break
                if turn != slot:
                    raise RuntimeError("TP peers requested different model layers")
            else:
                turn = None if self.stop.is_set() else slot
                if self.turns is not None:
                    self.turns.send(turn)
                if turn is None:
                    break
            actual = self.exchange(slot)
            if not torch.equal(actual, self.references[slot]):
                torch.save(
                    (self.references[slot], actual),
                    self.path / f"mismatch-{self.rank}.pt",
                )
                raise RuntimeError(
                    f"rank {self.rank} output diverged at round {len(self.traffic)}"
                )
            self.traffic.append(time.monotonic_ns())

    def initialize_h2d(
        self, session: PushCAMSession, mark: Callable[[str], None]
    ) -> None:
        """Test-only variant of PushCAMSession.initialize for an unused candidate."""
        stream = torch.npu.current_stream(DEVICE)
        session.comm_args = torch.empty(
            (PUSH_CANCEL_FP16_ELEMENTS,), dtype=torch.float16, device=DEVICE
        )
        word = session.comm_args.view(torch.int32)
        if word.data_ptr() == self.session.comm_args.data_ptr():
            raise RuntimeError("Shared cancellation word")
        before, after = torch.npu.Event(), torch.npu.Event()
        mark("zero_begin")
        before.record()
        word.copy_(self.host_zero, non_blocking=True)
        after.record()
        mark("zero_enqueued")
        session._arm_cancel(DEVICE, word, torch.int32)
        mark("armed")
        print("pre_sync_events", before.query(), after.query(), flush=True)
        # Keep the production stream fence; never publish an unfinished copy.
        stream.synchronize()
        if not before.query() or not after.query():
            raise RuntimeError("Incomplete candidate H2D after stream fence")
        mark("zero_ready")
        session.placeholder = torch.empty((1,), dtype=session.dtype, device=DEVICE)

    def check_candidate(self, deadline: float) -> dict:
        """Cancel only the unused candidate; real old-group work follows."""
        if self.candidate is None:
            raise RuntimeError("Cannot verify a missing candidate")
        _, session, _, stream = self.candidate
        dtype = torch.int64 if self.pull else torch.int32
        index = PULL_STOP_INDEX if self.pull else 0
        active = self.session.comm_args.view(dtype)[index : index + 1]
        candidate = session.comm_args.view(dtype)[index : index + 1]
        host = torch.empty(2, dtype=dtype, device="cpu", pin_memory=True)

        def read_words():
            remaining_seconds(deadline)
            with torch.npu.stream(stream):
                host[:1].copy_(active, non_blocking=True)
                host[1:].copy_(candidate, non_blocking=True)
                stream.synchronize()
            return host.tolist()

        before = read_words()
        print("active_candidate_before", before, flush=True)
        if before != [0, 0]:
            raise RuntimeError(f"Unexpected initial cancel words: {before}")
        if self.pull:
            for owner, expected in (
                (self.session, self.epoch),
                (session, session.startup.session_epoch),
            ):
                if int(owner.comm_args.view(dtype)[PULL_EPOCH].item()) != expected:
                    raise RuntimeError("Incorrect native Pull epoch")
        remaining_seconds(deadline)
        session.stop_submitting()
        session.issue_cancel_copy().synchronize()
        after = read_words()
        if after != [0, 1]:
            raise RuntimeError(f"Candidate cancel was not isolated: {after}")
        return {"active_candidate_before": before, "active_candidate_after": after}

    def build(self, change: str, deadline: float) -> dict:
        cam = self.cam
        startup = Candidate(
            self.rank, ATTENTION, WORLD, recovery=True, deadline=deadline
        )
        startup.plan = cam.graph_startup.plan
        if self.case == "p1-fail" and self.rank == WORLD - 1:
            startup.plan = replace(startup.plan, executor_error=INJECTED)
        phases = {}

        def mark(stage):
            phases[stage] = time.monotonic_ns()
            print(stage, phases[stage], flush=True)

        mark("begin")
        before = memory()
        stream = torch.npu.Stream(device=DEVICE)
        if stream.npu_stream == self.stream:
            raise RuntimeError("Candidate shares the active data stream")
        with torch.npu.stream(stream):
            mark("rendezvous")
            try:
                group = cam._create_group(
                    startup, cam.afd_config.host, cam.afd_config.port + 1, change
                )
            except Exception as exc:
                if self.case != "p1-fail" or INJECTED not in str(exc):
                    raise
                mark("rejected")
                phases["store"] = startup.connected_ns
                self.failed_startup = startup  # Keep rank 0's Store until all replies.
                return dict(
                    phases=phases, error=str(exc), before=before, after=memory()
                )
            mark("pg")
            if self.case == "p1-fail":
                raise RuntimeError("Injected invalid plan was accepted")
            name = cam._comm_name(group)
            mark("comm")
            window = query_hccl_window(name, self.rank)
            ensure_independent_windows(self.old, window)
            if name == cam.group_name or group is cam.cam_pg:
                raise RuntimeError("Candidate aliases the active communicator")
            mark("window")
            session = cam._new_session(startup)
            if self.case.endswith("-h2d"):
                assert isinstance(session, PushCAMSession)
                self.initialize_h2d(session, mark)
            else:
                mark("init_begin")
                session.initialize(DEVICE, name)
                if self.pull:
                    phases["pull_local_ready"] = startup.initialized_ns
            self.candidate = (group, session, startup, stream)
            if session.comm_args.data_ptr() == self.session.comm_args.data_ptr():
                raise RuntimeError("Shared cancellation word")
            mark("session")
            cam._confirm_candidate(startup)
            mark("confirmed")
        phases.update(store=startup.connected_ns, plan=startup.negotiated_ns)
        return dict(
            phases=phases,
            epoch=startup.session_epoch,
            name=name,
            window=asdict(window),
            before=before,
            after=memory(),
            stream=stream.npu_stream,
            data_stream=self.stream,
        )

    def command(self, action: str, deadline: float, change: str):
        if action == "prime":
            self.references = [self.exchange(i) for i in range(len(LAYERS))]
            for tensor in self.references:
                if not torch.isfinite(tensor).all() or not tensor.count_nonzero():
                    raise RuntimeError("Invalid reference output")
            if torch.equal(*self.references):
                raise RuntimeError("Reference cases are indistinguishable")
            torch.save(self.references, self.path / f"reference-{self.rank}.pt")
            if self.case.startswith(PULL_SWITCH_CASES):
                digests = tuple(
                    hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()
                    for t in self.references
                )
                if self.cam.tp_size == 2:
                    if self.case != TP2_REFERENCE:
                        original = torch.load(
                            Path("/reference") / f"reference-{self.rank}.pt",
                            weights_only=True,
                        )
                        if not all(
                            torch.equal(x, y) and x.dtype == y.dtype == torch.bfloat16
                            for x, y in zip(self.references, original, strict=True)
                        ):
                            raise RuntimeError(
                                "TP2 result differs from legacy MegaPull"
                            )
                        self.references = original
                    return {"tp2_bf16": digests, "recovery": self.session.recovery}
                if digests != P7_DIGESTS[self.rank]:
                    raise RuntimeError(f"Different BF16 outputs from P7: {digests}")
                return {"p7_bf16": digests}
        elif action == "idle":
            if self.pull:
                self.pending.clear()
                if (
                    not self.pending.wait(remaining_seconds(deadline))
                    or self.work != PRIMED
                ):
                    raise RuntimeError("No idle Pull return after priming")
                return {"idle_returns": self.idle_returns, "completed": self.work}
            if (
                not self.pending.wait(remaining_seconds(deadline))
                or self.marker.query()
            ):
                raise RuntimeError("No outstanding DR after priming")
            return {"pending_dr": True}
        elif action == "hold":
            if not self.held.wait(remaining_seconds(deadline)):
                raise TimeoutError("F did not reach injection point")
            return {"completed": self.work}
        elif action == "partial":
            # Only the first A1 shard publishes. With no sibling COMMIT, the
            # enqueued native Combine cannot finish until the real STOP copy.
            self.exchange(0, publish_only=True)
            with self.cam.attention_step():
                output = self.cam.recv_ffn_output(self.inputs[0][0])
                done = torch.npu.Event()
                done.record()
                if done.query():
                    raise RuntimeError("Combine returned on a partial TP publication")
                self.session.stop_submitting()
                self.session.issue_cancel_copy()
            status = int(
                self.session.comm_args.view(torch.int64)[PULL_FAILURE_INDEX].item()
            )
            sequence = int(
                self.session.comm_args.view(torch.int64)[PULL_ACTIVE_SEQUENCE].item()
            )
            if (
                status != PULL_CANCELLED
                or sequence != PRIMED // ATTENTION + 1
                or output.dtype != torch.bfloat16
                or output.shape != self.inputs[0][0].shape
                or output.count_nonzero().item()
            ):
                raise RuntimeError("Native TP STOP did not return a zero shard")
            return dict(
                status=status, sequence=sequence, cancelled_rows=output.shape[0]
            )
        elif action == "publish":
            self.exchange(0, publish_only=True)
            if self.pull:
                self.session.check_pull_status()
        elif action == "release":
            self.gate.set()
            if not self.victim_selected.wait(remaining_seconds(deadline)):
                raise TimeoutError("Missing A1 transaction after release")
            if self.pull:
                return {"a1_sequence": self.orphan_sequence, "completed": self.work}
        elif action == "load":
            self.thread = threading.Thread(target=self.load, daemon=True)
            self.thread.start()
        elif action == "sample":
            return {"completed": len(self.traffic), "work": self.work}
        elif action == "build":
            return self.build(change, deadline)
        elif action == "prepare":
            assert isinstance(self.cam, SwitchConnector)
            timing: dict[str, int | bool] = {"begin": time.monotonic_ns()}
            self.cam.timing = timing
            epoch = self.cam.prepare_online_session(
                change, self.cam.afd_config.host, TARGET_PORT, deadline
            )
            timing["confirmed"] = time.monotonic_ns()
            if (
                self.cam.ffn_session() is not self.session
                or self.cam.graph_startup.session_epoch != self.epoch
            ):
                raise RuntimeError("Preparation replaced the active session")
            return {"epoch": epoch, "phases": timing, "memory": memory()}
        elif action == "activate":
            self.cam.activate_online_session(change)
            installed = time.monotonic_ns()
            current = self.cam.ffn_session()
            window = query_hccl_window(self.cam.group_name, self.rank)
            if self.old is not None:
                if self.session.comm_args is not None:
                    raise RuntimeError("Old session not released")
                ensure_independent_windows(self.old, window)
            if current is self.session or type(current) is not type(self.session):
                raise RuntimeError("Missing or mismatched new CAM session")
            self.old, self.session = window, current
            self.epoch = self.cam.graph_startup.session_epoch
            self.stop = threading.Event()
            self.work = 0
            self.old_count = len(self.traffic)
            # Each A sends exactly one striped verification transfer before load.
            self.warmups = ATTENTION
            if self.ffn:
                self.start_receiver()
            self.cam.verify_session(change, deadline)
            if self.pull:
                self.check_inbox()
                state = current.comm_args.view(torch.int64)
                if int(state[PULL_EPOCH].item()) != self.epoch or int(
                    state[PULL_STOP_INDEX].item()
                ):
                    raise RuntimeError("Installed Pull state is stale or stopped")
            return dict(
                epoch=self.epoch,
                installed=installed,
                verified=time.monotonic_ns(),
                window=asdict(window),
                pid=os.getpid(),
            )
        elif action == "check_candidate":
            return self.check_candidate(deadline)
        elif action in ("stop", "freeze"):
            self.retiring = action == "freeze"
            self.stop.set()
            if self.ffn and (not self.pull or self.retiring):
                self.session.stop_submitting()
                self.session.issue_cancel_copy()
            if self.thread is not None:
                self.thread.join(remaining_seconds(deadline))
                if self.thread.is_alive():
                    raise RuntimeError("Data thread did not stop")
            if self.cam.has_pending_attention:
                raise RuntimeError("Old execution did not stop cleanly")
            if action == "freeze" and not self.ffn:
                # A exits at a complete DS/CR boundary, before F stops receiving.
                self.session.stop_submitting()
                self.session.issue_cancel_copy()
            if self.pull and not self.retiring:
                torch.npu.synchronize()
                self.session.check_pull_status()
            elif self.ffn or action == "freeze":
                if not self.session.wait_submissions_stopped(deadline):
                    raise TimeoutError("Active CAM submissions")
                torch.npu.synchronize()
                if self.ffn and not self.pull:
                    self.session.confirm_shutdown()
            if self.ffn and self.retiring and self.case == "p10-partial":
                last = PULL_LAST_SEQUENCE + PULL_WORDS_PER_LINE
                seq = int(self.session.comm_args.view(torch.int64)[last].item())
                if seq != PRIMED // ATTENTION or self.session.pull_has_active_source():
                    raise RuntimeError("F consumed an incomplete TP transaction")
                print("partial A1 skipped", seq, flush=True)
            if not self.ffn and action == "stop":
                (self.path / f"times-{self.rank}.json").write_text(
                    json.dumps(self.traffic)
                )
            return {
                "completed": len(self.traffic) - self.old_count,
                "measured": self.work - self.warmups if self.ffn else 0,
                "fenced": time.monotonic_ns(),
            }
        elif action == "drained":
            torch.npu.synchronize()
            if (
                self.cam.graph_startup.session_epoch != self.epoch
                or self.cam.ffn_session() is not self.session
                or query_hccl_window(self.cam.group_name, self.rank) != self.old
            ):
                raise RuntimeError("Active session changed")
            return {"epoch": self.epoch, "memory": memory()}
        elif action == "close":
            if self.candidate is not None:
                group, session, _, _stream = self.candidate
                if self.pull:
                    # The candidate only ran init and an isolated STOP write;
                    # it never owned a receiver or published a transaction.
                    if not session.wait_submissions_stopped(deadline):
                        raise TimeoutError("Undrained candidate Pull session")
                    session.check_pull_status()
                    if session.pull_has_active_source():
                        raise RuntimeError("Unexpected active candidate source")
                dist.destroy_process_group(group)
                session.release()
                self.candidate = None
            if self.pull and self.ffn:
                self.session.finish_receiver()
            self.cam.close()
            dist.destroy_process_group()
            return {"memory": memory()}
        else:
            raise ValueError(action)
        return {}


@torch.inference_mode()
def run(
    rank: int,
    case: str,
    path: Path,
    pipe: Connection,
    replacement: str | None,
    turns: Connection | None,
):
    probe = Probe(rank, case, path, replacement, turns)
    pipe.send(
        (
            "ready",
            dict(
                epoch=probe.epoch,
                window=asdict(probe.old) if probe.old is not None else None,
                group=probe.cam.group_name,
                pid=os.getpid(),
            ),
        )
    )
    while True:
        action, deadline, change = pipe.recv()
        remaining_seconds(deadline)
        data = probe.command(action, deadline, change)
        remaining_seconds(deadline)
        pipe.send((action, data))
        if action == "close":
            return
