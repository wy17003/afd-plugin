# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Device work for the isolated, four-process AsyncPush probes."""

from __future__ import annotations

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
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_session import (
    PUSH_CANCEL_FP16_ELEMENTS,
    CAMReceiverStoppedError,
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


def connector_for(rank: int) -> CAMAsyncAFDConnector:
    attention = rank < ATTENTION
    offset = rank if attention else rank - ATTENTION
    config = SimpleNamespace(
        additional_config={
            "afd": {
                "connector": "CAMAsyncAFDConnector",
                "role": "attention" if attention else "ffn",
                "async_dp": True,
                "compute_gate_on_attention": True,
                "num_attention_ranks": ATTENTION,
                "num_ffn_ranks": WORLD - ATTENTION,
                "dp_rank_offset" if attention else "ep_rank_offset": offset,
                "host": os.environ["HCCL_IF_IP"],
                "port": int(os.environ["AFD_E2E_AFD_PORT"]),
                "connector_extra_config": {
                    "dynamicQuant": 1,
                    "attn_ranks_per_dp": 1,
                    "hccl_buffer_size": int(os.environ["HCCL_BUFFSIZE"]),
                },
            }
        },
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enforce_eager=True,
            hf_config=SimpleNamespace(
                hidden_size=HIDDEN,
                num_experts_per_tok=TOP_K,
                n_routed_experts=EXPERTS * (WORLD - ATTENTION),
            ),
        ),
        parallel_config=SimpleNamespace(
            enable_dbo=False,
            use_ubatching=False,
            use_sequence_parallel_moe=False,
            tensor_parallel_size=1,
            data_parallel_size=1,
            data_parallel_size_local=1,
            _api_process_count=1,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=MAX_TOKENS, async_scheduling=False
        ),
        speculative_config=None,
    )
    return CAMAsyncAFDConnector(rank, 0, config, parse_afd_config(config), offset)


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


class Probe:
    def __init__(self, rank: int, case: str, path: Path):
        self.rank, self.case, self.path = rank, case, path
        self.gate = threading.Event()
        self.stop = threading.Event()
        self.pending = threading.Event()
        self.held = threading.Event()
        self.victim_selected = threading.Event()
        self.traffic: list[int] = []
        self.candidate: (
            tuple[dist.ProcessGroup, PushCAMSession, Candidate, torch.npu.Stream] | None
        ) = None
        self.work = 0
        self.stream = None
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
        self.cam = cam = connector_for(rank)
        self.session = cam.ffn_session()
        if not isinstance(self.session, PushCAMSession) or not self.session.recovery:
            raise RuntimeError("Expected recovery-enabled AsyncPush")
        if rank >= ATTENTION:
            layers = SyntheticModel(DEVICE, True, weight_seed=rank).layers
            self.executor = AsyncCAMLayeredExecutor(layers)
            cam.graph_startup.plan = FFNGraphPlan(
                signature=expert_weight_signature(layers, cam_receive_capacity()),
                layer_ids=LAYERS,
                quantization=self.executor.quantization,
            )
        cam.init_afd_connector()
        self.epoch = cam.graph_startup.session_epoch
        self.old = query_hccl_window(cam.group_name, rank)
        if case.endswith("-h2d"):
            # Keep the pinned source alive across the asynchronous copy.
            self.host_zero = torch.zeros(
                1, dtype=torch.int32, device="cpu", pin_memory=True
            )
            if not self.host_zero.is_pinned():
                raise RuntimeError("H2D zero source is not pinned")
        if rank >= ATTENTION:
            self.thread = threading.Thread(target=self.serve, daemon=True)
            self.thread.start()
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
        while not self.stop.is_set():
            slot = len(self.traffic) % len(LAYERS)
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
        active = self.session.comm_args.view(torch.int32)
        candidate = session.comm_args.view(torch.int32)
        host = torch.empty(2, dtype=torch.int32, device="cpu", pin_memory=True)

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
            session = PushCAMSession(cam.activation_dtype, recovery=True)
            if self.case.endswith("-h2d"):
                self.initialize_h2d(session, mark)
            else:
                session.initialize(DEVICE, name)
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
        elif action == "idle":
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
        elif action == "publish":
            self.exchange(0, publish_only=True)
        elif action == "release":
            self.gate.set()
            if not self.victim_selected.wait(remaining_seconds(deadline)):
                raise TimeoutError("Missing A1 transaction after release")
        elif action == "load":
            self.thread = threading.Thread(target=self.load, daemon=True)
            self.thread.start()
        elif action == "sample":
            return {"completed": len(self.traffic), "work": self.work}
        elif action == "build":
            return self.build(change, deadline)
        elif action == "check_candidate":
            return self.check_candidate(deadline)
        elif action == "stop":
            self.stop.set()
            if self.rank >= ATTENTION:
                self.session.stop_submitting()
                self.session.issue_cancel_copy()
            self.thread.join(remaining_seconds(deadline))
            if self.thread.is_alive() or self.cam.has_pending_attention:
                raise RuntimeError("Old execution did not stop cleanly")
            if self.rank >= ATTENTION:
                if not self.session.wait_submissions_stopped(deadline):
                    raise TimeoutError("Active F submissions")
                torch.npu.synchronize()
                self.session.confirm_shutdown()
            else:
                (self.path / f"times-{self.rank}.json").write_text(
                    json.dumps(self.traffic)
                )
            return {
                "completed": len(self.traffic),
                "measured": self.work - PRIMED if self.rank >= ATTENTION else 0,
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
                dist.destroy_process_group(group)
                session.release()
                self.candidate = None
            self.cam.close()
            dist.destroy_process_group()
            return {"memory": memory()}
        else:
            raise ValueError(action)
        return {}


@torch.inference_mode()
def run(rank: int, case: str, path: Path, pipe: Connection):
    probe = Probe(rank, case, path)
    pipe.send(
        (
            "ready",
            dict(
                epoch=probe.epoch,
                window=asdict(probe.old),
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
