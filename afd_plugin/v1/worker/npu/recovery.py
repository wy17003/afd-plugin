# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Same-slot CAM recovery, shared by the Attention and FFN NPU workers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from threading import Condition, Event, Thread
from typing import TYPE_CHECKING, Protocol, TypeAlias, cast, runtime_checkable

from afd_plugin.connectors.npu.async_cam_runtime.async_cam_session import (
    CAMReceiverStoppedError,
    PullCAMSession,
    PushCAMSession,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    CandidatePlanRejectedError,
)
from afd_plugin.v1.fault_tolerance import REJECTED_EPOCH
from afd_plugin.v1.fault_tolerance.worker_control_channel import RecoverCommand
from afd_plugin.v1.worker.npu import recovery_streams
from afd_plugin.validation import ordered_attention_finish

if TYPE_CHECKING:
    import torch
    from vllm.v1.outputs import AsyncModelRunnerOutput

    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
        AsyncCAMGraphStartup,
    )
    from afd_plugin.v1.worker.npu.async_ffn_model_runner import AsyncNPUFFNModelRunner
    from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
        AFDNPUAttentionModelRunnerV2,
    )
    from afd_plugin.v1.worker.npu.attention_worker import AFDNPUAttentionWorker
    from afd_plugin.v1.worker.npu.ffn_worker import AFDNPUFFNWorker

    NPUWorker: TypeAlias = AFDNPUAttentionWorker | AFDNPUFFNWorker


@runtime_checkable
class RecoverySession(Protocol):
    def submission(self) -> AbstractContextManager[bool]: ...
    def stop_submitting(self) -> None: ...
    def issue_cancel_copy(self) -> torch.npu.Stream: ...
    def wait_submissions_stopped(self, deadline: float) -> bool: ...


@runtime_checkable
class RecoveryConnector(Protocol):
    graph_startup: AsyncCAMGraphStartup

    @property
    def has_pending_attention(self) -> bool: ...

    def commit_graph_startup(self) -> None: ...
    def ffn_session(self) -> RecoverySession: ...

    def prepare_online_session(
        self,
        change_id: str,
        host: str,
        port: int,
        deadline: float,
        *,
        pause: bool = False,
    ) -> int: ...

    def activate_online_session(
        self, change_id: str, *, release_graph: Callable[[], None] | None = None
    ) -> bool: ...

    def fail_candidate(self, change_id: str, error: Exception) -> None: ...

    def rebuild_session(
        self,
        change_id: str,
        host: str,
        port: int,
        deadline: float,
        *,
        release_graph: Callable[[], None] | None = None,
    ) -> bool:
        """Confirm a distinct new window and successful old-group retirement."""
        ...

    def verify_session(self, change_id: str, deadline: float) -> bool:
        """Return True only after validating traffic on the new group."""
        ...


class StepCancelledError(Exception):
    """The current submission belongs to a fenced session."""


@dataclass
class AFDRecoveryState:
    """Per-worker bookkeeping. Never hold the condition over device or IPC work."""

    rank: int
    connector: RecoveryConnector
    session: RecoverySession
    replacement: str | None
    tp_rank: int | None = None
    graph: bool = False
    ordered_finish: bool = False
    generation: int = 0
    command: RecoverCommand | None = None
    candidate: tuple[RecoverCommand, Future[tuple[int, int]]] | None = None
    prepared: bool = False
    stopped: bool = False
    error: Exception | None = None
    stage: str = "serving"
    condition: Condition = field(default_factory=Condition)
    streams: tuple[torch.npu.Stream, ...] = ()
    aborted: set[int] = field(default_factory=set)
    cancel_done: Event = field(default_factory=Event)
    submissions: int = 0
    waits: int = 0
    discarded_outputs: list[AsyncModelRunnerOutput] | None = None

    @property
    def reply_rank(self) -> int:
        return self.rank if self.tp_rank is None else self.tp_rank

    @property
    def cancelling_pull(self) -> bool:
        # Only single-rank eager Pull may unwind a draft instead of completing
        # it. The executor still owns the ordered output and device fence.
        return (
            self.ordered_finish
            and self.command is not None
            and self.discarded_outputs is not None
            and self.tp_rank is None
            and isinstance(self.session, PullCAMSession)
        )

    def check_running(self) -> None:
        with self.condition:
            if self.stopped:
                raise StepCancelledError

    def _cancelled(self, exc: Exception, stream: torch.npu.Stream) -> bool:
        with self.condition:
            command = self.command
            if not self.stopped and not self.cancelling_pull:
                return False
            if isinstance(exc, CAMReceiverStoppedError):
                return exc.session is self.session
            if command is None:
                return False
        # The synchronizing thread can wake before stream_abort returns.
        # It still owns its submission, so the old session cannot be replaced.
        try:
            if not self.cancel_done.wait(command.remaining()):
                return False
        except TimeoutError:
            return False
        return recovery_streams.is_stream_abort(exc, stream, self.aborted)

    @contextmanager
    def operation(
        self,
        stream: torch.npu.Stream,
        *,
        dependencies: tuple[torch.npu.Stream, ...] = (),
        output_session: RecoverySession | None = None,
    ) -> Iterator[None]:
        """Track a producer or a later get_output on the executor output thread."""
        with self.condition:
            if self.stopped or self.cancelling_pull:
                raise StepCancelledError
            if output_session is None:
                self.streams = (stream, *dependencies)
                self.submissions += 1
            else:
                if self.session is not output_session or self.command is not None:
                    raise StepCancelledError
                self.waits += 1
        try:
            yield
            self.check_running()
        except StepCancelledError:
            raise
        except Exception as exc:
            if self._cancelled(exc, stream):
                raise StepCancelledError from exc
            with self.condition:
                if self.error is None:
                    self.error = exc
            raise
        finally:
            with self.condition:
                if output_session is None:
                    self.submissions -= 1
                else:
                    self.waits -= 1
                self.condition.notify_all()

    def wait_idle(self, command: RecoverCommand, *, outputs: bool = False) -> None:
        with self.condition:
            while self.waits if outputs else self.submissions:
                self.condition.wait(command.remaining())
            if self.error is not None:
                raise self.error

    def failed(self, exc: Exception, *, drain: bool = False) -> None:
        with self.condition:
            # Failed Prepare closes recovery admission, but must not make one
            # TP rank skip a collective in an already broadcast model RPC.
            if not drain:
                self.stopped = True
            if self.error is None:
                self.error = exc
                exc.add_note(f"AFD rank {self.rank} failed during {self.stage}")
            self.condition.notify_all()
            candidate = self.candidate
        if candidate is not None:
            self.connector.fail_candidate(candidate[0].change_id, exc)


def bind_afd_recovery(worker: NPUWorker, rank: int) -> AFDRecoveryState:
    """Only the opted-in executor calls this before processing any requests."""
    import torch

    if (
        worker.afd_recovery is not None
        or rank != worker.parallel_config.data_parallel_rank
    ):
        raise RuntimeError("unexpected AFD worker binding")
    torch.npu.set_device(worker.device)
    recovery_streams.ensure_host_queue_drained()
    runner = worker.model_runner
    connector = runner.connector
    if not isinstance(connector, RecoveryConnector):
        raise RuntimeError("AFD connector does not support recovery")
    session = connector.ffn_session()
    if not isinstance(session, RecoverySession):
        raise RuntimeError("AFD session does not support recovery")
    tp_rank = worker.rank if worker.parallel_config.tensor_parallel_size > 1 else None
    return AFDRecoveryState(
        rank,
        connector,
        session,
        runner.afd_config.change_id,
        tp_rank,
        graph=not worker.model_config.enforce_eager,
        ordered_finish=worker.afd_expected_role == "attention"
        and ordered_attention_finish(worker.vllm_config),
    )


def state_for(worker: NPUWorker) -> AFDRecoveryState:
    state = worker.afd_recovery
    if state is None:
        raise RuntimeError("AFD recovery is not bound")
    return state


def supports_afd_candidate(worker: NPUWorker) -> bool:
    return state_for(worker).connector.graph_startup.online_capable


def prepare_afd_candidate(
    worker: NPUWorker, command: RecoverCommand, host: str, port: int, pause: bool
) -> Future[tuple[int, int]]:
    """The control thread forwards only the result of this worker-local Future."""
    import torch

    state = state_for(worker)
    connector = state.connector
    future: Future[tuple[int, int]] = Future()
    with state.condition:
        command.remaining()
        if (
            command.generation != state.generation
            or command.rank != state.rank
            or state.replacement is not None
            or state.candidate is not None
            or state.error is not None
            or state.stopped != pause
            or state.prepared != pause
            or not supports_afd_candidate(worker)
            or connector.ffn_session() is not state.session
        ):
            raise RuntimeError("Invalid AFD candidate preparation")
        if pause:
            # A rejected plan leaves the same generation fenced. Transfer the
            # completed fence to a fresh attempt without issuing Cancel twice.
            if state.command is None or not state.cancel_done.is_set():
                raise RuntimeError("Missing completed AFD cancellation")
            state.command = command
        elif state.command is not None:
            raise RuntimeError("Cannot prepare on a cancelling worker")
        state.candidate = (command, future)

    def prepare() -> None:
        try:
            torch.npu.set_device(worker.device)
            if not pause:
                worker.check_afd_execution()
            try:
                epoch = connector.prepare_online_session(
                    command.change_id, host, port, command.deadline, pause=pause
                )
            except CandidatePlanRejectedError:
                epoch = REJECTED_EPOCH
            if not pause:
                worker.check_afd_execution()
            with state.condition:
                command.remaining()
                if (
                    state.error is not None
                    or state.generation != command.generation
                    or state.stopped != pause
                    # Ordered TP cancellation leaves stopped=False until the
                    # executor drains, but already invalidates a late result.
                    or state.command != (command if pause else None)
                    or state.candidate != (command, future)
                    or connector.ffn_session() is not state.session
                ):
                    raise RuntimeError("Stale AFD candidate result")
                if epoch == REJECTED_EPOCH:
                    state.candidate = None
        except Exception as exc:
            connector.fail_candidate(command.change_id, exc)
            future.set_exception(exc)
        else:
            future.set_result((state.rank, epoch))

    Thread(target=prepare, name="AFDCandidate", daemon=True).start()
    return future


def prepare_afd_recovery(
    worker: NPUWorker, command: RecoverCommand, accepted: Callable[[], None]
) -> None:
    """Cancel CAM independently. TP execution drains on the ordered RPC queue."""
    import torch

    state = state_for(worker)
    with state.condition:
        command.remaining()
        if (
            command.generation != state.generation
            or command.rank != state.rank
            or state.stopped
            or state.command is not None
            or state.replacement is not None
        ):
            raise RuntimeError("stale or overlapping AFD recovery")
        state.command = command
        # MP may have broadcast an execute/sample pair that this rank has not
        # consumed yet. Preserve its native collective sequence until finish.
        state.stopped = not state.ordered_finish
        state.prepared = False
        state.discarded_outputs = []
        state.cancel_done.clear()
        state.aborted.clear()
    try:
        state.stage = "stop submissions"
        torch.npu.set_device(worker.device)
        session = state.session
        if state.connector.ffn_session() is not session:
            raise RuntimeError("AFD session changed before cancellation")
        session.stop_submitting()
        command.remaining()
        accepted()
        state.stage = "issue cancel copy"
        command.remaining()
        cancel_stream = session.issue_cancel_copy()
        command.remaining()
        if state.ordered_finish:
            state.stage = "draining model steps"
            return
        # A TP2 Pull receiver finishes any selected source locally. STOP
        # releases selection without waiting for a missing sibling's commit.
        if not state.graph and not (
            isinstance(session, PullCAMSession) and session.tp_size > 1
        ):
            state.stage = "abort old streams"
            state.aborted = recovery_streams.abort_recovery_streams(
                worker.get_afd_recovery_streams(), cancel_stream
            )
    except Exception as exc:
        state.failed(exc, drain=state.ordered_finish)
        raise
    finally:
        state.cancel_done.set()
    finish_afd_execution(worker, command)


def finish_afd_execution(worker: NPUWorker, command: RecoverCommand) -> int:
    """Fence the last ordered model step or finish inline on the receiver."""
    state = state_for(worker)
    with state.condition:
        command.remaining()
        if state.command != command or state.prepared or not state.cancel_done.is_set():
            raise RuntimeError("matching cancellation required for AFD finish")
        if state.ordered_finish and state.stopped:
            raise RuntimeError("AFD execution already fenced")
        state.stopped = True
    session = state.session
    try:
        state.stage = "stop old submissions"
        state.wait_idle(command)
        command.remaining()
        if session.wait_submissions_stopped(command.deadline) is not True:
            raise RuntimeError("old CAM submissions still active")
        recovery_streams.ensure_host_queue_drained()
        command.remaining()
        state.stage = "wait for execution exit"
        worker.wait_afd_execution_exit(command)
        allow_discard = not state.ordered_finish or state.cancelling_pull
        if not allow_discard and state.connector.has_pending_attention:
            raise RuntimeError("Unpaired CAM receive after Attention drain")
        state.stage = "synchronize device"
        command.remaining()
        worker.synchronize_device()
        # Disarm retention even if the deadline expired during synchronization.
        # Releasing the final tensor references can enter the device runtime.
        with state.condition:
            discarded, state.discarded_outputs = state.discarded_outputs, None
        del discarded
        if state.connector.ffn_session() is not session:
            raise RuntimeError("AFD session changed during cancellation")
        with state.condition:
            command.remaining()
            if state.command != command or state.generation != command.generation:
                raise RuntimeError("stale AFD preparation")
            if (
                allow_discard
                and isinstance(session, (PushCAMSession, PullCAMSession))
                and session.has_pending_attention
            ):
                session.discard_cancelled_attention()
            state.prepared = True
            state.stage = "prepared"
        return state.reply_rank
    except Exception as exc:
        state.failed(exc)
        raise


def rebuild_afd_group(
    worker: NPUWorker,
    change_id: str,
    generation: int,
    host: str,
    port: int,
    deadline: float,
) -> tuple[int, bool]:
    state = state_for(worker)
    command = RecoverCommand(change_id, generation, state.rank, deadline)
    with state.condition:
        command.remaining()
        if (
            state.command != command
            or not state.prepared
            or state.generation != generation
        ):
            raise RuntimeError("matching PREPARED required for AFD rebuild")
        # Consume before dropping the lock. Never repeat a partial retirement.
        state.prepared = False
    with _isolate_failure(state):
        state.stage = "rebuild session"
        if state.connector.ffn_session() is not state.session:
            raise RuntimeError("prepared AFD session has changed")
        command.remaining()
        release_graph = None
        if state.graph:
            runner = cast(
                "AFDNPUAttentionModelRunnerV2 | AsyncNPUFFNModelRunner",
                worker.model_runner,
            )
            release_graph = runner.release_afd_graph
        if state.candidate is not None:
            attempt, future = state.candidate
            if (
                attempt != command
                or not future.done()
                or future.result()[1] <= REJECTED_EPOCH
            ):
                raise RuntimeError("No matching prepared CAM candidate")
            rebuilt = state.connector.activate_online_session(
                change_id, release_graph=release_graph
            )
        else:
            rebuilt = state.connector.rebuild_session(
                change_id, host, port, deadline, release_graph=release_graph
            )
        if rebuilt is not True:
            raise RuntimeError("old AFD group retirement unconfirmed")
        session = state.connector.ffn_session()
        if session is state.session or not isinstance(session, RecoverySession):
            raise RuntimeError("new AFD session unavailable")
        command.remaining()
        state.stage = "bind new session"
        with state.condition:
            state.streams = ()
            state.aborted.clear()
            state.session = session
            state.stopped = False
        # The Sentinel and HTTP admission stay closed throughout recapture.
        worker.resume_afd_execution(command)
        if state.graph and worker.afd_expected_role == "attention":
            state.stage = "recapture Attention graphs"
            command.remaining()
            cast(
                "AFDNPUAttentionModelRunnerV2", worker.model_runner
            ).recover_afd_graph()
        _verify(worker, state, command)
        return state.reply_rank, state.connector.graph_startup.online_capable


@contextmanager
def _isolate_failure(state: AFDRecoveryState) -> Iterator[None]:
    try:
        yield
    except Exception as exc:
        installed = not state.stopped
        state.failed(exc)
        if installed:
            state.connector.graph_startup.fail(exc)
        raise


def _verify(
    worker: NPUWorker, state: AFDRecoveryState, command: RecoverCommand
) -> None:
    state.stage = "verify new session"
    session = state.session
    command.remaining()
    if state.error is not None:
        raise state.error
    worker.check_afd_execution()
    if state.graph and worker.afd_expected_role == "attention":
        cast("AFDNPUAttentionModelRunnerV2", worker.model_runner).verify_afd_graph()
    command.remaining()
    if state.connector.verify_session(command.change_id, command.deadline) is not True:
        raise RuntimeError("new AFD session verification failed")
    with state.condition:
        if state.error is not None:
            raise state.error
        if (
            state.command != command
            or state.generation != command.generation
            or state.session is not session
            or state.connector.ffn_session() is not session
        ):
            raise RuntimeError("AFD session changed during verification")
        worker.check_afd_execution()
        command.remaining()
        if state.connector.graph_startup.uses_graph:
            state.connector.commit_graph_startup()
        if state.replacement is None:
            state.generation += 1
        else:
            state.replacement = None
        state.command = None
        state.candidate = None
        state.stage = "serving"


def verify_afd_replacement(
    worker: NPUWorker, change_id: str, generation: int, deadline: float
) -> int:
    """The replacement already started on the new group and owns no old one."""
    state = state_for(worker)
    original = state.connector.graph_startup.deadline
    if original is None:
        raise RuntimeError("missing AFD replacement deadline")
    command = RecoverCommand(change_id, generation, state.rank, min(deadline, original))
    with state.condition:
        if (
            state.replacement != change_id
            or state.generation != generation
            or state.command is not None
        ):
            raise RuntimeError("unexpected AFD replacement")
        state.command = command
    with _isolate_failure(state):
        _verify(worker, state, command)
        return state.reply_rank
