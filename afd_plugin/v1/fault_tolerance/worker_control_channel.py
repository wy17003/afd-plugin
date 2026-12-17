# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The AFD sentinel's independent RECOVER channel to its local TP1 worker."""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pipe
from multiprocessing.reduction import ForkingPickler
from threading import Thread
from typing import TYPE_CHECKING, Literal, Protocol

if sys.platform == "win32":
    from multiprocessing.connection import PipeConnection as Connection
else:
    from multiprocessing.connection import Connection

if TYPE_CHECKING:
    from vllm.v1.executor import Executor


@dataclass(frozen=True)
class RecoverCommand:
    change_id: str
    generation: int
    rank: int
    deadline: float

    def remaining(self) -> float:
        timeout = self.deadline - time.monotonic()
        if not math.isfinite(timeout) or timeout <= 0:
            raise TimeoutError("AFD recovery expired")
        return timeout


@dataclass(frozen=True)
class WorkerReply:
    command: RecoverCommand
    pid: int
    phase: Literal["ACCEPTED", "PREPARED", "FAILED"]


class RecoveryWorker(Protocol):
    def bind_afd_recovery(self, rank: int) -> None: ...

    @property
    def afd_generation(self) -> int: ...

    def prepare_afd_recovery(
        self, command: RecoverCommand, accepted: Callable[[], None]
    ) -> None:
        """Call accepted after fencing submissions. Return only after quiescing."""
        ...


def _run_worker_control(worker: RecoveryWorker, rank: int, channel: Connection) -> None:
    pid = os.getpid()
    # A failed preparation never retries in place. The generation therefore
    # also sequences commands within this worker process.
    last_generation = -1
    with channel:
        try:
            while True:
                command: RecoverCommand = channel.recv()
                if command.generation <= last_generation:
                    continue
                try:
                    command.remaining()
                    if (
                        command.rank != rank
                        or command.generation != worker.afd_generation
                    ):
                        raise ValueError("stale worker recovery command")
                    last_generation = command.generation
                    worker.prepare_afd_recovery(
                        command,
                        partial(channel.send, WorkerReply(command, pid, "ACCEPTED")),
                    )
                    command.remaining()
                except Exception:
                    logging.getLogger(__name__).exception(
                        "AFD preparation failed change_id=%s rank=%d pid=%d",
                        command.change_id,
                        rank,
                        pid,
                    )
                    channel.send(WorkerReply(command, pid, "FAILED"))
                else:
                    channel.send(WorkerReply(command, pid, "PREPARED"))
        except (EOFError, OSError):
            # The sentinel closed its end of the pipe.
            return


def _start_worker_control(
    worker: RecoveryWorker, rank: int, endpoint: bytes | Connection
) -> int:
    channel = (
        ForkingPickler.loads(endpoint) if isinstance(endpoint, bytes) else endpoint
    )
    # A successful startup probe must imply that the worker can receive
    # RECOVER. Bind its runner before the control thread or FFN loop starts.
    try:
        worker.bind_afd_recovery(rank)
        Thread(
            target=_run_worker_control,
            args=(worker, rank, channel),
            name=f"AFDWorkerControl-{rank}",
            daemon=True,
        ).start()
    except Exception:
        channel.close()
        raise
    return os.getpid()


class AFDWorkerControlChannel:
    """Keep cancellation and acknowledgements off both ordinary RPC queues."""

    def __init__(self, channel: Connection, pid: int) -> None:
        self._channel = channel
        self._pid = pid

    @classmethod
    def bind(
        cls, executor: Executor, rank: int, worker_pid: int
    ) -> AFDWorkerControlChannel:
        """Run a single setup RPC before the engine accepts any traffic.

        vLLM MP broadcasts pickled arguments to an already spawned process.
        Use the multiprocessing pipe reducer to transfer a one-use handle
        (DupFd on Linux) instead of pickling a process-local descriptor.
        The uni executor hands the endpoint to its own worker directly.
        """
        parent, child = Pipe()
        local = worker_pid == os.getpid()
        try:
            endpoint = child if local else bytes(ForkingPickler.dumps(child))
            pids = executor.collective_rpc(_start_worker_control, args=(rank, endpoint))
            if pids != [worker_pid]:
                raise RuntimeError("unexpected AFD worker identity")
            return cls(parent, worker_pid)
        except BaseException:
            parent.close()
            raise
        finally:
            if not local or parent.closed:
                child.close()

    def recover(
        self, command: RecoverCommand, accepted: Callable[[], None]
    ) -> Future[int]:
        """The EngineCore sentinel admits at most one command per generation."""
        result: Future[int] = Future()

        def collect() -> None:
            try:
                command.remaining()
                self._channel.send(command)
                fenced = False
                while self._channel.poll(command.remaining()):
                    reply: WorkerReply = self._channel.recv()
                    if reply.pid != self._pid or reply.command != command:
                        continue
                    command.remaining()
                    if reply.phase == "ACCEPTED":
                        if not fenced:
                            fenced = True
                            accepted()
                    elif reply.phase == "PREPARED" and fenced:
                        result.set_result(command.rank)
                        return
                    else:
                        raise RuntimeError(f"rank {command.rank} failed to prepare")
                raise TimeoutError(f"rank {command.rank} missing PREPARED")
            except Exception as exc:
                result.set_exception(exc)

        Thread(target=collect, name="AFDRecoveryReplies", daemon=True).start()
        return result

    def close(self) -> None:
        self._channel.close()
