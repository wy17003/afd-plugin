# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The AFD sentinel's independent RECOVER channel to all local workers."""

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
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
from threading import Thread
from typing import TYPE_CHECKING, Literal, Protocol, cast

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
    phase: Literal["ACCEPTED", "CANCEL_ISSUED", "PREPARED", "FAILED"]


class RecoveryWorker(Protocol):
    rank: int

    def bind_afd_recovery(self, rank: int) -> None: ...

    @property
    def afd_generation(self) -> int: ...

    def prepare_afd_recovery(
        self, command: RecoverCommand, accepted: Callable[[], None]
    ) -> None:
        """Acknowledge the CAM fence. TP workers drain later on the executor."""
        ...


def _run_worker_control(
    worker: RecoveryWorker, rank: int, channel: Connection, cooperative: bool
) -> None:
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
                    channel.send(
                        WorkerReply(
                            command, pid, "CANCEL_ISSUED" if cooperative else "PREPARED"
                        )
                    )
        except (EOFError, OSError):
            # The sentinel closed its end of the pipe.
            return


def _start_worker_control(
    worker: RecoveryWorker,
    rank: int,
    endpoints: tuple[bytes, ...] | Connection,
    cooperative: bool,
) -> int:
    # The MP broadcast must not unpickle another rank's one-use descriptor.
    if isinstance(endpoints, tuple):
        index = worker.rank if len(endpoints) > 1 else 0
        if not 0 <= index < len(endpoints):
            raise ValueError("invalid executor rank for AFD control")
        channel = ForkingPickler.loads(endpoints[index])
    else:
        channel = endpoints
    # A successful startup probe must imply that the worker can receive
    # RECOVER. Bind its runner before the control thread or FFN loop starts.
    try:
        worker.bind_afd_recovery(rank)
        Thread(
            target=_run_worker_control,
            args=(worker, rank, channel, cooperative),
            name=f"AFDWorkerControl-{rank}",
            daemon=True,
        ).start()
    except Exception:
        channel.close()
        raise
    return os.getpid()


class AFDWorkerControlChannel:
    """Keep cancellation and acknowledgements off both ordinary RPC queues."""

    def __init__(
        self, channels: dict[Connection, int], ordered_finish: bool = False
    ) -> None:
        self._ordered_finish = ordered_finish or len(channels) > 1
        self._channels = channels

    @classmethod
    def bind(
        cls,
        executor: Executor,
        rank: int,
        worker_pids: tuple[int, ...],
        ordered_finish: bool = False,
    ) -> AFDWorkerControlChannel:
        """Transfer one pipe per executor rank with one broadcast setup RPC."""
        if not worker_pids or len(set(worker_pids)) != len(worker_pids):
            raise ValueError("invalid AFD worker identities")
        local = worker_pids == (os.getpid(),)
        channels: dict[Connection, int] = {}
        children: list[Connection] = []
        try:
            for pid in worker_pids:
                parent, child = Pipe()
                channels[parent] = pid
                children.append(child)
            endpoints = (
                children[0]
                if local
                else tuple(bytes(ForkingPickler.dumps(child)) for child in children)
            )
            pids = executor.collective_rpc(
                _start_worker_control,
                args=(rank, endpoints, ordered_finish or len(worker_pids) > 1),
            )
            if pids != list(worker_pids):
                raise RuntimeError("unexpected AFD worker identity")
            return cls(channels, ordered_finish)
        except BaseException:
            for parent in channels:
                parent.close()
            raise
        finally:
            if not local or any(parent.closed for parent in channels):
                for child in children:
                    child.close()

    def recover(
        self, command: RecoverCommand, accepted: Callable[[], None]
    ) -> Future[int]:
        """The EngineCore sentinel admits at most one command per generation."""
        result: Future[int] = Future()

        def collect() -> None:
            try:
                command.remaining()
                # Dispatch to every reachable worker before waiting for any reply.
                failure = None
                for channel in self._channels:
                    try:
                        channel.send(command)
                    except OSError as exc:
                        failure = exc
                if failure is not None:
                    raise failure
                remaining = set(self._channels)
                fenced: set[Connection] = set()
                terminal = "CANCEL_ISSUED" if self._ordered_finish else "PREPARED"
                # wait returns a subset of its inputs. Typeshed also permits
                # sockets and handles, and omits Windows PipeConnection.
                wait_pipes = cast(
                    Callable[[list[Connection], float], list[Connection]], wait
                )
                while remaining:
                    readable = wait_pipes(list(remaining), command.remaining())
                    if not readable:
                        raise TimeoutError(f"rank {command.rank} missing {terminal}")
                    for channel in readable:
                        reply: WorkerReply = channel.recv()
                        command.remaining()
                        if (
                            reply.pid != self._channels[channel]
                            or reply.command != command
                        ):
                            continue
                        if reply.phase == "ACCEPTED":
                            if channel in fenced:
                                continue
                            fenced.add(channel)
                            if len(fenced) == len(self._channels):
                                accepted()
                        elif reply.phase == terminal and channel in fenced:
                            remaining.remove(channel)
                        else:
                            raise RuntimeError(
                                f"rank {command.rank} worker {reply.pid} "
                                "failed to prepare"
                            )
                command.remaining()
                result.set_result(command.rank)
            except Exception as exc:
                result.set_exception(exc)

        Thread(target=collect, name="AFDRecoveryReplies", daemon=True).start()
        return result

    def close(self) -> None:
        for channel in self._channels:
            channel.close()
