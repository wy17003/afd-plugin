# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise the real control channel while the normal Worker RPC is stuck."""

from __future__ import annotations

import multiprocessing
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from afd_plugin.v1.fault_tolerance.worker_control_channel import (
    AFDWorkerControlChannel,
    RecoverCommand,
    WorkerReply,
)
from tests.unit.fakes.fault_tolerance import CHANGE, NEXT

WAIT = 10


class Worker:
    afd_generation = 0

    def __init__(self, preparing, release, rank=0):
        self.rank = rank
        self.preparing = preparing
        self.release = release

    def execute_model(self, blocked, unblock):
        blocked.set()
        assert unblock.wait(WAIT)

    def bind_afd_recovery(self, rank):
        self.engine = rank

    def prepare_afd_recovery(self, command, accepted):
        assert command.rank == self.engine
        accepted()
        self.preparing.set()
        if not self.release.wait(WAIT):
            raise TimeoutError


def _worker_main(connection, worker, blocked, unblock):
    with connection:
        method, args = pickle.loads(connection.recv_bytes())
        connection.send([method(worker, *args)])
        worker.execute_model(blocked, unblock)


class Executor:
    def __init__(self, worker, connections):
        self.worker = worker
        self.connections = connections

    def collective_rpc(self, method, args):
        if not self.connections:
            return [method(self.worker, *args)]
        message = pickle.dumps((method, args))
        for connection in self.connections:
            connection.send_bytes(message)
        results = []
        for connection in self.connections:
            assert connection.poll(WAIT)
            results.extend(connection.recv())
        return results


@pytest.fixture(params=[0, 1, 2, 4], ids=["uni", "mp", "tp2", "tp4"])
def blocked_executor(request):
    ctx = multiprocessing.get_context("spawn")
    unblock, release = ctx.Event(), ctx.Event()
    blocked, preparing, parents, processes = [], [], [], []
    for rank in range(request.param or 1):
        blocked.append(ctx.Event())
        preparing.append(ctx.Event())
        worker = Worker(preparing[-1], release, rank)
        if request.param:
            parent, child = ctx.Pipe()
            process = ctx.Process(
                target=_worker_main, args=(child, worker, blocked[-1], unblock)
            )
            process.start()
            child.close()
            parents.append(parent)
            processes.append(process)
    executor = Executor(worker, parents)
    pids = tuple(process.pid for process in processes) or (os.getpid(),)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            control = AFDWorkerControlChannel.bind(executor, 1, pids)
            if not processes:
                pool.submit(
                    executor.collective_rpc, Worker.execute_model, (blocked[0], unblock)
                )
            try:
                assert all(event.wait(WAIT) for event in blocked)
                yield control, preparing, release
            finally:
                control.close()
        finally:
            release.set()
            unblock.set()
            for parent, process in zip(parents, processes, strict=True):
                parent.close()
                process.join(WAIT)
                assert process.exitcode == 0


def test_worker_binding_failure_stops_startup():
    def unsupported(rank):
        raise RuntimeError("unsupported connector")

    worker = SimpleNamespace(bind_afd_recovery=unsupported)
    with pytest.raises(RuntimeError, match="unsupported connector"):
        AFDWorkerControlChannel.bind(Executor(worker, None), 0, (os.getpid(),))


def test_blocked_rpc_cannot_delay_recover_or_either_acknowledgement(blocked_executor):
    control, preparing, release = blocked_executor
    accepted = Event()
    command = RecoverCommand(str(CHANGE), 0, 1, time.monotonic() + WAIT)
    result = control.recover(command, accepted.set)
    assert all(event.wait(WAIT) for event in preparing)
    assert accepted.wait(WAIT)
    assert not result.done()
    release.set()
    assert result.result(WAIT) == 1


def test_wrong_generation_cannot_cancel_the_current_session(blocked_executor):
    control, preparing, _ = blocked_executor
    command = RecoverCommand(str(CHANGE), 1, 1, time.monotonic() + WAIT)
    with pytest.raises(RuntimeError, match="rank 1"):
        control.recover(command, Event().set).result(WAIT)
    assert not any(event.is_set() for event in preparing)


def test_stale_replies_cannot_mask_the_active_workers_failure():
    channel, peer = multiprocessing.Pipe()
    with channel, peer:
        pid = os.getpid()
        command = RecoverCommand(str(CHANGE), 2, 1, time.monotonic() + WAIT)
        control = AFDWorkerControlChannel({channel: pid})
        result = control.recover(command, Event().set)
        assert peer.poll(WAIT) and peer.recv() == command
        peer.send(WorkerReply(command, pid, "ACCEPTED"))
        peer.send(WorkerReply(command, pid - 1, "PREPARED"))
        for stale in (
            replace(command, rank=0),
            replace(command, change_id=str(NEXT)),
            replace(command, generation=1),
        ):
            peer.send(WorkerReply(stale, pid, "PREPARED"))
        peer.send(WorkerReply(command, pid, "FAILED"))
        with pytest.raises(RuntimeError, match="rank 1"):
            result.result(WAIT)


def test_accepted_cannot_extend_the_deadline(monkeypatch):
    pid = os.getpid()
    command = RecoverCommand(str(CHANGE), 0, 1, 10.0)
    now = 0.0

    def accepted():
        nonlocal now
        now = command.deadline

    monkeypatch.setattr(
        "afd_plugin.v1.fault_tolerance.worker_control_channel.time",
        SimpleNamespace(monotonic=lambda: now),
    )
    channel, peer = multiprocessing.Pipe()
    with channel, peer:
        result = AFDWorkerControlChannel({channel: pid}).recover(command, accepted)
        assert peer.poll(WAIT) and peer.recv() == command
        peer.send(WorkerReply(command, pid, "ACCEPTED"))
        peer.send(WorkerReply(command, pid, "PREPARED"))
        with pytest.raises(TimeoutError):
            result.result(WAIT)
