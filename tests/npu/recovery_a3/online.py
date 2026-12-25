# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Supervise independent A3 ranks. Only the worker module imports the NPU stack."""

from __future__ import annotations

import argparse
import faulthandler
import json
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import traceback
from bisect import bisect_left
from contextlib import suppress
from itertools import pairwise
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import cast
from uuid import uuid4

A = (0, 1)
F = (2, 3)
ALL = A + F
CASES = (
    "p0-control",
    "p0-a1",
    "p0-a0",
    "p0-published",
    "p0-before-cs",
    "p1-busy",
    "p1-idle",
    "p1-idle-h2d",
    "p1-busy-h2d",
    "p1-fail",
)
STARTUP_S = 180
COMMAND_S = 30
BASELINE_S = 5
OBSERVE_S = 120
MAX_GAP_S = 5
NS = 1_000_000_000


def worker(rank: int, die: str, case: str, path: Path, pipe: Connection):
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = die
    with (path / f"rank-{rank}.log").open("w") as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())
    faulthandler.enable()
    if sys.platform == "linux":
        faulthandler.register(signal.SIGUSR1, all_threads=True)

    def fatal(args):
        traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback)
        sys.stderr.flush()
        # Never let a dead receiver or producer masquerade as a clean stop.
        os._exit(1)

    threading.excepthook = fatal
    from tests.npu.recovery_a3.online_worker import run

    run(rank, case, path, pipe)


def stats(times: list[int], start: int, end: int) -> dict:
    first, last = bisect_left(times, start), bisect_left(times, end)
    gaps = sorted((times[i] - times[i - 1]) for i in range(max(first, 1), last))
    return dict(
        count=last - first,
        rounds_s=(last - first) * NS / (end - start),
        p99_gap_ms=gaps[(len(gaps) * 99 - 1) // 100] / 1e6 if gaps else None,
    )


class Experiment:
    def __init__(self, case: str, path: Path):
        self.case, self.path = case, path
        self.change = str(uuid4())
        self.children: dict[int, BaseProcess] = {}
        self.pipes: dict[int, Connection] = {}
        self.result = dict(case=case, change_id=self.change, passed=False)

    def record(self, stage: str, **fields):
        event = dict(ns=time.monotonic_ns(), stage=stage, **fields)
        with (self.path / "events.jsonl").open("a") as out:
            print(json.dumps(event), file=out)
        print(event, flush=True)
        return event["ns"]

    def call(self, action: str, ranks=None, *, timeout=COMMAND_S) -> dict:
        deadline = time.monotonic() + timeout
        pending = {self.pipes[r]: r for r in (self.pipes if ranks is None else ranks)}
        self.record(action + "_begin", ranks=list(pending.values()))
        if action != "ready":
            for pipe in pending:
                pipe.send((action, deadline, self.change))
        replies = {}
        while pending:
            # wait() returns a subset of the submitted pipe endpoints.
            ready = cast(
                list[Connection],
                wait(list(pending), max(0, deadline - time.monotonic())),
            )
            if not ready:
                raise TimeoutError(f"{action}: missing ranks {list(pending.values())}")
            for pipe in ready:
                rank = pending.pop(pipe)
                try:
                    phase, data = pipe.recv()
                except EOFError as exc:
                    raise RuntimeError(f"Rank {rank} exited during {action}") from exc
                if phase != action:
                    raise RuntimeError(f"Unexpected {phase} from {rank}")
                replies[rank] = data
                self.record(action, rank=rank, **data)
        return replies

    def observe(self, sources, seconds):
        # Measure a workload window, never use a delay to infer readiness.
        start = time.monotonic_ns()
        deadline = time.monotonic() + seconds
        previous = self.call("sample", sources)
        while (left := deadline - time.monotonic()) > 0:
            if wait(list(self.pipes.values()), min(MAX_GAP_S, left)):
                raise RuntimeError("Unexpected worker exit during measurement")
            sample = self.call("sample", sources)
            for rank, reply in sample.items():
                if (
                    left >= MAX_GAP_S
                    and reply["completed"] <= previous[rank]["completed"]
                ):
                    raise RuntimeError(f"A{rank} stopped making progress")
            previous = sample
        return start, time.monotonic_ns()

    def kill_victim(self, rank: int):
        if sys.platform != "linux":
            raise RuntimeError("SIGKILL injection requires Linux")
        child = self.children[rank]
        if not child.is_alive():
            raise RuntimeError("Victim exited before injection")
        self.record("kill", rank=rank, pid=child.pid)
        child.kill()
        child.join(COMMAND_S)
        if child.exitcode != -signal.SIGKILL:
            raise RuntimeError(f"Victim exit: {child.exitcode}")
        self.pipes.pop(rank).close()
        self.record("exited", rank=rank, status=child.exitcode)

    def run(self, dies):
        ctx = mp.get_context("spawn")
        for rank, die in enumerate(dies):
            # This harness runs in Linux containers; Windows stubs give
            # PipeConnection instead of the POSIX Connection type.
            parent, endpoint = cast(tuple[Connection, Connection], ctx.Pipe())
            proc = ctx.Process(
                target=worker, args=(rank, die, self.case, self.path, endpoint)
            )
            proc.start()
            endpoint.close()
            self.children[rank], self.pipes[rank] = proc, parent
        ready = self.call("ready", timeout=STARTUP_S)
        epochs = {data["epoch"] for data in ready.values()}
        if len(epochs) != 1 or 0 in epochs:
            raise RuntimeError("Initial epoch mismatch")
        self.result["epoch"] = epochs.pop()
        self.call("prime", A)
        p1 = self.case.startswith("p1-")
        scenario = self.case.removesuffix("-h2d")
        inflight = self.case in ("p0-published", "p0-before-cs")
        victim = 0 if self.case == "p0-a0" else 1
        sources = A if p1 else (1 - victim,)
        spans = {}
        if self.case == "p0-published":
            self.call("hold", F)
        else:
            self.call("idle", F)
        if inflight:
            self.call("publish", (victim,))
            if self.case == "p0-before-cs":
                self.call("hold", F)
        elif scenario != "p1-idle":
            self.call("load", sources)
            spans["baseline"] = self.observe(sources, BASELINE_S)

        if p1:
            candidate = self.call("build")
            self.result["candidate"] = candidate
            if self.case != "p1-fail":
                new = {item["epoch"] for item in candidate.values()}
                if len(new) != 1 or new & {0, self.result["epoch"]}:
                    raise RuntimeError("Candidate epoch mismatch")
            if self.case.endswith("-h2d"):
                # Keep the readback and cancellation test outside build timings.
                if scenario == "p1-idle":
                    self.call("idle", F)
                self.result["cancel_check"] = self.call("check_candidate")
            if scenario == "p1-idle":
                self.call("idle", F)
                self.call("load", sources)
            else:
                stages = [item["phases"] for item in candidate.values()]
                spans["build"] = (
                    min(t["rendezvous"] for t in stages),
                    max(max(t.values()) for t in stages),
                )
                if scenario == "p1-busy":
                    # Progress during TCPStore waits alone is insufficient.
                    spans["construct"] = (
                        min(t["plan"] for t in stages),
                        max(t["session"] for t in stages),
                    )
        elif self.case != "p0-control":
            self.kill_victim(victim)
            if inflight:
                self.call("release", F)
                self.call("load", sources)

        spans["after"] = self.observe(sources, BASELINE_S if p1 else OBSERVE_S)
        completed = self.call("stop", sources)
        receivers = self.call("stop", F)
        expected = sum(r["completed"] for r in completed.values()) + int(inflight)
        for rank, reply in receivers.items():
            if reply["measured"] != expected:
                raise RuntimeError(f"F rank {rank}: {reply}, expected {expected}")
        self.result["spans"] = spans
        self.call("drained")
        self.call("close")
        for rank in self.pipes:
            child = self.children[rank]
            child.join(COMMAND_S)
            if child.exitcode != 0:
                raise RuntimeError(f"Unclean rank {rank} exit: {child.exitcode}")
        metrics: dict[int, dict] = {}
        self.result["metrics"] = metrics
        for rank in sources:
            times = json.loads((self.path / f"times-{rank}.json").read_text())
            metrics[rank] = {key: stats(times, *span) for key, span in spans.items()}
            if len(times) < 2 or len(times) != completed[rank]["completed"]:
                raise RuntimeError("Missing completion evidence")
            gaps = [b - a for a, b in pairwise(times)]
            metrics[rank]["max_gap_ms"] = max(gaps) / 1e6
            if scenario == "p1-busy":
                marks = candidate[rank]["phases"]
                # A gap spanning the whole call has no completion inside it.
                start, end = marks["pg"], marks["comm"]
                metrics[rank]["comm_ms"] = (end - start) / 1e6
                metrics[rank]["max_gap_overlapping_comm_ms"] = max(
                    (
                        (b - a) / 1e6
                        for a, b in pairwise(times)
                        if a < end and b > start
                    ),
                    default=None,
                )
                phases = sorted(marks, key=marks.get)
                metrics[rank]["local_phases"] = {
                    right: stats(times, marks[left], marks[right])
                    for left, right in pairwise(phases)
                    if marks[left] < marks[right]
                }
            if max(gaps) > MAX_GAP_S * NS or any(
                metrics[rank][key]["count"] == 0 for key in spans
            ):
                raise RuntimeError(f"A{rank}: incomplete overlap or stalled traffic")
        self.result["passed"] = True

    def finish(self):
        live = [p for p in self.children.values() if p.is_alive()]
        for child in live:
            if sys.platform == "linux" and child.pid is not None:
                with suppress(ProcessLookupError):
                    os.kill(child.pid, signal.SIGUSR1)
        for child in live:
            child.kill()
        for child in live:
            child.join(COMMAND_S)
        self.result["exits"] = {r: p.exitcode for r, p in self.children.items()}
        (self.path / "summary.json").write_text(json.dumps(self.result, indent=2))
        print(json.dumps(self.result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    args = parser.parse_args()
    dies = os.environ["AFD_E2E_DEVICES"].split(",")
    if len(dies) != len(ALL) or len(set(dies)) != len(ALL):
        parser.error("Expected four distinct devices in AFD_E2E_DEVICES")
    experiment = Experiment(args.case, Path("/results"))
    try:
        experiment.run(dies)
    except BaseException as exc:
        experiment.result["error"] = repr(exc)
        raise
    finally:
        experiment.finish()


if __name__ == "__main__":
    main()
