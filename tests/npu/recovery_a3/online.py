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
    "p2-idle",
    "p2-busy",
    "p2-a1",
    "p2-f1",
    "p6-pull-idle",
    "p6-pull-busy",
    "p7-pull-switch",
    "p7-pull-a1",
    "p8-pull-published",
)
STARTUP_S = 180
COMMAND_S = 30
SWITCH_S = 60
BASELINE_S = 5
OBSERVE_S = 120
MAX_GAP_S = 5
NS = 1_000_000_000


def worker(
    rank: int,
    die: str,
    case: str,
    path: Path,
    pipe: Connection,
    replacement: str | None,
):
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = die
    suffix = "-replacement" if replacement else ""
    with (path / f"rank-{rank}{suffix}.log").open("w") as log:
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

    run(rank, case, path, pipe, replacement)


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
        self.round_deadline: float | None = None
        self.result = dict(case=case, change_id=self.change, passed=False)

    def record(self, stage: str, **fields):
        event = dict(ns=time.monotonic_ns(), stage=stage, **fields)
        with (self.path / "events.jsonl").open("a") as out:
            print(json.dumps(event), file=out)
        print(event, flush=True)
        return event["ns"]

    def call(self, action: str, ranks=None, *, timeout=COMMAND_S) -> dict:
        deadline = time.monotonic() + timeout
        if self.round_deadline is not None:
            deadline = self.round_deadline
            if deadline <= time.monotonic():
                raise TimeoutError(f"Switch deadline expired before {action}")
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
        child.join(
            COMMAND_S
            if self.round_deadline is None
            else max(0, self.round_deadline - time.monotonic())
        )
        if child.exitcode != -signal.SIGKILL:
            raise RuntimeError(f"Victim exit: {child.exitcode}")
        self.pipes.pop(rank).close()
        self.record("exited", rank=rank, status=child.exitcode)

    def launch(self, rank: int, die: str, replacement: str | None = None):
        ctx = mp.get_context("spawn")
        # This harness runs in Linux containers; Windows stubs give
        # PipeConnection instead of the POSIX Connection type.
        parent, endpoint = cast(tuple[Connection, Connection], ctx.Pipe())
        proc = ctx.Process(
            target=worker, args=(rank, die, self.case, self.path, endpoint, replacement)
        )
        proc.start()
        endpoint.close()
        self.children[rank], self.pipes[rank] = proc, parent

    def run(self, dies):
        for rank, die in enumerate(dies):
            self.launch(rank, die)
        ready = self.call("ready", timeout=STARTUP_S)
        epochs = {data["epoch"] for data in ready.values()}
        if len(epochs) != 1 or 0 in epochs:
            raise RuntimeError("Initial epoch mismatch")
        self.result["epoch"] = epochs.pop()
        self.call("prime", A)
        if self.case.startswith(("p2-", "p7-pull-", "p8-pull-")):
            self.switch(dies, ready)
            return
        # Repeat the P1 construction-only protocol with the native Pull transport.
        pull = self.case.startswith("p6-pull-")
        scenario = self.case.removesuffix("-h2d").replace("p6-pull-", "p1-")
        p1 = scenario.startswith("p1-")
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
            if self.case.endswith("-h2d") or pull:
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
        completed = self.stop(sources, int(inflight))
        self.result["spans"] = spans
        self.finish_metrics(sources, spans, completed, candidate if p1 else {})

    def switch(self, dies, ready):
        published = self.case == "p8-pull-published"
        self.call("hold" if published else "idle", F)
        victim = {
            "p2-a1": A[1],
            "p7-pull-a1": A[1],
            "p8-pull-published": A[1],
            "p2-f1": F[1],
        }.get(self.case)
        live = tuple(rank for rank in A if rank != victim)
        sources = live if self.case not in ("p2-idle", "p2-f1") else ()
        baseline = None
        if published:
            # Both receivers are between fused launches. Prove completion of
            # A1's orphaned publication before any healthy source can race it.
            self.call("publish", (A[1],))
        elif sources:
            self.call("load", sources)
            baseline = self.observe(sources, BASELINE_S)
            self.result["baseline"] = baseline

        self.round_deadline = time.monotonic() + SWITCH_S
        start = self.record("round_begin")
        restart = start
        if victim is not None:
            self.kill_victim(victim)
            if published:
                self.result["orphan"] = self.call("release", F)
                self.call("load", sources)
                baseline = self.observe(sources, BASELINE_S)
                self.result["post_orphan"] = baseline
            restart = time.monotonic_ns()
        # Missing experts cannot serve. Fence the survivors before bringing
        # back the failed F; for A loss the old data plane stays live.
        paused = victim in F
        if paused:
            pause = start
            frozen = self.freeze(live, tuple(r for r in F if r != victim))
        if victim is not None:
            self.launch(victim, dies[victim], self.change)
            replacement = self.call("ready", (victim,))[victim]
            if replacement["epoch"] or replacement["pid"] == ready[victim]["pid"]:
                raise RuntimeError("Expected fresh process without an active CAM group")
            self.result["replaced"] = dict(
                rank=victim, old=ready[victim]["pid"], new=replacement["pid"]
            )
            ready[victim] = replacement
        prepared = self.call("prepare")
        self.result["candidate"] = prepared
        epochs = {item["epoch"] for item in prepared.values()}
        if len(epochs) != 1 or epochs & {0, self.result["epoch"]}:
            raise RuntimeError("Missing, reused or inconsistent candidate epoch")
        target = epochs.pop()
        if not paused:
            if not sources:
                self.call("idle", F)
            pause = self.record("pause_begin")
            frozen = self.freeze(live, F)

        switched = self.call("activate")
        if any(
            item["epoch"] != target or item["pid"] != ready[r]["pid"]
            for r, item in switched.items()
        ):
            raise RuntimeError("Switch did not preserve target membership")
        resume = self.record("resume")
        self.call("load", A)
        self.round_deadline = None
        self.result.update(
            switched=switched,
            pause_ms=(resume - pause) / 1e6,
            round_ms=(resume - start) / 1e6,
            frozen=frozen,
        )
        after = self.observe(A, BASELINE_S)
        completed = self.stop(A)
        metrics: dict[int, dict] = {}
        self.result["metrics"] = metrics
        for rank in A:
            times = json.loads((self.path / f"times-{rank}.json").read_text())
            split = frozen[rank]["completed"] if rank in live else 0
            old, new = times[:split], times[split:]
            if (
                len(new) != completed[rank]["completed"]
                or len(new) < 2
                or new[0] < resume
            ):
                raise RuntimeError("Missing post-switch traffic")
            entry: dict = {
                "after": stats(new, *after),
                "resume_to_first_ms": (new[0] - resume) / 1e6,
            }
            metrics[rank] = entry
            if rank in sources:
                assert baseline is not None
                phases = prepared[rank]["phases"]
                begin, end = phases["begin"], phases["confirmed"]
                if not old or old[-1] >= switched[rank]["installed"]:
                    raise RuntimeError("Old completion outside the old session")
                entry.update(
                    baseline=stats(old, *baseline),
                    prepare=stats(old, begin, end),
                    construct=stats(old, phases["pg"], end),
                    cutover_gap_ms=(new[0] - old[-1]) / 1e6,
                )
                if victim is not None:
                    entry["restart"] = stats(old, restart, begin)
                    if not entry["restart"]["count"]:
                        raise RuntimeError("Stalled during replacement startup")
                if not entry["construct"]["count"] or not entry["baseline"]["count"]:
                    raise RuntimeError("Missing overlap with candidate preparation")
                if published:
                    entry["post_orphan"] = entry.pop("baseline")
                self.comm_metrics(entry, old, phases)
            if not entry["after"]["count"] or any(
                b - a > MAX_GAP_S * NS for seq in (old, new) for a, b in pairwise(seq)
            ):
                raise RuntimeError(f"A{rank} stalled outside cutover")
        self.result["passed"] = True

    def freeze(self, attention, ffn):
        senders = self.call("freeze", attention)
        receivers = self.call("freeze", ffn)
        expected = sum(item["completed"] for item in senders.values())
        if self.case == "p8-pull-published":
            expected += 1
        if any(item["measured"] != expected for item in receivers.values()):
            raise RuntimeError("Old FFN transaction count mismatch")
        return {**senders, **receivers}

    def stop(self, sources, extra=0):
        completed = self.call("stop", sources)
        receivers = self.call("stop", F)
        expected = sum(r["completed"] for r in completed.values()) + extra
        for rank, reply in receivers.items():
            if reply["measured"] != expected:
                raise RuntimeError(f"F rank {rank}: {reply}, expected {expected}")
        self.call("drained")
        self.call("close")
        for rank in self.pipes:
            child = self.children[rank]
            child.join(COMMAND_S)
            if child.exitcode != 0:
                raise RuntimeError(f"Unclean rank {rank} exit: {child.exitcode}")
        return completed

    def finish_metrics(self, sources, spans, completed, candidate):
        metrics: dict[int, dict] = {}
        self.result["metrics"] = metrics
        for rank in sources:
            times = json.loads((self.path / f"times-{rank}.json").read_text())
            metrics[rank] = {key: stats(times, *span) for key, span in spans.items()}
            if len(times) < 2 or len(times) != completed[rank]["completed"]:
                raise RuntimeError("Missing completion evidence")
            gaps = [b - a for a, b in pairwise(times)]
            metrics[rank]["max_gap_ms"] = max(gaps) / 1e6
            if self.case.removesuffix("-h2d") in ("p1-busy", "p6-pull-busy"):
                marks = candidate[rank]["phases"]
                self.comm_metrics(metrics[rank], times, marks)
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

    @staticmethod
    def comm_metrics(metrics, times, marks):
        start, end = marks["pg"], marks["comm"]
        metrics["comm_ms"] = (end - start) / 1e6
        metrics["comm_completions"] = stats(times, start, end)["count"]
        metrics["max_gap_overlapping_comm_ms"] = max(
            ((b - a) / 1e6 for a, b in pairwise(times) if a < end and b > start),
            default=None,
        )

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
