# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-side gates and evidence for one in-flight A3 TP2 recovery."""

from __future__ import annotations

import json
import os
import re
import select
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

CASE = "stream-skew-F1"
GATE_TIMEOUT = 45
POLL_SECONDS = 0.01
PROFILER_TIMEOUT = 120
# CANN 9.3 also emits a bare "> " on its own line in a PTY.
PROMPT = re.compile(
    rb"(?:\(msprof\)|msprof\s*[>:]|(?:^|[\r\n])[ \t]*>)\s*$", re.IGNORECASE
)


def _record(
    folder: Path, rank: int, stage: str, change: str, pid: int | None = None
) -> dict:
    path = folder / f"{rank}-{stage}.json"
    row = json.loads(path.read_text())
    if (row["rank"], row["stage"], row["change_id"]) != (rank, stage, change) or (
        pid is not None and row["pid"] != pid
    ):
        raise RuntimeError(f"Unexpected skew evidence: {path}")
    return row


def wait_for_skew(folder: Path, change: str, bound: list[dict]) -> None:
    """Reject a missed or mismatched gate before the driver sends SIGKILL."""
    deadline = time.monotonic() + GATE_TIMEOUT
    required = (folder / "0-pending.json", folder / "1-before_gather.json")
    while not all(path.is_file() for path in required):
        if time.monotonic() >= deadline:
            raise TimeoutError("No matching TP2 skew before F1 injection")
        time.sleep(POLL_SECONDS)
    requests, signatures = [], []
    for rank in (0, 1):
        worker = bound[rank]
        if worker["cam_rank"] != rank or worker["tp_rank"] != rank:
            raise RuntimeError("Unexpected A0 TP mapping")
        step = _record(folder, rank, "execute", change, worker["pid"])
        if step["epoch"] != worker["epoch"]:
            raise RuntimeError("Decode belongs to another CAM session")
        requests.append(step["request"])
        call = _record(folder, rank, "before_gather", change, worker["pid"])
        signatures.append((call["shape"], call["dtype"], call["dim"]))
    _record(folder, 0, "pending", change, bound[0]["pid"])
    if (
        requests[0] != requests[1]
        or signatures[0] != signatures[1]
        or signatures[0][2] != 0
        or (folder / "1-submit.json").exists()
    ):
        raise RuntimeError("Expected the same decode with only TP0 submitted")


def verify_skew(path: Path, change: str, before: dict, profiled: bool) -> None:
    folder = path.parent / "skew"
    bound = json.loads((path.parent / "00-cold/tp.json").read_text())
    stopped = json.loads((path / "stopped.json").read_text())["groups"]["F1"]
    stages = [
        "execute",
        "before_gather",
        "submit",
        "submitted",
        "forward_done",
        "sample",
        "sample_done",
        "synced",
    ]
    records = []
    for rank in (0, 1):
        pid = bound[rank]["pid"]
        names = [*stages, "cancel_begin", "cancel_issued"]
        if rank == 0:
            names.extend(("pending", "pending_after_cancel"))
        rows = {s: _record(folder, rank, s, change, pid) for s in names}
        if len({rows[s]["tid"] for s in stages}) != 1:
            raise RuntimeError("Original execution thread did not finish the decode")
        if (
            rows["cancel_begin"]["tid"] != rows["cancel_issued"]["tid"]
            or rows["cancel_issued"]["tid"] == rows["submit"]["tid"]
        ):
            raise RuntimeError("Cancel must use the independent control thread")
        if any(
            rows[a]["ns"] >= rows[b]["ns"]
            for a, b in zip(stages[:-1], stages[1:], strict=True)
        ):
            raise RuntimeError(f"Invalid native TP{rank} execution order")
        records.append(rows)

    fast, slow = records
    if not (
        fast["submitted"]["ns"] < fast["pending"]["ns"]
        and max(fast["pending"]["ns"], slow["before_gather"]["ns"]) < stopped["sent_ns"]
        and stopped["sent_ns"] < stopped["empty_ns"]
        and all(
            stopped["empty_ns"]
            < x["cancel_begin"]["ns"]
            < x["cancel_issued"]["ns"]
            < fast["pending_after_cancel"]["ns"]
            for x in records
        )
        and fast["pending_after_cancel"]["ns"] < slow["submit"]["ns"]
        and fast["pending_after_cancel"]["ns"] < fast["forward_done"]["ns"]
        and fast["submitted"]["shape"] == slow["submitted"]["shape"]
    ):
        raise RuntimeError("AllGather did not straddle the F1 fault and both Cancels")

    candidates = []
    for rank in range(6):
        slot = ("A0", "A1", "F0")[rank // 2]
        pid = bound[rank]["pid"] if rank < 4 else None
        row = _record(folder, rank, "candidate", change, pid)
        if row["slot"] != slot or row["pid"] not in before[slot]["workers"]:
            raise RuntimeError(f"Unexpected candidate Worker: {row}")
        candidates.append(row)
    if len({x["pid"] for x in candidates}) != len(candidates):
        raise RuntimeError("Expected one candidate per surviving Worker")
    if max(x["synced"]["ns"] for x in records) >= min(x["ns"] for x in candidates):
        raise RuntimeError("Candidate before TP2 device sync")
    evidence = dict(
        change_id=change,
        old_epoch=bound[0]["epoch"],
        fault=stopped,
        ranks=records,
        candidates=candidates,
        execution="passed",
        device_timeline="needs_review" if profiled else "not_collected",
    )
    (path / "skew.json").write_text(json.dumps(evidence, indent=2) + "\n")


def _prompt(fd: int, log, command: str = "") -> None:
    if command:
        os.write(fd, (command + "\n").encode())
    deadline = time.monotonic() + PROFILER_TIMEOUT
    output = b""
    while not PROMPT.search(output):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            raise TimeoutError(f"msprof did not acknowledge {command or 'attach'}")
        chunk = os.read(fd, 4096)
        if not chunk:
            raise RuntimeError("msprof closed its terminal")
        log.write(chunk)
        output += chunk
    if re.search(rb"\b(?:error|failed|failure|invalid)\b", output, re.IGNORECASE):
        raise RuntimeError(f"msprof rejected {command or 'attach'}: {output[-512:]!r}")


def _open_terminal() -> tuple[int, int]:
    if sys.platform == "linux":
        return os.openpty()
    raise RuntimeError("Dynamic msprof requires the Linux A3 image")


@contextmanager
def _profile_worker(folder: Path, pid: int, *, victim: bool):
    """Attach in the container PID namespace. Never signal the target worker."""
    folder.mkdir()
    with ExitStack() as stack:
        log = stack.enter_context((folder / "attach.log").open("wb", buffering=0))
        master, slave = _open_terminal()
        stack.callback(os.close, master)
        try:
            proc = subprocess.Popen(
                ["msprof", "--dynamic=on", f"--pid={pid}", f"--output={folder}"],
                stdin=slave,
                stdout=slave,
                stderr=slave,
            )
        finally:
            os.close(slave)
        try:
            _prompt(master, log)
            _prompt(master, log, "start")
            try:
                yield
            finally:
                # The killed F1 process cannot acknowledge stop or flush its
                # tail. Preserve any partial trace without masking survivor errors.
                if victim and not Path(f"/proc/{pid}").exists():
                    log.write(b"\nF1 exited; trace may be incomplete\n")
                else:
                    _prompt(master, log, "stop")
                    os.write(master, b"quit\n")
                    if proc.wait(timeout=PROFILER_TIMEOUT):
                        raise RuntimeError(f"msprof failed for PID {pid}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if not victim and not any(
        p.is_file() and p.stat().st_size for p in folder.glob("PROF_*/**/*")
    ):
        raise RuntimeError(f"Missing CANN profile for PID {pid}")


@contextmanager
def profile_workers(path: Path, before: dict, *, include_f1: bool):
    with ExitStack() as profiles:
        names = ("A0", "A1", "F0", "F1") if include_f1 else ("A0", "A1", "F0")
        for name in names:
            for pid in before[name]["workers"]:
                profiles.enter_context(
                    _profile_worker(path / f"{name}-{pid}", pid, victim=name == "F1")
                )
        yield
