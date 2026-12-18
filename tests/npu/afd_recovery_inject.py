# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Loaded as sitecustomize only in the selected A3 service's process tree."""

import json
import os
import signal
import sys
import time
from pathlib import Path


def install(event: str, selected_rank: int | None) -> None:
    def inject(name: str, args: tuple) -> None:
        if name != event:
            return
        if sys.platform != "linux":
            raise RuntimeError("A3 injection requires the Linux test container")
        change, rank, deadline = args
        if selected_rank is not None and rank != selected_rank:
            return
        reached = time.monotonic()
        if reached >= deadline:
            raise TimeoutError(f"Missed injection boundary: {event}")
        if event == "afd.worker.cancel":
            # Hold the accepted command, not the API thread or the whole process.
            time.sleep(max(0, deadline - time.monotonic()))
        record = {
            "change_id": change,
            "event": event,
            "rank": rank,
            "pid": os.getpid(),
            "pgid": os.getpgrp(),
            "reached": reached,
            "deadline": deadline,
            "observed": time.monotonic(),
        }
        path = Path("/results") / f"hit-{rank}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record) + "\n")
        temporary.replace(path)
        if event == "afd.cam.candidate":
            # Both F1 workers must be inside their new group before the driver
            # kills the private process group. Neither may publish candidate.
            os.kill(os.getpid(), signal.SIGSTOP)
            raise RuntimeError("Stopped replacement unexpectedly resumed")
        if event != "afd.worker.cancel":
            raise RuntimeError(f"A3 injected failure: {event}")

    sys.addaudithook(inject)


if __name__ == "sitecustomize":
    install(*json.loads(os.environ["AFD_A3_INJECTION"]))
