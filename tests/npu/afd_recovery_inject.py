# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Loaded as sitecustomize only in the selected A3 service's process tree."""

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path


def record_tp(phase, change, worker) -> int:
    # sitecustomize also runs in the CLI and spawn helper. Only import the
    # runtime inside an initialized TP Worker, never during Python startup.
    from vllm.distributed.parallel_state import get_tp_group

    if sys.platform != "linux":
        raise RuntimeError("A3 TP evidence requires the Linux test container")
    tp = get_tp_group()
    rank = tp.rank_in_group
    runner = worker.model_runner
    group = tp.device_group
    backend = group._get_backend(worker.device)
    comm = backend.get_hccl_comm_name(rank, init_comm=False)
    if not comm or rank != worker.rank or tp.world_size != 2:
        raise RuntimeError("Expected the existing local TP2 communicator")
    addresses = [
        (name, param.data_ptr())
        for name, param in runner.model.named_parameters()
        if param.device.type == "npu" and param.numel()
    ]
    if not addresses:
        raise RuntimeError("No resident NPU model parameters")
    record = {
        "pid": os.getpid(),
        "pgid": os.getpgrp(),
        "tp_rank": rank,
        "cam_rank": runner.connector.world_rank,
        "epoch": runner.connector.graph_startup.session_epoch,
        "phase": phase,
        "change_id": change,
        "native": {
            "runner": id(runner),
            "model": id(runner.model),
            "group": id(group),
            "comm": comm,
            "handle": backend.get_hccl_comm(rank),
            "parameters": len(addresses),
            "addresses": hashlib.sha256(repr(addresses).encode()).hexdigest(),
        },
    }
    label = phase if phase == "bind" else f"{phase}-{change}"
    path = Path("/results") / f"tp-{os.getpgrp()}-{rank}-{label}.json"
    with path.open("x") as stream:
        json.dump(record, stream)
    return rank


def install(event: str | None, selected_rank: int | None) -> None:
    tp_rank = None

    def inject(name: str, args: tuple) -> None:
        nonlocal tp_rank
        if name == "afd.worker.tp":
            tp_rank = record_tp(*args)
            return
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
            # Both ranks share the same DP index. Check that the other rank
            # reached Prepare before TP0's held command expired.
            if tp_rank == 1:
                peer = Path("/results") / f"peer-{change}.json"
                peer.write_text(
                    json.dumps(
                        {
                            "pid": os.getpid(),
                            "pgid": os.getpgrp(),
                            "tp_rank": tp_rank,
                            "reached": reached,
                            "deadline": deadline,
                        }
                    )
                )
                return
            # Hold the accepted command, not the API thread or the whole process.
            time.sleep(max(0, deadline - time.monotonic()))
        record = {
            "change_id": change,
            "event": event,
            "rank": rank,
            "tp_rank": tp_rank,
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
    install(*json.loads(os.environ.get("AFD_A3_INJECTION", "[null, null]")))
