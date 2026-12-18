# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Probe TP2 reuse after Eager AsyncPush cancellation in one fresh A3 container."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING or __package__:
    from .afd_async_common import MIB, HarnessConfig, NativeHarness, validate_config
    from .afd_recovery_a3 import CANN_ENV, RESULTS, config_environment, save
else:
    from afd_async_common import MIB, HarnessConfig, NativeHarness, validate_config
    from afd_recovery_a3 import CANN_ENV, RESULTS, config_environment, save

CASES = ("cam", "matched", "event", "asymmetric")
TP_RANKS = (0, 1)
PROBE_ROUNDS = 8
SCRIPT = Path(__file__).resolve()
MOUNT = f"/opt/afd-plugin/tests/npu/{SCRIPT.name}"
CLEANUP_TIMEOUT = 30


def trace(stage: str, **fields) -> None:
    rank = int(os.environ["RANK"])
    entry = dict(rank=rank, pid=os.getpid(), ns=time.monotonic_ns(), stage=stage)
    with (RESULTS / f"rank-{rank}.jsonl").open("a") as log:
        print(json.dumps({**entry, **fields}), file=log)


def tp_identity(h: NativeHarness, group) -> dict:
    backend = group._get_backend(h.device)
    name = backend.get_hccl_comm_name(h.rank, init_comm=False)
    if not name or name == h.group_name:
        raise RuntimeError("missing or shared TP communicator name")
    return {
        "pid": os.getpid(),
        "group": id(group),
        "comm": name,
        # Query only after warmup and a non-creating communicator lookup.
        "comm_handle": backend.get_hccl_comm(h.rank),
        "coll_stream_id": backend.get_coll_stream_id(h.device),
        "execution_handle": h.torch.npu.current_stream().npu_stream,
    }


def check_tp(h: NativeHarness, group, step: int) -> None:
    # Distinct values across ranks and steps detect stale or reordered results.
    torch = h.torch
    values = [step * len(TP_RANKS) + rank + 1 for rank in TP_RANKS]
    local = torch.full((32,), values[h.rank], device=h.device, dtype=torch.float32)
    reduced = local.clone()
    gathered = [torch.empty_like(local) for _ in TP_RANKS]
    trace("all_reduce", step=step)
    h.dist.all_reduce(reduced, group=group)
    trace("all_gather", step=step)
    h.dist.all_gather(gathered, local, group=group)
    torch.npu.synchronize()
    for tensor, expected in zip(
        [reduced, *gathered], [sum(values), *values], strict=True
    ):
        if not (tensor.cpu() == expected).all().item():
            raise AssertionError(f"TP step {step}: expected {expected}, got {tensor}")
    trace("checked", step=step, reduced=sum(values), gathered=values)


def interrupt(h: NativeHarness, group, control, case: str, payload_mb: int) -> dict:
    from afd_plugin.v1.worker.npu.recovery_streams import abort_recovery_streams

    torch = h.torch
    stream = torch.npu.current_stream()
    receive = case in ("cam", "event") or (case == "asymmetric" and h.rank == 1)
    collective = case in ("matched", "event") or (case == "asymmetric" and h.rank == 0)
    # Allocate before the unmatched receive; never allocate the collective input
    # or perform a host read behind a blocked device operation.
    if collective:
        data = torch.full(
            (payload_mb * MIB // 4,), h.rank + 1, device=h.device, dtype=torch.float32
        )
    torch.npu.synchronize()
    h.dist.barrier(group=control)
    marker = work = output = None
    if receive:
        # Replay exactly the checked receive, with no corresponding FFN send.
        name, arguments = h._last_receive
        if name != "combine_recv":
            raise RuntimeError(f"unexpected A operation {name}")
        marker = torch.npu.Event()
        trace("launch_combine")
        output = h.operations[name](*arguments)
        marker.record()
    if collective:
        trace("submit_tp")
        work = h.dist.all_reduce(data, group=group, async_op=True)
        trace("tp_submitted")
        # Mirror a synchronous collective's dependency on the execution stream.
        work.wait()
    trace("armed", receive=receive, collective=collective)
    h.dist.barrier(group=control)
    pending = {
        "combine": not marker.query() if marker is not None else None,
        "tp": not work.is_completed() if work is not None else None,
        "execution": not stream.query(),
    }
    trace("cancel_begin", pending=pending)
    h.session.stop_submitting()
    cancel = h.session.issue_cancel_copy()
    aborted = abort_recovery_streams([stream], cancel)
    trace("device_sync_begin", pending=pending, aborted=sorted(aborted))
    torch.npu.synchronize()
    if not stream.query() or not cancel.query():
        raise RuntimeError("stream still busy after device synchronization")
    if work is not None:
        if not work.is_completed():
            raise RuntimeError("old TP work still pending; refusing to submit probes")
        # HCCL also reports is_completed() on exceptions.
        if not work.is_success():
            raise RuntimeError("old TP work failed")
    # Keep all buffers alive until the fence. An aborted marker need not fire.
    del output
    hit = False not in pending.values() and stream.npu_stream in aborted
    trace("drained", hit=hit)
    return {"rank": h.rank, "pending": pending, "aborted": sorted(aborted), "hit": hit}


def worker(config: HarnessConfig, args: argparse.Namespace) -> None:
    trace("init", case=args.case)
    with NativeHarness(config) as h:
        trace("environment", environment=h.environment())
        timeout = timedelta(seconds=config.timeout_seconds)
        control = h.dist.new_group(
            ranks=list(TP_RANKS), backend="gloo", timeout=timeout
        )
        group = h.dist.new_group(
            ranks=list(TP_RANKS),
            backend="hccl",
            timeout=timeout,
        )
        baseline = h.gather_reports(h.run_round(0, validate=True))
        if any(item["failures"] for item in baseline):
            raise AssertionError(f"CAM baseline failed: {baseline}")
        trace("cam_checked")
        local: dict = {"rank": h.rank}
        if h.rank in TP_RANKS:
            with h.torch.npu.stream(h.torch.npu.Stream(device=h.device)):
                check_tp(h, group, 0)
                before = tp_identity(h, group)
                trace("tp_ready", identity=before)
                local = interrupt(h, group, control, args.case, args.payload_mb)
                if tp_identity(h, group) != before:
                    raise AssertionError("TP identity changed before reuse")
                # No new TP operation until *both* devices have drained.
                h.dist.barrier(group=control)
                for step in range(1, PROBE_ROUNDS + 1):
                    check_tp(h, group, step)
                after = tp_identity(h, group)
                if before != after:
                    raise AssertionError(f"TP identity changed: {before} -> {after}")
                local.update(before=before, after=after, rounds=PROBE_ROUNDS)
        reports = h.gather_reports(local)
        if h.rank in TP_RANKS:
            h.dist.destroy_process_group(group)
            h.dist.destroy_process_group(control)
        h.dist.barrier(group=h.control_group)
    trace("finished")
    if h.rank == 0:
        save(RESULTS / "evidence.json", {"baseline": baseline, "ranks": reports})


def docker_command(args: argparse.Namespace, name: str, image: str) -> list[str]:
    cmd = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--pull=never",
        "--name",
        name,
        "--privileged",
        "--network",
        "bridge",
        "--shm-size=16g",
    ]
    for device in [
        *(f"davinci{i}" for i in args.devices),
        "davinci_manager",
        "devmm_svm",
        "hisi_hdc",
    ]:
        cmd += ["--device", f"/dev/{device}"]
    for path in (
        "/usr/local/dcmi",
        "/usr/local/Ascend/driver",
        "/etc/ascend_install.info",
    ):
        cmd += ["-v", f"{path}:{path}:ro"]
    smi = shutil.which("npu-smi") or "/usr/local/bin/npu-smi"
    return cmd + [
        "-v",
        f"{smi}:/usr/local/bin/npu-smi:ro",
        "-v",
        f"{SCRIPT}:{MOUNT}:ro",
        "-v",
        f"{args.out.resolve()}:{RESULTS.as_posix()}",
        "--entrypoint",
        "/bin/bash",
        image,
        "-c",
        CANN_ENV + f'exec python -u {MOUNT} inside "$@"',
        "afd-tp",
        "--devices",
        ",".join(map(str, args.devices)),
        "--case",
        args.case,
        "--payload-mb",
        str(args.payload_mb),
        "--timeout",
        str(args.timeout),
    ]


def run(args: argparse.Namespace) -> int:
    image, revision = args.image_record.read_text().split()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image) or not re.fullmatch(
        r"[0-9a-f]{40}", revision
    ):
        raise ValueError("expected the image.txt from AFD_RECOVERY_A3.md section 6.4")
    name = "afd-tp-" + uuid4().hex
    cmd = docker_command(args, name, image)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return 0
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "docker.txt").write_text(shlex.join(cmd) + "\n")
    report = {
        "case": args.case,
        "devices": args.devices,
        "timeout": args.timeout,
        "payload_mb": args.payload_mb,
        "image": image,
        "revision": revision,
        "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "container": name,
        "status": "failed",
    }
    try:
        with (out / "torchrun.log").open("w") as log:
            result = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout
            )
        report["exit_code"] = result.returncode
        if result.returncode == 0:
            evidence = json.loads((out / "evidence.json").read_text())
            hits = [evidence["ranks"][rank]["hit"] for rank in TP_RANKS]
            report["status"] = "passed" if all(hits) else "inconclusive"
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        report["status"] = (
            "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
        )
        # The Docker client exiting does not guarantee the workers exited.
        with (out / "cleanup.log").open("w") as log:
            report["cleanup_exit_code"] = subprocess.run(
                ["docker", "rm", "-f", name],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=CLEANUP_TIMEOUT,
            ).returncode
    finally:
        save(out / "summary.json", report)
        print(f"{args.case}: {report['status']} ({out})", flush=True)
    return 0 if report["status"] == "passed" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "inside", "worker"))
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument(
        "--timeout", type=int, default=240, help="Container deadline (s)"
    )
    parser.add_argument(
        "--payload-mb", type=int, default=256, help="FP32 AllReduce MiB"
    )
    parser.add_argument("--image-record", type=Path, help="Section 6.4 image.txt")
    parser.add_argument("--out", type=Path, help="New per-case directory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+(,[0-9]+){3}", args.devices):
        parser.error("provide four comma-separated DIE indices")
    args.devices = tuple(map(int, args.devices.split(",")))
    if (
        len(set(args.devices)) != 4
        or args.timeout <= 0
        or not 1 <= args.payload_mb <= 1024
    ):
        parser.error("use distinct DIEs, a positive timeout and a 1..1024 MiB payload")
    config = HarnessConfig(
        dtype="bf16",
        dynamic_quant=1,
        cancel_receives=True,
        timeout_seconds=args.timeout + CLEANUP_TIMEOUT,
    )
    validate_config(config)
    if args.action == "run":
        if not args.image_record or not args.out:
            parser.error("run requires --image-record and --out")
        return run(args)
    if args.dry_run:
        parser.error("--dry-run is only valid for run")
    if args.action == "inside":
        config_environment("eth0", args.devices)
        os.environ["HCCL_BLOCKING_WAIT"] = "0"
        os.execvp(
            "torchrun",
            [
                "torchrun",
                "--standalone",
                f"--nproc-per-node={config.world_size}",
                MOUNT,
                "worker",
                *sys.argv[2:],
            ],
        )
    worker(config, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
