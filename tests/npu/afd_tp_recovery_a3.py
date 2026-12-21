# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Probe TP2 reuse and AsyncPush graph recovery in fresh A3 containers."""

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

ABORT_CASES = ("cam", "matched", "event", "asymmetric", "busy-matched")
DRAIN_CASES = ("cancel-cam", "cancel-matched", "cancel-event", "delayed", "gather")
PRODUCTION_CASES = (
    "push-ffn-tail",
    "push-single-expert",
    "push-attn-layers",
    "push-late-cs",
    "push-empty-cs",
    "push-send-race",
)
GRAPH_CASES = (
    *PRODUCTION_CASES,
    "graph-drain",
    "graph-binding",
    "graph-recapture",
    "graph-ffn-tail",
    "graph-attn-layers",
)
GRAPH_FILES = ("afd_graph_recovery_a3.py", "async_cam_runtime.py")
PEER_CASES = (
    "ds-target",
    "ds-source",
    "cs-target",
    "cs-source",
    "ds-empty-target",
    "ds-empty-source",
)
PEER_FILE = "afd_peer_loss_a3.py"
CASES = ABORT_CASES + DRAIN_CASES + GRAPH_CASES + PEER_CASES
TP_RANKS = (0, 1)
PROBE_ROUNDS = 8
GATHER_LENGTHS = (7, 7)
# Each F returns one BF16 row per source token: 32 MiB across both A ranks.
CS_RACE_LENGTHS = (4096, 4096)
CS_RACE_HIDDEN = 2048
CS_RACE_ROUNDS = 3
BF16_BYTES = 2
CS_RACE_BYTES = sum(CS_RACE_LENGTHS) * CS_RACE_HIDDEN * BF16_BYTES
DEFAULT_PAYLOAD_MB = 256
MAX_PAYLOAD_MB = 1024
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


def cancel_execution(h: NativeHarness, case: str, stream, work) -> tuple:
    from afd_plugin.v1.worker.npu.recovery_streams import abort_recovery_streams

    h.session.stop_submitting()
    start = time.monotonic_ns()
    cancel = h.session.issue_cancel_copy()
    issued = time.monotonic_ns()
    busy = not stream.query()
    queried = time.monotonic_ns()
    # T4 must catch a pending collective, not just a busy execution stream.
    tp_pending = not work.is_completed() if case == "busy-matched" else None
    before_abort = time.monotonic_ns()
    aborted = abort_recovery_streams([stream], cancel) if case in ABORT_CASES else set()
    end = time.monotonic_ns()
    timing = {
        "copy_enqueue_ns": issued - start,
        "stream_query_ns": queried - issued,
        "busy_after_copy": busy,
        "tp_pending_before_abort": tp_pending,
        "abort_helper_ns": end - before_abort if case in ABORT_CASES else None,
    }
    trace("cancel_issued", aborted=sorted(aborted), **timing)
    return cancel, aborted, timing


def match_delayed_peer(h: NativeHarness, group, control, marker, work, data):
    # TP0 must not wait for device completion before TP1 can submit its side.
    if h.rank == 0:
        if work.is_completed():
            raise RuntimeError("TP0 work completed without a matching peer")
        trace("waiting_for_peer")
    else:
        trace("wait_combine_exit")
        marker.synchronize()
        trace("combine_exited")
    # Both copies have been issued and TP1's Combine has exited. Only the
    # original execution path submits TP1's matching work, never a probe.
    h.dist.barrier(group=control)
    if h.rank == 1:
        trace("submit_delayed_tp")
        work = h.dist.all_reduce(data, group=group, async_op=True)
        trace("delayed_tp_submitted")
        work.wait()
    return work


def interrupt(h: NativeHarness, group, control, case: str, payload_mb: int) -> dict:
    torch = h.torch
    stream = torch.npu.current_stream()
    scenario = case.removeprefix("cancel-")
    staggered = scenario in ("asymmetric", "delayed")
    receive = scenario in ("cam", "event", "gather") or (staggered and h.rank == 1)
    reduce = scenario in ("matched", "busy-matched", "event") or (
        staggered and h.rank == 0
    )
    # Allocate before the unmatched receive; never allocate the collective input
    # or perform a host read behind a blocked device operation.
    data = gathered = None
    if reduce or case == "delayed":
        data = torch.full(
            (payload_mb * MIB // 4,), h.rank + 1, device=h.device, dtype=torch.float32
        )
    if case == "gather":
        # Non-SP restore gathers equal-size rank-local rows along dimension 0.
        gathered = torch.empty(
            (sum(h.config.lengths), h.config.hidden_size),
            device=h.device,
            dtype=h.dtype,
        )
        # Warm the precise BF16 path before blocking the stream. Leave distinct
        # nonzero rows in the destination so a skipped write cannot pass.
        sample = torch.full_like(gathered[: h.config.lengths[h.rank]], h.rank + 1)
        h.dist.all_gather_into_tensor(gathered, sample, group=group)
        for rank, rows in enumerate(gathered.cpu().chunk(len(TP_RANKS))):
            if not (rows == rank + 1).all().item():
                raise AssertionError("invalid baseline AllGather row order")
        trace("gather_ready", shape=list(gathered.shape))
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
    if reduce or case == "gather":
        trace("submit_tp", op="all_reduce" if reduce else "all_gather_into_tensor")
        if reduce:
            work = h.dist.all_reduce(data, group=group, async_op=True)
        else:
            if output is None:
                raise RuntimeError("AllGather requires a submitted Combine")
            work = h.dist.all_gather_into_tensor(
                gathered, output.contiguous(), group=group, async_op=True
            )
        trace("tp_submitted")
        # Mirror a synchronous collective's dependency on the execution stream.
        work.wait()
    trace("armed", receive=receive, collective=work is not None)
    h.dist.barrier(group=control)
    pending = {
        "combine": not marker.query() if marker is not None else None,
        "tp": not work.is_completed() if work is not None else None,
        "execution": not stream.query(),
    }
    trace("cancel_begin", pending=pending, abort_enabled=case in ABORT_CASES)
    cancel, aborted, timing = cancel_execution(h, case, stream, work)
    if case == "delayed":
        work = match_delayed_peer(h, group, control, marker, work, data)
    trace("device_sync_begin", pending=pending, aborted=sorted(aborted))
    start = time.monotonic_ns()
    torch.npu.synchronize()
    timing["device_sync_ns"] = time.monotonic_ns() - start
    trace("device_sync_end", device_sync_ns=timing["device_sync_ns"])
    if not stream.query() or not cancel.query():
        raise RuntimeError("stream still busy after device synchronization")
    if work is not None:
        if not work.is_completed():
            raise RuntimeError("old TP work still pending; refusing to submit probes")
        # HCCL also reports is_completed() on exceptions.
        if not work.is_success():
            raise RuntimeError("old TP work failed")
    hit = False not in pending.values()
    if case in DRAIN_CASES:
        # Unlike an aborted stream, a drained stream must execute its marker
        # and preserve the defined output of each submitted operation.
        if receive and (
            marker is None or not marker.query() or torch.count_nonzero(output).item()
        ):
            raise AssertionError("cancelled Combine did not finish with zero rows")
        if gathered is not None and torch.count_nonzero(gathered).item():
            raise AssertionError("AllGather did not restore the cancelled zero rows")
        if data is not None and not (data == sum(r + 1 for r in TP_RANKS)).all().item():
            raise AssertionError("old AllReduce produced incorrect values")
        trace(
            "old_outputs_checked",
            combine=receive,
            gather=gathered is not None,
            reduce=data is not None,
        )
    else:
        hit = hit and stream.npu_stream in aborted
        if case == "busy-matched":
            hit = (
                hit and timing["tp_pending_before_abort"] and timing["busy_after_copy"]
            )
    trace("drained", hit=hit)
    return {
        "rank": h.rank,
        "pending": pending,
        "aborted": sorted(aborted),
        "timing": timing,
        "hit": hit,
    }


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
        if h.rank in TP_RANKS or args.case in GRAPH_CASES:
            if args.case in ABORT_CASES:
                import acl

                if not callable(acl.rt.stream_abort):
                    raise RuntimeError("acl.rt.stream_abort is unavailable")
            with h.torch.npu.stream(h.torch.npu.Stream(device=h.device)):
                if h.rank in TP_RANKS:
                    check_tp(h, group, 0)
                    before = tp_identity(h, group)
                    trace("tp_ready", identity=before)
                if args.case in GRAPH_CASES:
                    from afd_graph_recovery_a3 import probe

                    with h.torch.inference_mode():
                        local = probe(
                            h, group, args.case, trace, race_rounds=CS_RACE_ROUNDS
                        )
                else:
                    local = interrupt(h, group, control, args.case, args.payload_mb)
                if h.rank in TP_RANKS:
                    local.update(verify_reuse(h, group, control, before))
        reports = h.gather_reports(local)
        if h.rank in TP_RANKS:
            h.dist.destroy_process_group(group)
            h.dist.destroy_process_group(control)
        h.dist.barrier(group=h.control_group)
    trace("finished")
    if h.rank == 0:
        save(RESULTS / "evidence.json", {"baseline": baseline, "ranks": reports})


def verify_reuse(h: NativeHarness, group, control, before: dict) -> dict:
    if tp_identity(h, group) != before:
        raise AssertionError("TP identity changed before reuse")
    # No new TP operation until *both* devices have drained.
    h.dist.barrier(group=control)
    for step in range(1, PROBE_ROUNDS + 1):
        check_tp(h, group, step)
    after = tp_identity(h, group)
    if before != after:
        raise AssertionError(f"TP identity changed: {before} -> {after}")
    return dict(before=before, after=after, rounds=PROBE_ROUNDS)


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
    if args.case in GRAPH_CASES or args.case in PEER_CASES:
        for filename in GRAPH_FILES if args.case in GRAPH_CASES else (PEER_FILE,):
            cmd += [
                "-v",
                f"{SCRIPT.with_name(filename)}:/opt/afd-plugin/tests/npu/{filename}:ro",
            ]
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
        *(
            []
            if args.case == "push-send-race" or args.case in PEER_CASES
            else ["--payload-mb", str(args.payload_mb)]
        ),
        "--timeout",
        str(args.timeout),
    ]


def summarize_send_race(ranks: list[dict]) -> dict:
    """Never combine pending events from different trials or count idle A ranks."""
    peers, senders = ranks[: len(TP_RANKS)], ranks[len(TP_RANKS) :]
    if any(len(rank["samples"]) != CS_RACE_ROUNDS for rank in ranks):
        raise RuntimeError("Missing CS race samples")
    rounds = []
    hit_rounds = []
    for index in range(CS_RACE_ROUNDS):
        samples = [r["samples"][index] for r in ranks]
        if any(s["round"] != index + 1 for s in samples):
            raise RuntimeError("Misaligned CS race samples")
        ready = [r["samples"][index]["ready"] for r in peers]
        # Equal source lengths and a single AIV decision per F imply that
        # both A ranks must see the same publication for each F shard.
        if ready[0] != ready[1]:
            raise RuntimeError(f"Split CS publication in round {index + 1}: {ready}")
        pending = [r["rank"] for r in senders if r["samples"][index]["hit"]]
        if len(pending) == len(senders):
            hit_rounds.append(index + 1)
        after_copy = [
            r["rank"]
            for r in senders
            if r["samples"][index]["pending_after_cancel_copy"]
        ]
        rounds.append(
            dict(
                round=index + 1,
                pending_ranks=pending,
                pending_after_copy=after_copy,
                ready=ready,
            )
        )
    return {
        "rounds": rounds,
        "hit_rounds": hit_rounds,
        "hit_ranks": [r["rank"] for r in senders if r["hit"]],
    }


def run(args: argparse.Namespace) -> int:
    image, revision = args.image_record.read_text().split()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image) or not re.fullmatch(
        r"[0-9a-f]{40}", revision
    ):
        raise ValueError("expected a recovery image.txt with image ID and revision")
    name = "afd-tp-" + uuid4().hex
    cmd = docker_command(args, name, image)
    peer = args.case in PEER_CASES
    if peer:
        # Older graph/TP containers do not mount the isolated peer-loss probe.
        if TYPE_CHECKING or __package__:
            from .afd_peer_loss_a3 import endpoints, summarize
        else:
            from afd_peer_loss_a3 import endpoints, summarize

        sender, watch, victim = endpoints(args.case)
        print(
            f"Single Replay: sender={sender}, payload witness={watch}, "
            f"conditional SIGKILL rank={victim} DIE={args.devices[victim]}; "
            "remote_write_completion=unproven"
        )
    if args.case == "push-send-race":
        print(f"CS race: {CS_RACE_ROUNDS} rounds, {CS_RACE_BYTES // MIB} MiB per F")
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return 0
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "docker.txt").write_text(shlex.join(cmd) + "\n")
    report = {
        "case": args.case,
        "abort_enabled": args.case in ABORT_CASES,
        "devices": args.devices,
        "timeout": args.timeout,
        "image": image,
        "revision": revision,
        "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "container": name,
        "status": "failed",
    }
    if peer:
        report["remote_write_completion"] = "unproven"
        report["fixture_sha256"] = {
            PEER_FILE: hashlib.sha256(
                SCRIPT.with_name(PEER_FILE).read_bytes()
            ).hexdigest()
        }
    elif args.case == "push-send-race":
        report["cs_rows_per_source"] = CS_RACE_LENGTHS
        report["cs_hidden_size"] = CS_RACE_HIDDEN
        report["cs_bytes_per_ffn"] = CS_RACE_BYTES
    else:
        report["payload_mb"] = args.payload_mb
    if args.case in GRAPH_CASES:
        report["fixture_sha256"] = {
            filename: hashlib.sha256(
                SCRIPT.with_name(filename).read_bytes()
            ).hexdigest()
            for filename in GRAPH_FILES
        }
    try:
        with (out / ("supervisor.log" if peer else "torchrun.log")).open("w") as log:
            result = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout
            )
        report["exit_code"] = result.returncode
        if result.returncode == 0:
            evidence = json.loads((out / "evidence.json").read_text())
            if peer:
                report.update(summarize(evidence, args.case, args.devices))
                return 0 if report["status"] == "observed" else 1
            if args.case in GRAPH_CASES:
                ranks = evidence["ranks"]
                if [r["rank"] for r in ranks] != list(range(len(args.devices))):
                    raise RuntimeError("missing graph rank evidence")
                if args.case == "graph-binding":
                    report["binding"] = [r["binding"] for r in ranks]
                if args.case in (
                    "graph-ffn-tail",
                    "graph-attn-layers",
                    "push-ffn-tail",
                    "push-single-expert",
                    "push-attn-layers",
                ):
                    active = [r for r in ranks if r["pending"]]
                    expected = (
                        list(TP_RANKS) if args.case.endswith("attn-layers") else [2, 3]
                    )
                    peers = [r["rank"] for r in ranks if r["rank"] not in expected]
                    report["replay_ranks"] = [r["rank"] for r in active]
                    report["peer_observations"] = [
                        r["observation"] for r in ranks if "observation" in r
                    ]
                    if (
                        report["replay_ranks"] != expected
                        or [o["rank"] for o in report["peer_observations"]] != peers
                    ):
                        raise RuntimeError("missing replay or peer window evidence")
                    ranks = active
            else:
                ranks = [evidence["ranks"][rank] for rank in TP_RANKS]
            report["aborted_ranks"] = [r["rank"] for r in ranks if r["aborted"]]
            if args.case == "push-send-race":
                report.update(summarize_send_race(ranks))
                hit = bool(report["hit_rounds"])
            else:
                report["hit_ranks"] = [r["rank"] for r in ranks if r["hit"]]
                hit = all(r["hit"] for r in ranks)
            report["status"] = "passed" if hit else "inconclusive"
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
        "--payload-mb",
        type=int,
        help="FP32 AllReduce MiB (busy-matched: 1024; else 256)",
    )
    parser.add_argument("--image-record", type=Path, help="Recovery image.txt")
    parser.add_argument("--out", type=Path, help="New per-case directory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.case in PEER_CASES:
        if TYPE_CHECKING or __package__:
            from .afd_peer_loss_a3 import config_for, supervise
        else:
            from afd_peer_loss_a3 import config_for, supervise

        config = config_for(args.case, args.timeout + CLEANUP_TIMEOUT)
        count = config.world_size
        if not re.fullmatch(rf"[0-9]+(,[0-9]+){{{count - 1}}}", args.devices):
            parser.error(f"provide {count} comma-separated DIE indices")
        args.devices = tuple(map(int, args.devices.split(",")))
        if args.devices != tuple(sorted(set(args.devices))) or args.timeout <= 0:
            parser.error("use distinct ascending DIEs and a positive timeout")
        if args.payload_mb is not None or args.action == "worker":
            parser.error("peer loss uses fixed shapes and supervised children")
        validate_config(config)
        if args.action == "run":
            if not args.image_record or not args.out:
                parser.error("run requires --image-record and --out")
            return run(args)
        if args.dry_run:
            parser.error("--dry-run is only valid for run")
        config_environment("eth0", args.devices)
        os.environ["TORCH_HCCL_BLOCKING_WAIT"] = "0"
        supervise(config, args.case, args.devices)
        return 0
    if args.case == "push-send-race" and args.payload_mb is not None:
        parser.error("--payload-mb controls AllReduce, not the CS race")
    if args.payload_mb is None:
        args.payload_mb = (
            MAX_PAYLOAD_MB if args.case == "busy-matched" else DEFAULT_PAYLOAD_MB
        )
    if not re.fullmatch(r"[0-9]+(,[0-9]+){3}", args.devices):
        parser.error("provide four comma-separated DIE indices")
    args.devices = tuple(map(int, args.devices.split(",")))
    if (
        len(set(args.devices)) != 4
        or args.timeout <= 0
        or not 1 <= args.payload_mb <= MAX_PAYLOAD_MB
    ):
        parser.error("use distinct DIEs, a positive timeout and a 1..1024 MiB payload")
    race = args.case == "push-send-race"
    lengths = (
        GATHER_LENGTHS
        if args.case in ("gather", *GRAPH_CASES)
        else HarnessConfig.lengths
    )
    config = HarnessConfig(
        experts_per_rank=1
        if args.case == "push-single-expert"
        else HarnessConfig.experts_per_rank,
        lengths=CS_RACE_LENGTHS if race else lengths,
        hidden_size=CS_RACE_HIDDEN if race else HarnessConfig.hidden_size,
        capacity=sum(CS_RACE_LENGTHS) if race else HarnessConfig.capacity,
        max_seq_len=sum(CS_RACE_LENGTHS) if race else HarnessConfig.max_seq_len,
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
        os.environ["TORCH_HCCL_BLOCKING_WAIT"] = "0"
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
