# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Build and exercise a four-service, single-container A3 recovery deployment.

Run from the repository root. See AFD_RECOVERY_A3.md for the acceptance criteria.
The host and --dry-run paths only need the Python standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Any
from uuid import uuid4

if sys.platform == "linux":
    import fcntl

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "tests/npu/afd_recovery_a3.py"
RESULTS = Path("/results")
INITIAL_STORE_PORT = 12499
DP_PORT_OFFSET = 10000
SLOTS = ("A0", "A1", "F0", "F1")
CASES = SLOTS + tuple(f"stream-{name}" for name in SLOTS)
FAILURE_CASES = ("timeout-F1", "kill-F1")
FAILURE_GRACE_SECONDS = 60
FAILURE_CONTROL_SECONDS = 60
REQUEST = {
    "model": "dsv4",
    "prompt": "17 + 25 =",
    "max_tokens": 32,
    "temperature": 0,
    "seed": 7,
    "return_token_ids": True,
}
CANN_ENV = """for env in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh; do
    if [[ -f $env ]]; then source "$env" || exit 1; break; fi
done
"""
PREFLIGHT = """
import os
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
import json
import subprocess
import acl
import setproctitle
import torch
import torch_npu
from afd_plugin.compat.npu.ops import ensure_afd_async_ops_available
from afd_plugin.v1.worker.npu.recovery_streams import ensure_host_queue_drained
for name in ("vllm", "vllm-ascend", "torch", "torch-npu", "vllm-afd-plugin"):
    print(name, metadata.version(name))
for package in ("vllm", "vllm-ascend"):
    dist = metadata.distribution(package)
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    revision = direct.get("vcs_info", {}).get("commit_id")
    source = Path(find_spec(package.replace("-", "_")).origin).resolve().parent
    if (source.parent / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True
        ).strip()
    print(package, source, "revision", revision or "unknown", flush=True)
    expected = os.environ[package.upper().replace("-", "_") + "_EXPECTED_REV"]
    if revision and revision != expected:
        raise RuntimeError(f"{package}: expected {expected}, found {revision}")
print("Visible DIEs", torch.npu.device_count())
assert torch.npu.is_available()
assert callable(acl.rt.stream_abort)
ensure_host_queue_drained()
ensure_afd_async_ops_available()
"""


@dataclass(frozen=True)
class Slot:
    name: str
    port: int
    offset: int
    devices: tuple[int, ...]

    def target(self, ip: str, port: int, device_count: int) -> dict:
        offset = "dp_rank_offset" if self.name.startswith("A") else "ep_rank_offset"
        return {
            "host": ip,
            "port": port,
            "num_attention_ranks": device_count - 4,
            "num_ffn_ranks": 4,
            offset: self.offset,
        }

    @property
    def visible(self) -> str:
        return ",".join(map(str, self.devices))


def layout(devices: tuple[int, ...]) -> dict[str, Slot]:
    # FFN owns 256 routed experts across four ranks in both layouts.
    width = (len(devices) - 4) // 2
    return {
        slot.name: slot
        for slot in (
            Slot("A0", 7100, 0, devices[:width]),
            Slot("A1", 7102, width, devices[width : 2 * width]),
            Slot("F0", 7101, 0, devices[-4:-2]),
            Slot("F1", 7103, 2, devices[-2:]),
        )
    }


def topology(slots: dict[str, Slot], ip: str, port: int) -> dict:
    count = sum(len(slot.devices) for slot in slots.values())
    change = str(uuid4())
    return {
        name: {"change_id": change, "target": slot.target(ip, port, count)}
        for name, slot in slots.items()
    }


def launch_command(
    args: argparse.Namespace,
    slot: Slot,
    ip: str,
    port: int = INITIAL_STORE_PORT,
    change: str | None = None,
) -> list[str]:
    afd = {
        **slot.target(ip, port, len(args.devices)),
        "role": "attention" if slot.name.startswith("A") else "ffn",
        "connector": "CAMAsyncAFDConnector",
        "async_dp": True,
        "compute_gate_on_attention": True,
        "connector_extra_config": {
            "dynamicQuant": 1,
            "attn_ranks_per_dp": 1,
            "ffn_mega_moe": args.mode == "pull",
        },
        "control_timeout_s": FAILURE_CONTROL_SECONDS
        if args.cases[0] in FAILURE_CASES
        else args.timeout,
    }
    if change:
        afd["change_id"] = change
    config = {
        "enable_cpu_binding": False,
        "enable_force_eplb": False,
        "multistream_dsv4_dsa_overlap": False,
        "afd": afd,
    }
    dp = len(slot.devices)
    backend = (
        "allgather_reducescatter"
        if slot.name.startswith("A")
        else "flashinfer_all2allv"
    )
    return shlex.split(f"""
        vllm serve /model --host 127.0.0.1 --port {slot.port}
        --data-parallel-rpc-port {slot.port + DP_PORT_OFFSET}
        --served-model-name dsv4 --api-server-count 1 --enforce-eager
        --distributed-executor-backend uni --no-async-scheduling
        --tensor-parallel-size 1
        --data-parallel-size {dp} --data-parallel-size-local {dp}
        --enable-expert-parallel --all2all-backend {backend} --seed 1024
        --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 4
        --block-size 128 --gpu-memory-utilization 0.85 --quantization ascend
        --attention_config.indexer_kv_dtype int8 --tokenizer-mode deepseek_v4
        --trust-remote-code --no-enable-prefix-caching --enable-chunked-prefill
        --no-disable-hybrid-kv-cache-manager --additional-config
    """) + [json.dumps(config, separators=(",", ":"))]


def build(args: argparse.Namespace) -> None:
    installation = (
        (ROOT / "docs/installation.md").read_text(encoding="utf-8").splitlines()
    )
    pins = {}
    for name in ("vLLM", "vLLM-Ascend"):
        row = next(
            line
            for line in installation
            if line.startswith(f"| {name} |") and "commit" in line
        )
        (revision,) = re.findall(r"[0-9a-f]{40}", row)
        pins[name.upper().replace("-", "_")] = revision
    base = args.base_image or next(
        line
        for line in installation
        if line.startswith("quay.io/ascend/vllm-ascend@sha256:")
    )
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        rev += ".dirty"
    cmd = [
        "docker",
        "build",
        "-f",
        "docker/Dockerfile.a3-recovery",
        "--build-arg",
        f"BASE_IMAGE={base}",
        "--build-arg",
        f"AFD_REV={rev}",
        "--build-arg",
        f"AFD_PUSH_ONLY={int(args.push_only)}",
        "--build-arg",
        f"VLLM_EXPECTED_REV={pins['VLLM']}",
        "--build-arg",
        f"VLLM_ASCEND_EXPECTED_REV={pins['VLLM_ASCEND']}",
        "-t",
        args.image,
        ".",
    ]
    print(shlex.join(cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)
        subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.Id}} {{.Config.Labels}}",
                args.image,
            ],
            check=True,
        )


def docker_run(args: argparse.Namespace) -> None:
    out = (
        args.out
        or Path("afd-results") / datetime.now().strftime(f"%Y%m%d-%H%M%S-{args.mode}")
    ).resolve()
    model = args.model.resolve()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--init",
        # Hosts without the Ascend Docker runtime permission setup reject
        # non-privileged containers: npu-smi exits 172 during preflight.
        "--privileged",
        "--network",
        args.network,
        "--shm-size=16g",
        "--env",
        f"AFD_DRIVER_SHA256={hashlib.sha256((ROOT / SCRIPT).read_bytes()).hexdigest()}",
    ]
    for device in [
        *(f"davinci{i}" for i in args.devices),
        "davinci_manager",
        "devmm_svm",
        "hisi_hdc",
    ]:
        cmd += ["--device", f"/dev/{device}"]
    smi = shutil.which("npu-smi") or "/usr/local/bin/npu-smi"
    for path in (
        "/usr/local/dcmi",
        "/usr/local/Ascend/driver",
        "/etc/ascend_install.info",
    ):
        cmd += ["-v", f"{path}:{path}:ro"]
    cmd += [
        "-v",
        f"{smi}:/usr/local/bin/npu-smi:ro",
        "-v",
        f"{model}:/model:ro",
        "-v",
        f"{out}:/results",
        "--entrypoint",
        "/bin/bash",
        args.image,
        "-c",
        CANN_ENV + f'exec python -u {SCRIPT} inside "$@"',
        "afd",
        "--mode",
        args.mode,
        "--interface",
        args.interface,
        "--timeout",
        str(args.timeout),
        "--devices",
        ",".join(map(str, args.devices)),
        "--cases",
        *args.cases,
    ]
    if args.skip_b2:
        cmd.append("--skip-b2")
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        preview(args)
        return
    if not (model / "config.json").is_file():
        raise ValueError(f"Missing {model}/config.json")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)
    (out / "docker.txt").write_text(shlex.join(cmd) + "\n")
    with (out / "image.txt").open("w") as log:
        subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.Id}} {{.Config.Labels}}",
                args.image,
            ],
            stdout=log,
            check=True,
        )
    subprocess.run(cmd, check=True)


def preview(args: argparse.Namespace) -> None:
    ip = "192.0.2.1"
    slots = layout(args.devices)
    for slot in slots.values():
        print(
            slot.name,
            f"ASCEND_RT_VISIBLE_DEVICES={slot.visible}",
            shlex.join(launch_command(args, slot, ip)),
        )
    for i, case in enumerate(args.cases, 1):
        if case == "cold":
            return
        victim = case.split("-")[-1]
        port = INITIAL_STORE_PORT + i
        targets = topology(slots, ip, port)
        change = targets[victim]["change_id"]
        print(f"{case}: stop {victim}")
        for name in slots:
            if name != victim:
                print(
                    name,
                    "POST /afd/topology",
                    json.dumps(targets[name]),
                )
        if case == "timeout-F1":
            print("withhold F1; expect failed and retained windows")
            continue
        print(
            "restart and kill" if case == "kill-F1" else "restart",
            victim,
            shlex.join(launch_command(args, slots[victim], ip, port, change)),
        )


def save(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def interface_address(interface: str) -> str:
    if sys.platform == "linux":
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            # Linux SIOCGIFADDR. All services share this network namespace.
            addr = fcntl.ioctl(sock, 0x8915, struct.pack("256s", interface.encode()))
            return socket.inet_ntoa(addr[20:24])
    else:
        raise RuntimeError("A3 execution requires a Linux container")


def config_environment(interface: str, devices: tuple[int, ...]) -> str:
    ip = interface_address(interface)
    vendor = ROOT / "afd_plugin/_cann_ops_custom/vendors/afd-plugin"
    lib = vendor / "op_api/lib"
    os.environ.update(
        HCCL_IF_IP=ip,
        HCCL_SOCKET_IFNAME=interface,
        GLOO_SOCKET_IFNAME=interface,
        TP_SOCKET_IFNAME=interface,
        VLLM_HOST_IP=ip,
        VLLM_USE_V2_MODEL_RUNNER="1",
        TASK_QUEUE_ENABLE="0",
        VLLM_PLUGINS="ascend,afd,afd_recovery",
        VLLM_LOGGING_LEVEL="INFO",
        VLLM_ASCEND_ENABLE_FLASHCOMM1="0",
        BATCH_SIZE_FACTOR="0.00390625",
        HCCL_BUFFSIZE="256",
        LCCL_BUFFER_SIZE="408",
        OMP_NUM_THREADS="4",
        AFD_CUST_OPAPI_LIB_PATH=str(lib / "libcust_opapi.so"),
        ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, devices)),
    )
    for key, path in (("ASCEND_CUSTOM_OPP_PATH", vendor), ("LD_LIBRARY_PATH", lib)):
        os.environ[key] = os.pathsep.join(filter(None, [str(path), os.getenv(key)]))
    return ip


def run_check(label: str, command: list[str], timeout: int, **env: str) -> None:
    print(f"{label} -> {label}.log")
    with (RESULTS / f"{label}.log").open("w") as log:
        subprocess.run(
            command,
            env={**os.environ, **env},
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=True,
        )


def check_push(devices: tuple[int, ...]) -> None:
    report = RESULTS / "cancel.json"
    run_check(
        "cancel",
        shlex.split(f"""
        torchrun --standalone --nproc_per_node=2 tests/npu/afd_async_precision.py
        --attn-ranks 1 --moe-ranks 1 --tp-size 1 --dtype bf16 --dynamic-quant 1
        --cancel-receives --output {report}
    """),
        300,
        ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, devices[:2])),
    )
    data = json.loads(report.read_text())
    cancelled = sorted(rank["cancelled"] for rank in data.get("cancellation", []))
    if (
        data["status"] != "passed"
        or not data["cleanup_complete"]
        or cancelled != ["combine_recv", "dispatch_recv"]
    ):
        raise RuntimeError(f"Push cancellation failed. See {report}")


def request(
    slot: Slot, path: str, payload: dict | None = None, timeout: float = 5
) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", slot.port, timeout=timeout)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request(
                "POST", path, json.dumps(payload), {"Content-Type": "application/json"}
            )
        response = conn.getresponse()
        body = response.read()
        return response.status, json.loads(body) if body and path != "/health" else {}
    finally:
        conn.close()


def error_detail(data: dict) -> str:
    # vLLM wraps HTTPException bodies in the OpenAI error envelope; the pause
    # middleware answers with the plain FastAPI detail format. Accept both.
    if isinstance(data.get("error"), dict):
        return data["error"].get("message", "")
    return data.get("detail", "")


def stream(slot: Slot, first: Event, path: Path) -> str:
    payload = dict(REQUEST, stream=True, ignore_eos=True, max_tokens=2048)
    conn = http.client.HTTPConnection("127.0.0.1", slot.port, timeout=120)
    reason = ""
    try:
        conn.request(
            "POST",
            "/v1/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{slot.name} stream HTTP {response.status}")
        with path.open("wb") as log:
            for line in response:
                log.write(line)
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    return reason
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                for choice in chunk["choices"]:
                    if choice.get("token_ids") or choice.get("text"):
                        first.set()
                    reason = choice.get("finish_reason") or reason
    except (ConnectionError, http.client.IncompleteRead):
        if not first.is_set():
            raise
    finally:
        conn.close()
    return "disconnected"


def group_members(leader: int) -> dict[int, tuple[int, str]]:
    # Linux /proc/<pid>/stat fields 5, 6 and 22 are pgid, sid and starttime.
    members = {}
    for directory in Path("/proc").glob("[0-9]*"):
        try:
            stat = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            if stat[0] == "Z" or int(stat[3]) != leader:
                continue
            if int(stat[2]) != leader:
                raise RuntimeError(f"{directory} left process group {leader}")
            title = (
                (directory / "cmdline")
                .read_bytes()
                .split(b"\0", 1)[0]
                .decode(errors="replace")
            )
            members[int(directory.name)] = (int(stat[19]), title)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return members


def identity(process: subprocess.Popen, slot: Slot) -> dict:
    if sys.platform != "linux":
        raise RuntimeError("Process group tracking requires Linux")
    pid = process.pid
    if (
        process.poll() is not None
        or pid <= 1
        or os.getpgid(pid) != pid
        or os.getsid(pid) != pid
    ):
        raise RuntimeError(f"{slot.name} lost its private process group {pid}")
    members = group_members(pid)
    engines = {
        p: start for p, (start, title) in members.items() if "::EngineCore" in title
    }
    if len(engines) != len(slot.devices):
        raise RuntimeError(
            f"{slot.name} cannot identify uni EngineCore Workers: {members}"
        )
    return {"leader": [pid, members[pid][0]], "workers": engines}


def launch(
    args: argparse.Namespace,
    slot: Slot,
    ip: str,
    path: Path,
    port: int = INITIAL_STORE_PORT,
    change: str | None = None,
) -> subprocess.Popen:
    command = launch_command(args, slot, ip, port, change)
    save(
        path / f"{slot.name}.launch.json",
        {
            "devices": slot.visible,
            "command": command,
            "config": json.loads(command[-1]),
        },
    )
    with (path / f"{slot.name}.log").open("w") as log:
        proc = subprocess.Popen(
            command,
            env={**os.environ, "ASCEND_RT_VISIBLE_DEVICES": slot.visible},
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(
        f"{slot.name} pid={proc.pid} devices={slot.visible} -> {path}/{slot.name}.log"
    )
    return proc


def await_ready(
    slots: dict[str, Slot],
    processes: dict[str, subprocess.Popen],
    path: Path,
    deadline: float,
    change: str | None = None,
) -> dict:
    query = f"/afd/changes/{change or uuid4()}"
    pending = set(slots)
    statuses: dict[str, dict] = {}
    while pending:
        for name, proc in processes.items():
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{name} exited with {proc.returncode}. See its last launch log"
                )
        for name in sorted(pending):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Waiting for {sorted(pending)}. Last responses: {statuses}"
                )
            slot = slots[name]
            try:
                if not change and request(slot, "/health")[0] != 200:
                    continue
                code, data = request(slot, query)
            except (OSError, http.client.HTTPException):
                continue  # A cold or replacement API may not be listening yet.
            if statuses.get(name) != data:
                statuses[name] = data
                save(path / "status.json", statuses)
                print(f"{name} HTTP {code} {data}")
            if not change:
                if code != 404 or error_detail(data) != "Unknown AFD change":
                    raise RuntimeError(f"{name} recovery endpoint unavailable")
            else:
                if code in (404, 503):
                    continue
                if (
                    code != 200
                    or set(data) != {"change_id", "status"}
                    or data["change_id"] != change
                ):
                    raise RuntimeError(
                        f"{name} invalid recovery response: HTTP {code} {data}"
                    )
                if data["status"] == "pending":
                    continue
                if data["status"] != "ready":
                    raise RuntimeError(f"{name} failed recovery: {data}")
            pending.remove(name)
        if pending:
            time.sleep(1)
    for name, slot in slots.items():
        if request(slot, "/health", timeout=15)[0] != 200:
            raise RuntimeError(f"{name} failed /health")
    result = {name: identity(processes[name], slot) for name, slot in slots.items()}
    save(path / "processes.json", result)
    return result


def answers(slots: dict[str, Slot], path: Path, label: str) -> dict:
    outputs = {}
    for name in ("A0", "A1"):
        code, data = request(slots[name], "/v1/completions", REQUEST, timeout=180)
        save(path / f"{name}.{label}.json", data)
        if code != 200:
            raise RuntimeError(f"{name} HTTP {code}: {data}")
        choice = data["choices"][0]
        if (
            not choice.get("token_ids")
            or not choice["text"].strip()
            or choice["finish_reason"] not in ("stop", "length")
        ):
            raise RuntimeError(f"{name} incomplete response: {choice}")
        outputs[name] = (choice["text"], choice["token_ids"], choice["finish_reason"])
        print(name, label, repr(choice["text"]))
    return outputs


def notify(slot: Slot, payload: dict, path: Path, deadline: float) -> None:
    save(path / f"{slot.name}.topology.json", payload)
    expected = {"change_id": payload["change_id"], "status": "pending"}
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Unconfirmed submission to {slot.name}")
        try:
            code, data = request(
                slot, "/afd/topology", payload, timeout=min(5, remaining)
            )
        except (OSError, http.client.HTTPException):
            time.sleep(0.5)
            continue
        if code != 503:
            break
        time.sleep(0.5)
    save(path / f"{slot.name}.accepted.json", {"http": code, "body": data})
    if (code, data) != (202, expected):
        raise RuntimeError(f"{slot.name} rejected topology: HTTP {code} {data}")
    if request(slot, "/afd/topology", payload) != (202, expected):
        raise RuntimeError(f"{slot.name} failed pending replay")
    if request(slot, f"/afd/changes/{payload['change_id']}") != (200, expected):
        raise RuntimeError(f"{slot.name} not pending before replacement")
    conflicting = {
        **payload,
        "target": {**payload["target"], "port": INITIAL_STORE_PORT},
    }
    if request(slot, "/afd/topology", conflicting)[0] != 409:
        raise RuntimeError(f"{slot.name} accepted a conflicting assignment")
    if slot.name.startswith("A"):
        code, data = request(slot, "/v1/completions", REQUEST)
        save(path / f"{slot.name}.paused.json", {"http": code, "body": data})
        if code != 503 or error_detail(data) != "AFD service paused":
            raise RuntimeError(
                f"{slot.name} failed admission check: HTTP {code} {data}"
            )


def retirement_evidence(
    path: Path, targets: dict, survivors: list[Slot], expected: list[str]
) -> dict:
    """Collect this UUID across cold and replacement launch directories."""
    change = targets[survivors[0].name]["change_id"]
    marker = re.compile(
        rf"AFD retirement change={change} rank=(\d+) epoch=(\d+) stage=(\w+)"
    )
    expected_ranks: set[int] = set()
    stages: dict[int, list[str]] = {}
    epochs = set()
    for slot in survivors:
        first = slot.offset
        if slot.name.startswith("F"):
            first += targets[slot.name]["target"]["num_attention_ranks"]
        expected_ranks.update(range(first, first + len(slot.devices)))
        for log in sorted(path.parent.glob(f"*/{slot.name}.log")):
            for rank, epoch, stage in marker.findall(log.read_text(errors="replace")):
                epochs.add(epoch)
                stages.setdefault(int(rank), []).append(stage)
    errors = []
    for rank in sorted(expected_ranks | stages.keys()):
        want = expected if rank in expected_ranks else []
        actual = stages.get(rank, [])
        if actual != want:
            errors.append(f"rank {rank}: expected {want}, observed {actual}")
    if len(epochs) != 1 or "0" in epochs:
        errors.append(f"expected one nonzero old epoch, observed {sorted(epochs)}")
    return {
        "change_id": change,
        "epochs": sorted(epochs),
        "stages": stages,
        "errors": errors,
    }


def verify_failure(
    survivors: list[Slot],
    processes: dict[str, subprocess.Popen],
    before: dict,
    targets: dict,
    path: Path,
    deadline: float,
) -> None:
    """Probe terminal retries independently of the retirement log stream."""
    change = targets[survivors[0].name]["change_id"]
    failed = {"change_id": change, "status": "failed"}
    pending = {"change_id": change, "status": "pending"}
    replays: dict[str, dict] = {}
    paused_samples = {slot.name: 0 for slot in survivors if slot.name.startswith("A")}
    confirmed = False
    while True:
        statuses = {}
        paused = {}
        after = {}
        errors = []
        for slot in survivors:
            name = slot.name
            after[name] = identity(processes[name], slot)
            if after[name] != before[name]:
                errors.append(f"Survivor restarted: {name}")
            code, data = request(slot, f"/afd/changes/{change}")
            statuses[name] = data
            if code != 200 or data not in (failed, pending):
                errors.append(f"Unexpected {name} change: HTTP {code} {data}")
            elif data == failed and name not in replays:
                code, body = request(slot, "/afd/topology", targets[name])
                replays[name] = {"http": code, "body": body}
                if (code, body) != (200, failed):
                    errors.append(f"{name} failed terminal replay: HTTP {code} {body}")
            elif data == pending and name in replays:
                errors.append(f"{name} left failed state")
            if name in paused_samples:
                code, body = request(slot, "/v1/completions", REQUEST)
                paused[name] = code
                if code != 503 or error_detail(body) != "AFD service paused":
                    errors.append(f"{name} did not stay paused: HTTP {code}")
                else:
                    paused_samples[name] += 1
        save(path / "status.json", statuses)
        save(path / "processes.json", after)
        now = time.monotonic()
        if now >= deadline:
            missing = sorted(
                slot.name for slot in survivors if slot.name not in replays
            )
            if missing:
                errors.append(f"Missing failed status: {missing}")
            elif not confirmed:
                errors.append("Missing post-replay observation")
        save(
            path / "failure-checks.json",
            {
                "change_id": change,
                "paused_samples": paused_samples,
                "terminal_replays": replays,
                "errors": errors,
            },
        )
        evidence = retirement_evidence(
            path, targets, survivors, ["prepared", "retained"]
        )
        save(path / "retirement.json", {**evidence, "paused": paused})
        if any(
            stage in ("destroying", "released")
            for seq in evidence["stages"].values()
            for stage in seq
        ):
            errors.append("Unsafe retirement without replacement")
        if now >= deadline:
            errors.extend(evidence["errors"])
        if errors:
            raise RuntimeError("; ".join(errors))
        if now >= deadline - FAILURE_GRACE_SECONDS and len(replays) == len(survivors):
            if confirmed and not evidence["errors"]:
                return
            confirmed = True
        time.sleep(1)


def recover(
    args: argparse.Namespace,
    case: str,
    slots: dict[str, Slot],
    processes: dict[str, subprocess.Popen],
    before: dict,
    targets: dict,
    path: Path,
) -> dict:
    victim = case.split("-")[-1]
    lost = processes[victim]
    if sys.platform != "linux":
        raise RuntimeError("Fault injection requires a Linux container")
    survivors = [slot for name, slot in slots.items() if name != victim]
    change = targets[victim]["change_id"]
    save(path / "target.json", targets)
    current = {name: identity(processes[name], slot) for name, slot in slots.items()}
    save(path / "before.json", current)
    if current != before:
        raise RuntimeError("Service identity changed before injection")
    with ThreadPoolExecutor(max_workers=len(slots) + 1) as pool:
        streams = {}
        if case.startswith("stream-"):
            for name in ("A0", "A1"):
                event = Event()
                streams[name] = (
                    event,
                    pool.submit(stream, slots[name], event, path / f"{name}.sse"),
                )
            for event, _ in streams.values():
                if not event.wait(120):
                    raise RuntimeError("No token before fault injection")
        # Only a private session created by this invocation can be signalled.
        if identity(lost, slots[victim]) != before[victim]:
            raise RuntimeError("Target changed before injection")
        if any(future.done() for _, future in streams.values()):
            raise RuntimeError("Generation ended before fault injection")
        print(f"SIGKILL {victim} pgid={lost.pid}, change_id={change}")
        os.killpg(lost.pid, signal.SIGKILL)
        deadline = time.monotonic() + args.timeout
        lost.wait(timeout=30)
        while group_members(lost.pid):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Old {victim} group still present")
            time.sleep(0.5)
        pending = [
            pool.submit(notify, slot, targets[slot.name], path, deadline)
            for slot in survivors
        ]
        for task in pending:
            task.result()
        store = targets[victim]["target"]
        if case != "timeout-F1":
            processes[victim] = launch(
                args, slots[victim], store["host"], path, store["port"], change
            )
        if case in FAILURE_CASES:
            if case == "kill-F1":
                replacement = processes[victim]
                pid = replacement.pid
                if (
                    replacement.poll() is not None
                    or pid <= 1
                    or os.getsid(pid) != pid
                    or os.getpgid(pid) != pid
                ):
                    raise RuntimeError("Replacement lost its private process group")
                os.killpg(pid, signal.SIGKILL)
                if replacement.wait(timeout=30) != -signal.SIGKILL:
                    raise RuntimeError("Replacement did not exit by SIGKILL")
                save(
                    path / "injection.json",
                    {"pid": pid, "exit": replacement.returncode},
                )
            verify_failure(
                survivors,
                processes,
                before,
                targets,
                path,
                time.monotonic() + FAILURE_CONTROL_SECONDS + FAILURE_GRACE_SECONDS,
            )
            return before
        readiness = pool.submit(await_ready, slots, processes, path, deadline, change)
        for name, (_, future) in streams.items():
            reason = future.result(timeout=120)
            print(name, "old stream", reason)
            expected = "disconnected" if name == victim else "abort"
            if reason != expected:
                raise RuntimeError(f"{name} expected {expected}, got {reason}")
        after = readiness.result()
    for slot in survivors:
        reply = request(slot, "/afd/topology", targets[slot.name])
        if reply != (200, {"change_id": change, "status": "ready"}):
            raise RuntimeError(f"{slot.name} failed terminal replay: {reply}")
        if before[slot.name] != after[slot.name]:
            raise RuntimeError(f"Survivor restarted: {slot.name}")
    if before[victim]["leader"] == after[victim]["leader"]:
        raise RuntimeError(f"Missing replacement for {victim}")
    return after


def inside(args: argparse.Namespace) -> None:
    digest = hashlib.sha256((ROOT / SCRIPT).read_bytes()).hexdigest()
    if digest != os.environ.get("AFD_DRIVER_SHA256"):
        raise RuntimeError("A3 driver differs from host; rebuild the image")
    if args.mode == "pull" and os.environ.get("AFD_PUSH_ONLY") == "1":
        raise RuntimeError("MegaPull needs a full build without --push-only")
    if not RESULTS.is_dir() or not Path("/model/config.json").is_file():
        raise RuntimeError("Use the run subcommand on the A3 Docker host")
    ip = config_environment(args.interface, args.devices)
    slots = layout(args.devices)
    processes: dict[str, subprocess.Popen] = {}
    passed: list[str] = []
    report: dict[str, Any] = {
        "driver_sha256": digest,
        "push_only": os.environ.get("AFD_PUSH_ONLY") == "1",
        "control_timeout_s": FAILURE_CONTROL_SECONDS
        if args.cases[0] in FAILURE_CASES
        else args.timeout,
        "mode": args.mode,
        "ip": ip,
        "cases": args.cases,
        "devices": args.devices,
        "passed": passed,
        "status": "running",
    }
    summary = RESULTS / "summary.json"
    save(summary, report)
    try:
        run_check("devices", ["npu-smi", "info"], 30)
        run_check("preflight", [sys.executable, "-c", PREFLIGHT], 90)
        if args.mode == "push" and not args.skip_b2:
            check_push(args.devices)
            passed.append("B2")
        cold = RESULTS / "00-cold"
        cold.mkdir()
        for slot in slots.values():
            processes[slot.name] = launch(args, slot, ip, cold)
        before = await_ready(slots, processes, cold, time.monotonic() + args.timeout)
        rejections = {}
        for name, slot in slots.items():
            target = slot.target(ip, INITIAL_STORE_PORT + 1, len(args.devices))
            invalid: dict[str, tuple[dict, int]] = {
                "missing": ({}, 400),
                "empty": ({"target": {}}, 400),
                "remove": ({"target": None}, 409),
                "resize": ({"target": {**target, "num_ffn_ranks": 2}}, 409),
            }
            for label, (body, expected) in invalid.items():
                change = str(uuid4())
                code, _ = request(slot, "/afd/topology", {"change_id": change, **body})
                rejections[f"{name}.{label}"] = code
                if (
                    code != expected
                    or request(slot, f"/afd/changes/{change}")[0] != 404
                ):
                    raise RuntimeError(f"{name} failed {label} check: HTTP {code}")
        save(cold / "rejections.json", rejections)
        baseline = answers(slots, cold, "first")
        if answers(slots, cold, "repeat") != baseline:
            raise RuntimeError("Unstable cold baseline, stopped before fault injection")
        passed.append("B1")
        save(summary, report)
        for i, case in enumerate(args.cases, 1):
            if case == "cold":
                break
            path = RESULTS / f"{i:02d}-{case}"
            path.mkdir()
            targets = topology(slots, ip, INITIAL_STORE_PORT + i)
            before = recover(args, case, slots, processes, before, targets, path)
            if case not in FAILURE_CASES and answers(slots, path, "after") != baseline:
                raise RuntimeError(f"Output differs from cold baseline after {case}")
            if case not in FAILURE_CASES:
                victim = case.split("-")[-1]
                survivors = [slot for name, slot in slots.items() if name != victim]
                evidence = retirement_evidence(
                    path, targets, survivors, ["prepared", "destroying", "released"]
                )
                save(path / "retirement.json", evidence)
                if evidence["errors"]:
                    raise RuntimeError("; ".join(evidence["errors"]))
            passed.append(case)
            save(summary, report)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        save(summary, report)
        print(json.dumps(report, ensure_ascii=False))
        # Docker --init tears down this dedicated container after evidence is saved.
        for process in processes.values():
            if process.poll() is None:
                process.terminate()


def device_list(value: str) -> tuple[int, ...]:
    devices = tuple(int(d) for d in value.split(","))
    if (
        len(devices) not in (6, 8)
        or len(set(devices)) != len(devices)
        or min(devices) < 0
    ):
        raise argparse.ArgumentTypeError(
            "Provide six or eight distinct nonnegative DIE IDs"
        )
    return devices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    image = commands.add_parser(
        "build", help="Build or incrementally update the A3 image"
    )
    image.add_argument(
        "--base-image", help="Defaults to the digest in docs/installation.md"
    )
    image.add_argument(
        "--push-only", action="store_true", help="Exclude A3 MegaPull kernels"
    )
    host = commands.add_parser(
        "run", help="Start one fresh container and run the selected cases"
    )
    host.add_argument(
        "--model", type=Path, required=True, help="Trusted local W4A8 model directory"
    )
    host.add_argument("--network", choices=("bridge", "host"), default="bridge")
    host.add_argument("--out", type=Path, help="New directory for this run")
    for sub in (host, image):
        sub.add_argument(
            "--dry-run",
            action="store_true",
            help="Print commands without running Docker",
        )
        sub.add_argument("--image", default="afd-a3:recovery")
    for sub in (
        host,
        commands.add_parser("inside", help="Internal container entry point"),
    ):
        sub.add_argument("--mode", choices=("push", "pull"), default="push")
        sub.add_argument("--devices", type=device_list, default="0,1,2,3,4,5")
        sub.add_argument(
            "--interface", default="eth0", help="IPv4 interface inside the container"
        )
        sub.add_argument(
            "--timeout",
            type=int,
            default=1200,
            help="Seconds for startup and each recovery",
        )
        sub.add_argument(
            "--skip-b2",
            action="store_true",
            help="Skip the standalone Push cancellation test",
        )
        sub.add_argument(
            "--cases",
            nargs="+",
            choices=("cold", *CASES, *FAILURE_CASES),
            default=["F1", "A1"],
            help="Stop one service per case. Use cold alone for startup only.",
        )
    args = parser.parse_args()
    if args.action == "build":
        build(args)
    elif args.timeout <= 0 or (
        len(args.cases) > 1
        and any(case in ("cold", *FAILURE_CASES) for case in args.cases)
    ):
        parser.error("Use a positive timeout and run cold or a failed round on its own")
    elif args.action == "run":
        docker_run(args)
    else:
        inside(args)


if __name__ == "__main__":
    main()
