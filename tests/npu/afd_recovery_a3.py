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
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if sys.platform == "linux":
    import fcntl

if TYPE_CHECKING or __package__:
    from . import afd_recovery_skew as skew
else:
    import afd_recovery_skew as skew

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "tests/npu/afd_recovery_a3.py"
INJECTOR = Path("/opt/afd-inject/sitecustomize.py")
RESULTS = Path("/results")
INITIAL_STORE_PORT = 12499
NATIVE_TP_CASE = "native-tp"
NATIVE_TP_WIDTH = 2
DEVICE_SAMPLE_SECONDS = 10
SMI_TIMEOUT_SECONDS = 15
DP_PORT_OFFSET = 10000
SLOTS = ("A0", "A1", "F0", "F1")
PAIR_CASES = (
    "A1+F1",
    "A0+F1",
    "A1+F0",
    "A0+F0",
    "A0+A1",
    "F0+F1",
    "stream-A1+F1",
    "stream-F0+F1",
)
CASES = SLOTS + tuple(f"stream-{name}" for name in SLOTS) + PAIR_CASES + (skew.CASE,)
GRAPH_MODES = ("FULL", "FULL_DECODE_ONLY")
PROPAGATION_CASES = ("receiver-F1", "profile-A0")
PROPAGATION_LIMIT_SECONDS = 30
GRAPH_CASES = (
    *PROPAGATION_CASES,
    "cold",
    "A0",
    "A1",
    "F1",
    "stream-A1",
    "stream-F1",
    "cancel-F1",
    "recapture-F1",
)
GRAPH_BUCKETS = (1, 2, 4)
DEFAULT_BATCHES = (1, 4)
STAGED_EVENTS = {
    **{case: case for case in PROPAGATION_CASES},
    "recapture-F1": "afd.graph.recapture",
    "joined-F1": "afd.cam.candidate",
    "joined-A1+F1": "afd.cam.candidate",
    "window-F1": "afd.cam.window",
    "warmup-F1": "afd.cam.warmup",
    "cancel-F1": "afd.worker.cancel",
}
FAILURE_CASES = ("timeout-F1", "timeout-A1+F1", "kill-F1", *STAGED_EVENTS)
FAILURE_GRACE_SECONDS = 60
FAILURE_CONTROL_SECONDS = 60
STAGED_CONTROL_SECONDS = 240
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
import ctypes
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
visible = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
count = torch.npu.device_count()
print("Visible DIEs", count, "ASCEND_RT_VISIBLE_DEVICES=" + visible, flush=True)
if count != len(visible.split(",")):
    raise RuntimeError(f"Expected DIEs {visible}, runtime reports {count} devices")
assert torch.npu.is_available()
assert callable(acl.rt.stream_abort)
ensure_host_queue_drained()
ensure_afd_async_ops_available()
if os.environ["AFD_A3_GRAPH"]:
    from afd_plugin.compat.npu.ops import ensure_push_graph_recovery_available
    ensure_push_graph_recovery_available()
if os.environ["AFD_A3_MODE"] == "pull":
    library = ctypes.CDLL(os.environ["AFD_CUST_OPAPI_LIB_PATH"])
    for op in ("aclnnAfdMegaMoeComm", "aclnnAfdMegaMoePullNative"):
        for symbol in (op, op + "GetWorkspaceSize"):
            library[symbol]
    for op in ("afd_mega_pull_init", "afd_mega_dispatch_send", "afd_mega_combine_recv",
               "afd_mega_moe_pull_workspace_size", "afd_mega_moe_pull_native"):
        print("Pull operator", getattr(torch.ops.afd_ascend, op))
    weights = json.loads(Path("/model/quant_model_description.json").read_bytes())
    types = {v for k, v in weights.items()
             if ".experts." in k and k.endswith(".weight")}
    group_size = weights.get("group_size", 0)  # ModelSlim per-channel default
    print("Pull expert weights", types, "group_size", group_size)
    if types != {"W4A8_DYNAMIC"} or str(group_size) != "0":
        raise RuntimeError("A3 Pull requires per-channel W4A8_DYNAMIC experts")
"""


def control_timeout(args: argparse.Namespace) -> int:
    case = args.cases[0]
    if case == "recapture-F1" or case in PROPAGATION_CASES:
        return args.timeout
    if case in STAGED_EVENTS or case == "timeout-A1+F1":
        # Allow real replacement loading and HCCL initialization before injection.
        return STAGED_CONTROL_SECONDS
    return FAILURE_CONTROL_SECONDS if case in FAILURE_CASES else args.timeout


def failed_slots(case: str) -> tuple[str, ...]:
    """A plus joins slots within one round; separate CLI arguments start new rounds."""
    return tuple(case.rsplit("-", 1)[-1].split("+"))


def replacement_slots(case: str) -> tuple[str, ...]:
    return tuple(
        name
        for name in failed_slots(case)
        if not (case.startswith("timeout-") and name == "F1")
    )


def check_pull(image: str, *, built: bool, dry_run: bool) -> None:
    """Verify SDK adaptation and, for full builds, the actual packaged artifacts."""
    adapter = (
        ROOT
        / "csrc/npu/ascend_kernels/afd_mega_moe_pull_native/op_kernel"
        / "afd_mega_moe_patch_activation.py"
    )
    # Mirror the two MC2 include layouts in cmake_files/op_kernel/CMakeLists.txt.
    probe = (
        CANN_ENV
        + r"""
set -eu
sdk=${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:?missing CANN environment}}
root=$sdk/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc
mc2=$root/mega_moe/arch22
if [[ ! -f "$mc2/template_linear_algebra_v2/catlass.hpp" ||
      ! -f "$mc2/utils/block_mmad_w4a4.hpp" ]]; then
    mc2=$root/mega_moe/op_kernel/arch22
    sha256sum "$root/common/catlass/include/catlass/catlass.hpp"
fi
header=$mc2/utils/block_epilogue_w4a8post_pertoken_swiglu.hpp
echo "CANN=$sdk MC2=$mc2"
for info in "$sdk"/version.{cfg,info}; do
    if [[ -f "$info" ]]; then head -n 5 "$info"; break; fi
done
sha256sum "$mc2/utils/block_mmad_w4a4.hpp" "$header" /tmp/adapter.py
if grep -Fq '#include "swiglu_epilogue_common.hpp"' "$header"; then
    sha256sum "$mc2/utils/swiglu_epilogue_common.hpp"
fi
if ! python3 /tmp/adapter.py "$header" /tmp/activation.h; then
    pattern='127\.|rowAbsMax|GMubDequantScale|ubQuant|SetDeqScale|CAST_RINT'
    grep -nE "$pattern|swiglu_epilogue" "$header" | head -n 80
    exit 1
fi
sha256sum /tmp/activation.h
echo "MC2 activation adaptation passed"
"""
    )
    if built:
        # Check the CMake output, not just a second run of the preflight.
        # Inspect the ELF without loading torch_npu or requiring a driver.
        probe += r"""
cd /opt/afd-plugin
test "$AFD_PUSH_ONLY" = 0
kernel=csrc/npu/build/ascend_kernels_ascend910_93_proj/op_kernel
generated=$kernel/afd_mega_moe_activation.h
vendor=afd_plugin/_cann_ops_custom/vendors/afd-plugin/op_api/lib/libcust_opapi.so
sha256sum "$generated" "$vendor" afd_plugin/_C_ascend*.so
cmp /tmp/adapter.py "$kernel/afd_mega_moe_patch_activation.py"
cmp /tmp/activation.h "$generated"
nm -D --defined-only --format=posix "$vendor" > /tmp/exports
for op in aclnnAfdMegaMoeComm aclnnAfdMegaMoePullNative; do
    for symbol in "$op" "${op}GetWorkspaceSize"; do
        if ! grep -E "^$symbol(@[^ ]+)? " /tmp/exports; then
            echo "Missing MegaPull ACLNN export: $symbol" >&2
            exit 1
        fi
    done
done
echo "MegaPull build verification passed"
"""
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network",
        "none",
        "-v",
        f"{adapter}:/tmp/adapter.py:ro",
        "--entrypoint",
        "/bin/bash",
        image,
        "-c",
        probe,
    ]
    if dry_run:
        print(shlex.join(cmd))
        return
    # Keep success markers out of the log until the container emits them.
    print(f"Checking MegaPull {'build' if built else 'SDK'}: {image}", flush=True)
    subprocess.run(cmd, check=True)


@dataclass(frozen=True)
class Slot:
    name: str
    port: int
    offset: int
    devices: tuple[int, ...]
    tp: int = 1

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


def layout(devices: tuple[int, ...], attention_tp: int) -> dict[str, Slot]:
    # FFN owns 256 routed experts across four ranks in both layouts.
    width = (len(devices) - 4) // 2
    return {
        slot.name: slot
        for slot in (
            Slot("A0", 7100, 0, devices[:width], attention_tp),
            Slot(
                "A1",
                7102,
                width // attention_tp,
                devices[width : 2 * width],
                attention_tp,
            ),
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
            "attn_ranks_per_dp": args.attention_tp,
            "ffn_mega_moe": args.mode == "pull",
        },
        "control_timeout_s": control_timeout(args),
    }
    if change:
        afd["change_id"] = change
    config = {
        "enable_cpu_binding": False,
        "enable_force_eplb": False,
        "multistream_dsv4_dsa_overlap": False,
        "afd": afd,
    }
    dp = len(slot.devices) // slot.tp
    executor = "mp" if slot.tp > 1 else "uni"
    backend = (
        "allgather_reducescatter"
        if slot.name.startswith("A")
        else "flashinfer_all2allv"
    )
    command = shlex.split(f"""
        vllm serve /model --host 127.0.0.1 --port {slot.port}
        --data-parallel-rpc-port {slot.port + DP_PORT_OFFSET}
        --served-model-name dsv4 --api-server-count 1 --enforce-eager
        --distributed-executor-backend {executor} --no-async-scheduling
        --tensor-parallel-size {slot.tp}
        --data-parallel-size {dp} --data-parallel-size-local {dp}
        --enable-expert-parallel --all2all-backend {backend} --seed 1024
        --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 4
        --block-size 128 --gpu-memory-utilization 0.85 --quantization ascend
        --attention_config.indexer_kv_dtype int8 --tokenizer-mode deepseek_v4
        --trust-remote-code --no-enable-prefix-caching --enable-chunked-prefill
        --no-disable-hybrid-kv-cache-manager --additional-config
    """)
    if args.graph:
        compilation = {
            "mode": 0,
            "cudagraph_mode": args.graph if slot.name.startswith("A") else "FULL",
            "cudagraph_capture_sizes": GRAPH_BUCKETS,
        }
        index = command.index("--enforce-eager")
        command[index : index + 1] = ["--compilation-config", json.dumps(compilation)]
    return [*command, json.dumps(config, separators=(",", ":"))]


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
    if not args.push_only:
        check_pull(args.image, built=True, dry_run=args.dry_run)


def docker_run(args: argparse.Namespace) -> None:
    out = (
        args.out
        or Path("afd-results") / datetime.now().strftime(f"%Y%m%d-%H%M%S-{args.mode}")
    ).resolve()
    model = args.model.resolve()
    injector = Path(__file__).with_name("afd_recovery_inject.py")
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
        "--env",
        f"AFD_INJECTOR_SHA256={hashlib.sha256(injector.read_bytes()).hexdigest()}",
        "--env",
        f"AFD_SKEW_SHA256={hashlib.sha256(Path(skew.__file__).read_bytes()).hexdigest()}",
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
    if args.forensics:
        helper = Path(__file__).with_name("afd_recovery_evidence.py")
        cmd += [
            "--env",
            f"AFD_EVIDENCE_SHA256={hashlib.sha256(helper.read_bytes()).hexdigest()}",
            "-v",
            f"{helper}:/opt/afd-plugin/tests/npu/{helper.name}:ro",
        ]
    if args.mount_harness:
        for source, dest in (
            (ROOT / SCRIPT, f"/opt/afd-plugin/{SCRIPT}"),
            (Path(skew.__file__), "/opt/afd-plugin/tests/npu/afd_recovery_skew.py"),
            (injector, str(INJECTOR)),
        ):
            cmd += ["-v", f"{source}:{dest}:ro"]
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
        "--attention-tp",
        str(args.attention_tp),
        "--interface",
        args.interface,
        "--timeout",
        str(args.timeout),
        "--devices",
        ",".join(map(str, args.devices)),
        "--cases",
        *args.cases,
    ]
    if args.graph:
        cmd.extend(["--graph", args.graph])
    if args.all_buckets:
        cmd.append("--all-buckets")
    if args.diagnose_graph:
        cmd.append("--diagnose-graph")
    if args.forensics:
        cmd.append("--forensics")
    if args.collect_plog:
        cmd.append("--collect-plog")
    if args.skip_b2:
        cmd.append("--skip-b2")
    if args.msprof:
        cmd.append("--msprof")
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
    if args.cases == [NATIVE_TP_CASE]:
        print(
            f"Native vLLM TP2 on DIEs {args.devices}: AllReduce + AllGather, "
            "SIGKILL both ranks, recreate on the same pair and check again; no CAM"
        )
        return
    ip = "192.0.2.1"
    print(f"preflight ASCEND_RT_VISIBLE_DEVICES={probe_visibility(args.devices)}")
    slots = layout(args.devices, args.attention_tp)
    for slot in slots.values():
        print(
            slot.name,
            f"ASCEND_RT_VISIBLE_DEVICES={slot.visible}",
            shlex.join(launch_command(args, slot, ip)),
        )
    for i, case in enumerate(args.cases, 1):
        if case == "cold":
            return
        victims = failed_slots(case)
        port = INITIAL_STORE_PORT + i
        targets = topology(slots, ip, port)
        change = targets[victims[0]]["change_id"]
        if args.forensics:
            if case == "stream-F1":
                print(
                    "forensics: independent system msprof and old local window digests"
                )
            else:
                print("forensics:", case, "rank lifecycle, TCPStore sockets, plog")
        if case == skew.CASE:
            print("A0: hold TP1 before decode AllGather; require TP0 pending")
        if args.msprof:
            print(
                "msprof: attach before streams to", SLOTS if args.graph else SLOTS[:3]
            )
        print(f"{case}: stop {'+'.join(victims)}")
        for name in slots:
            if name not in victims:
                print(
                    name,
                    "POST /afd/topology",
                    json.dumps(targets[name]),
                )
        if case.startswith("timeout-"):
            print("withhold F1; expect failed and retained windows")
        if case in STAGED_EVENTS:
            print("inject", STAGED_EVENTS[case], "deadline", control_timeout(args))
        for name in replacement_slots(case):
            print(
                "restart and kill" if case == "kill-F1" else "restart",
                name,
                shlex.join(launch_command(args, slots[name], ip, port, change)),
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


def probe_visibility(devices: tuple[int, ...]) -> str:
    # CANN requires ascending IDs. Sort only the probe's selected DIEs, never
    # the layout that assigns physical devices to service slots and CAM ranks.
    return ",".join(map(str, sorted(devices)))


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
        ASCEND_RT_VISIBLE_DEVICES=probe_visibility(devices),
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
        ASCEND_RT_VISIBLE_DEVICES=probe_visibility(devices[:2]),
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


def sample_devices(stop: Event) -> None:
    """Keep sampling across worker loss without delaying the replacement."""
    with (RESULTS / "devices-timeline.log").open("w") as log:
        while not stop.is_set():
            print(
                f"ns={time.monotonic_ns()} wall_ns={time.time_ns()}",
                file=log,
                flush=True,
            )
            try:
                subprocess.run(
                    ["npu-smi", "info"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=SMI_TIMEOUT_SECONDS,
                    check=True,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"sample failed: {exc}", file=log, flush=True)
            stop.wait(DEVICE_SAMPLE_SECONDS)


def native_tp_restart(args: argparse.Namespace, ip: str) -> None:
    """Replace a killed TP pair with new processes, never reuse a live group."""
    if sys.platform != "linux":
        raise RuntimeError("Native TP restart requires the Linux test container")
    env = {**os.environ, "VLLM_PLUGINS": "ascend"}
    for generation, label in enumerate(("00-native", "01-native")):
        folder = RESULTS / label
        folder.mkdir()
        # Use a fresh rendezvous per generation, independent of any CAM Store.
        with socket.socket() as sock:
            sock.bind((ip, 0))
            address = f"tcp://{ip}:{sock.getsockname()[1]}"
        ranks: list[subprocess.Popen] = []
        deadline = time.monotonic() + args.timeout
        try:
            for rank in range(NATIVE_TP_WIDTH):
                with (folder / f"rank-{rank}.log").open("w") as log:
                    ranks.append(
                        subprocess.Popen(
                            [
                                sys.executable,
                                "-u",
                                str(INJECTOR),
                                str(rank),
                                str(generation),
                                address,
                                str(folder),
                            ],
                            env=env,
                            start_new_session=True,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    )
            print(label, address, "rank PIDs", [p.pid for p in ranks], flush=True)
            for rank, proc in enumerate(ranks):
                path = folder / f"rank-{rank}.json"
                while not path.exists():
                    for peer in ranks:
                        if peer.poll() is not None and (
                            not generation or peer.returncode
                        ):
                            raise RuntimeError(
                                f"{label} PID {peer.pid} exited {peer.returncode}"
                            )
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Missing TP check: {path}")
                    time.sleep(0.1)
                row = json.loads(path.read_text())
                if (row["pid"], row["rank"], row["generation"], row["die"]) != (
                    proc.pid,
                    rank,
                    generation,
                    args.devices[rank],
                ):
                    raise RuntimeError(f"Invalid TP identity: {row}")
            if generation == 0:
                if any(p.poll() is not None for p in ranks):
                    raise RuntimeError("Original TP rank exited before SIGKILL")
                sent = time.monotonic_ns()
                for proc in ranks:
                    os.killpg(proc.pid, signal.SIGKILL)
            for proc in ranks:
                if proc.wait(timeout=max(0, deadline - time.monotonic())) != (
                    0 if generation else -signal.SIGKILL
                ):
                    raise RuntimeError(f"Unexpected {label} exit: {proc.returncode}")
                while group_members(proc.pid):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"TP group {proc.pid} still present")
                    time.sleep(0.1)
            if generation == 0:
                save(
                    folder / "stopped.json",
                    dict(
                        sent_ns=sent,
                        empty_ns=time.monotonic_ns(),
                        pids=[p.pid for p in ranks],
                        exits=[p.returncode for p in ranks],
                    ),
                )
        finally:
            for proc in ranks:
                if proc.poll() is None:
                    proc.kill()


def tp_record(pgid: int, rank: int, phase: str, change: str | None = None) -> dict:
    label = phase if change is None else f"{phase}-{change}"
    path = RESULTS / f"tp-{pgid}-{rank}-{label}.json"
    record = json.loads(path.read_text())
    if (
        record["pgid"] != pgid
        or record["tp_rank"] != rank
        or record["phase"] != phase
        or not record["epoch"]
        or (change and record["change_id"] != change)
    ):
        raise RuntimeError(f"Invalid TP evidence: {path}")
    return record


def tp_evidence(
    path: Path,
    processes: dict,
    previous: int | None = None,
    targets: dict | None = None,
) -> int:
    """Check native resources within each worker, and CAM epoch across workers."""
    evidence = []
    epochs = set()
    for name in ("A0", "A1"):
        pgid = processes[name]["leader"][0]
        change = targets[name]["change_id"] if targets else None
        for rank in range(2):
            bound = tp_record(pgid, rank, "bind")
            current = bound
            if change:
                current = tp_record(pgid, rank, "verified", change)
                if bound["change_id"] == change:
                    if bound["epoch"] != current["epoch"]:
                        raise RuntimeError(f"Replacement {name} rebound during startup")
                else:
                    done = tp_record(pgid, rank, "finished", change)
                    if done["epoch"] != previous or done["native"] != bound["native"]:
                        raise RuntimeError(
                            f"{name} TP{rank} did not drain on the old group"
                        )
                    if (
                        done["pid"] != bound["pid"]
                        or done["cam_rank"] != bound["cam_rank"]
                    ):
                        raise RuntimeError(f"{name} TP{rank} changed during drain")
                for key in ("native", "pid", "cam_rank"):
                    if current[key] != bound[key]:
                        raise RuntimeError(f"{name} TP{rank} changed {key}")
            epochs.add(current["epoch"])
            evidence.append(current)
    if len(epochs) != 1 or previous in epochs:
        raise RuntimeError(
            f"Expected one fresh CAM epoch, got {epochs} after {previous}"
        )
    save(path / "tp.json", evidence)
    return epochs.pop()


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
    if len(engines) != len(slot.devices) // slot.tp:
        raise RuntimeError(f"{slot.name} cannot identify EngineCores: {members}")
    workers = engines
    if slot.tp > 1:
        workers = {}
        for rank in range(slot.tp):
            record = tp_record(pid, rank, "bind")
            worker = record["pid"]
            if worker not in members or worker in engines or worker in workers:
                raise RuntimeError(f"{slot.name} invalid TP worker: {record}")
            if record["cam_rank"] != slot.offset * slot.tp + rank:
                raise RuntimeError(f"{slot.name} incorrect CAM rank: {record}")
            if "die" in record and record["die"] != slot.devices[rank]:
                raise RuntimeError(f"{slot.name} incorrect TP device: {record}")
            workers[worker] = members[worker][0]
    return {"leader": [pid, members[pid][0]], "engines": engines, "workers": workers}


def launch(
    args: argparse.Namespace,
    slot: Slot,
    ip: str,
    path: Path,
    port: int = INITIAL_STORE_PORT,
    change: str | None = None,
) -> subprocess.Popen:
    command = launch_command(args, slot, ip, port, change)
    env = {**os.environ, "ASCEND_RT_VISIBLE_DEVICES": slot.visible}
    if args.collect_plog:
        env["AFD_A3_CHECK_DIE"] = "1"
    case = args.cases[0]
    event = STAGED_EVENTS.get(case)
    if case == skew.CASE and slot.name != "F1":
        env["AFD_A3_SKEW"] = slot.name
    if args.msprof and change is None and (args.graph or slot.name != "F1"):
        env["PROFILING_MODE"] = "dynamic"
        if args.graph:
            env["AFD_A3_TRACE_GRAPH"] = "1"
    joined = case.startswith("joined-")
    if case in PROPAGATION_CASES:
        env["AFD_A3_PROPAGATION"] = case
        if case == "receiver-F1" and slot.name == "F0":
            env["AFD_A3_INJECTION"] = json.dumps([event, len(args.devices) - 4])
        elif case == "profile-A0" and slot.name == "A0" and change:
            env["AFD_A3_INJECTION"] = json.dumps([event, 0])
    elif event and (
        (joined and slot.name == "F1" and change is not None)
        or (not joined and slot.name == "A1" and change is None)
    ):
        # RECOVER uses local DP rank; connector events use global CAM rank.
        rank = None if joined else (0 if case == "cancel-F1" else slot.offset * slot.tp)
        env["AFD_A3_INJECTION"] = json.dumps([event, rank])
    if args.graph:
        env["AFD_A3_GRAPH"] = args.graph
    if args.forensics:
        env["AFD_A3_FORENSICS"] = slot.name
        if case == "stream-F1":
            env["AFD_A3_TRACE_GRAPH"] = "1"
        if change:
            env["AFD_A3_REPLACEMENT"] = change
    if args.diagnose_graph:
        env["AFD_A3_DIAGNOSE_GRAPH"] = slot.name
    if args.diagnose_graph or args.forensics:
        # Reuse the compact layout calculator shipped in the A3 test image.
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str((ROOT / SCRIPT).parent), env.get("PYTHONPATH")])
        )
    if args.graph or slot.tp > 1 or "AFD_A3_INJECTION" in env or "AFD_A3_SKEW" in env:
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(INJECTOR.parent), env.get("PYTHONPATH")])
        )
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
            env=env,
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


def graph_record(prefix: str, pgid: int, rank: int, workers: dict, label: str) -> dict:
    files = list(RESULTS.glob(f"{prefix}{label}.json"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one {prefix}{label}, got {files}")
    record = json.loads(files[0].read_text())
    if (
        record["pid"] not in workers
        or record["rank"] != rank
        or record["pgid"] != pgid
        or not record["epoch"]
    ):
        raise RuntimeError(f"Invalid graph evidence: {record}")
    return record


def graph_evidence(
    path, slots, processes, args, previous=None, targets=None, case=None
):
    """Tie each observation to the current slot, rank, worker and CAM generation."""
    records = {}
    epochs = set()
    attention_size = sum(
        len(s.devices) for s in slots.values() if s.name.startswith("A")
    )
    for name, slot in slots.items():
        attention = name.startswith("A")
        first = slot.offset * slot.tp if attention else attention_size + slot.offset
        pgid = processes[name]["leader"][0]
        for rank in range(first, first + len(slot.devices)):
            prefix = f"graph-{pgid}-{rank}-"
            load_record = partial(
                graph_record, prefix, pgid, rank, processes[name]["workers"]
            )
            if targets:
                change = targets[name]["change_id"]
                verified = load_record(f"verified-{change}")
                current = load_record(f"captured-{verified['epoch']}")
                if current["pid"] != verified["pid"] or current["ns"] >= verified["ns"]:
                    raise RuntimeError(f"{name} verified before capture")
                if not attention and (not verified["replays"] or verified["exited"]):
                    raise RuntimeError(f"{name} did not resume graph service")
                current["verified"] = verified
            else:
                current = load_record("captured-*")
            if (
                args.collect_plog
                and current["native"]["die"] != slot.devices[rank - first]
            ):
                raise RuntimeError(
                    f"{name} rank {rank} incorrect graph device: {current}"
                )
            epoch = current["epoch"]
            epochs.add(epoch)
            if current["mode"] not in (
                GRAPH_MODES
                if attention and args.graph == "FULL"
                else (args.graph if attention else "FULL",)
            ):
                raise RuntimeError(f"Unexpected resolved mode: {current}")
            if attention:
                hits = [
                    load_record(f"request-{epoch}-{size}")
                    for size in current["buckets"]
                    if (RESULTS / f"{prefix}request-{epoch}-{size}.json").exists()
                ]
                if len(hits) < 2 or any(
                    hit["pid"] != current["pid"]
                    or hit["epoch"] != epoch
                    or hit["ns"] <= current.get("verified", current)["ns"]
                    for hit in hits
                ):
                    raise RuntimeError(
                        f"{name} rank {rank} missing HTTP replay: {hits}"
                    )
                current["requests"] = hits
                if args.all_buckets and (
                    tuple(current["buckets"]) != GRAPH_BUCKETS
                    or tuple(hit["size"] for hit in hits) != GRAPH_BUCKETS
                ):
                    raise RuntimeError(
                        f"{name} rank {rank} missing graph bucket: {hits}"
                    )
            if previous:
                old = previous[rank]
                if old["epoch"] == epoch or any(
                    old[k] != current[k] for k in ("buckets", "mode")
                ):
                    raise RuntimeError(
                        f"{name} did not recapture the same plan on a fresh CAM"
                    )
                if name not in failed_slots(case):
                    if any(old[k] != current[k] for k in ("pid", "native")):
                        raise RuntimeError(
                            f"{name} rank {rank} changed resident resources"
                        )
                    prior = old["ns"]
                    for phase in ("cancel", "finished", "released"):
                        item = load_record(f"{phase}-{change}")
                        if (
                            item["epoch"] != old["epoch"]
                            or item["pid"] != old["pid"]
                            or not prior < item["ns"] < current["ns"]
                        ):
                            raise RuntimeError(f"Invalid graph retirement: {item}")
                        prior = item["ns"]
                        current[phase] = item
                    done = current["finished"]
                    if not attention and (
                        done["pending"] or not done["exited"] or not done["replays"]
                    ):
                        raise RuntimeError(f"{name} rank {rank} did not drain")
            records[rank] = current
    save(path / "graph.json", records)
    if len(epochs) != 1 or len({item["pid"] for item in records.values()}) != len(
        records
    ):
        raise RuntimeError("Expected one CAM generation and one worker per rank")
    if previous:
        finishes = [r["finished"]["ns"] for r in records.values() if "finished" in r]
        releases = [r["released"]["ns"] for r in records.values() if "released" in r]
        if max(finishes) >= min(releases):
            raise RuntimeError("Old graph released before all survivors fenced")
        if not any(r.get("cancel", {}).get("pending") for r in records.values()):
            raise RuntimeError("Inconclusive: no survivor F pending at cancellation")
    return records


def store_evidence(
    path: Path, owner: dict, port: int, change: str | None = None
) -> None:
    """Match the TCPStore listener inode to this generation's CAM rank zero."""
    pid = owner["pid"]
    sockets = set()
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        try:
            sockets.add(os.readlink(fd))
        except FileNotFoundError:
            continue  # Unrelated sockets can close during the snapshot.
    for table in Path("/proc/net").glob("tcp*"):
        for line in table.read_text().splitlines()[1:]:
            row = line.split()
            if (
                row[3] == "0A"  # TCP_LISTEN
                and int(row[1].split(":")[-1], 16) == port
                and f"socket:[{row[9]}]" in sockets
            ):
                save(
                    path / "store.json",
                    dict(
                        change_id=change,
                        port=port,
                        pid=pid,
                        rank=owner["rank"],
                        epoch=owner["epoch"],
                        inode=row[9],
                    ),
                )
                return
    raise RuntimeError(f"A0 rank 0 PID {pid} does not own the Store on port {port}")


def memory_evidence(history: list[dict]) -> str:
    """Compare only workers resident since cold start, after their first recapture."""
    rows = []
    for rank, cold in history[0].items():
        samples = [step[rank] for step in history]
        if any("finished" not in item for item in samples[1:]):
            continue
        row = dict(rank=rank, pid=cold["pid"])
        for key in ("allocated", "reserved"):
            values = [item[key] for item in samples]
            row[key] = values
            row[f"{key}_peak_growth"] = max(values[1:]) - values[1]
        rows.append(row)
    review = not rows or any(
        row["allocated_peak_growth"] or row["reserved_peak_growth"] for row in rows
    )
    status = "needs_review" if review else "stable"
    save(
        RESULTS / "memory.json",
        dict(status=status, rounds=len(history) - 1, workers=rows),
    )
    return status


def timeline_evidence(
    path: Path,
    devices: tuple[int, ...],
    old: dict,
    new: dict,
    retirement: dict,
    *,
    system: bool = False,
) -> str:
    """Index host fences and traces without inferring remote DMA completion."""
    epoch = old[0]["epoch"]
    if retirement["epochs"] != [str(epoch)]:
        raise RuntimeError("Retirement and profiled CAM epochs disagree")
    rows = []
    for rank, device in enumerate(devices):
        slot = SLOTS[rank // 2]  # Only TP2, 2A2F, F1 fault is profiled here.
        worker = old[rank]
        folder = path / ("system" if system else f"{slot}-{worker['pid']}")
        profiles = [
            p.name
            for p in sorted(folder.glob("PROF_*"))
            if any(
                f.is_file() and f.stat().st_size
                for f in (p / f"device_{device}" / "data").rglob("*")
            )
        ]
        row = {key: worker[key] for key in ("rank", "pid", "comm", "address", "bytes")}
        row.update(slot=slot, device=device, directory=folder.name, profiles=profiles)
        if slot != "F1":
            for phase in ("cancel", "finished", "released"):
                row[phase] = {key: new[rank][phase][key] for key in ("ns", "wall_ns")}
        rows.append(row)
    status = "needs_review" if all(r["profiles"] for r in rows) else "incomplete"
    save(
        path / "timeline.json",
        dict(
            change_id=retirement["change_id"],
            collector="system" if system else "dynamic",
            old_epoch=epoch,
            new_epoch=new[0]["epoch"],
            fault=json.loads((path / "stopped.json").read_text())["groups"]["F1"],
            first_release=min(
                (r["released"] for r in rows if "released" in r), key=lambda r: r["ns"]
            ),
            workers=rows,
            device_timeline=status,
        ),
    )
    return status


def answers(
    slots: dict[str, Slot], path: Path, label: str, args: argparse.Namespace
) -> dict:
    outputs: dict[str, list[tuple[str, list[int], str]]] = {}
    gate = RESULTS / "graph-requests"
    sizes = GRAPH_BUCKETS if args.all_buckets else DEFAULT_BATCHES
    if args.graph and not args.all_buckets:
        gate.touch(exist_ok=False)
    try:
        for name in ("A0", "A1"):
            for size in sizes if args.graph else (1,):
                key = {1: name, 2: f"{name}.pair", 4: f"{name}.batch"}[size]
                body = (
                    REQUEST
                    if size == 1
                    else {**REQUEST, "prompt": [REQUEST["prompt"]] * size}
                )
                if args.all_buckets:
                    gate = RESULTS / f"graph-requests-{size}"
                    gate.touch(exist_ok=False)
                code, data = request(slots[name], "/v1/completions", body, timeout=180)
                if args.all_buckets:
                    gate.unlink()
                save(path / f"{key}.{label}.json", data)
                if code != 200:
                    raise RuntimeError(f"{name} HTTP {code}: {data}")
                choices = sorted(data["choices"], key=lambda item: item["index"])
                if [item["index"] for item in choices] != list(range(size)):
                    raise RuntimeError(f"{name} missing responses for batch {size}")
                outputs[key] = []
                for choice in choices:
                    if (
                        not choice.get("token_ids")
                        or not choice["text"].strip()
                        or choice["finish_reason"] not in ("stop", "length")
                    ):
                        raise RuntimeError(f"{name} incomplete response: {choice}")
                    outputs[key].append(
                        (choice["text"], choice["token_ids"], choice["finish_reason"])
                    )
                print(key, label, repr(choices[0]["text"]))
    finally:
        if args.graph:
            gate.unlink(missing_ok=True)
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
    path: Path,
    targets: dict,
    survivors: list[Slot],
    expected: list[str],
    *,
    unprepared: str | None = None,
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
        first = slot.offset * slot.tp
        if slot.name.startswith("F"):
            first += targets[slot.name]["target"]["num_attention_ranks"]
        if slot.name != unprepared:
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


def kill_replacement(replacement: subprocess.Popen) -> dict:
    if sys.platform != "linux":
        raise RuntimeError("Replacement injection requires the Linux test container")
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
    deadline = time.monotonic() + FAILURE_GRACE_SECONDS
    while group_members(pid):
        if time.monotonic() >= deadline:
            raise TimeoutError("Replacement workers did not exit after SIGKILL")
        time.sleep(0.5)
    return {"pid": pid, "exit": replacement.returncode}


def stage_evidence(
    case: str, processes: dict[str, subprocess.Popen], targets: dict, before: dict
) -> dict | None:
    """Only count a fault at the requested boundary in this round's worker."""
    joined = case.startswith("joined-")
    name = {"receiver-F1": "F0", "profile-A0": "A0"}.get(case, "F1" if joined else "A1")
    target = targets[name]["target"]
    tp = len(before[name]["workers"]) // len(before[name]["engines"])
    if case == "receiver-F1":
        ranks = [target["num_attention_ranks"]]
    elif joined:
        start = target["num_attention_ranks"] + target["ep_rank_offset"]
        ranks = list(range(start, start + len(before[name]["workers"])))
    else:
        ranks = [0 if case == "cancel-F1" else target["dp_rank_offset"] * tp]
    paths = [RESULTS / f"hit-{rank}.json" for rank in ranks]
    if not all(path.is_file() for path in paths):
        return None
    hits = [json.loads(path.read_text()) for path in paths]
    process = processes[name]
    members = group_members(process.pid)
    for rank, hit in zip(ranks, hits, strict=True):
        if (
            hit["event"] != STAGED_EVENTS[case]
            or hit["change_id"] != targets[name]["change_id"]
            or hit["rank"] != rank
            or hit["pgid"] != process.pid
            or hit["pid"] not in members
            or (joined and "::EngineCore" not in members[hit["pid"]][1])
            or (
                not joined
                and case != "profile-A0"
                and hit["pid"] not in before[name]["workers"]
            )
            or (case == "profile-A0" and "::EngineCore" not in members[hit["pid"]][1])
            or (case == "cancel-F1" and hit["tp_rank"] not in (None, 0))
            or hit["reached"] >= hit["deadline"]
            or (case == "cancel-F1" and hit["observed"] < hit["deadline"])
        ):
            raise RuntimeError(f"Invalid {case} injection: {hit}")
    record = {"slot": name, "hits": hits}
    if case == "cancel-F1" and tp > 1:
        change = targets[name]["change_id"]
        peer = json.loads((RESULTS / f"peer-{change}.json").read_text())
        if (
            hits[0]["tp_rank"] != 0
            or peer["tp_rank"] != 1
            or peer["pgid"] != process.pid
            or peer["pid"] != tp_record(process.pid, 1, "bind")["pid"]
            or peer["deadline"] != hits[0]["deadline"]
            or peer["reached"] >= peer["deadline"]
            or any(RESULTS.glob(f"tp-{process.pid}-*-finished-{change}.json"))
        ):
            raise RuntimeError(f"Invalid TP preparation timeout: {peer}")
        record["peer"] = peer
    if joined:
        if len({hit["pid"] for hit in hits}) != len(ranks) or any(
            time.monotonic() >= hit["deadline"] for hit in hits
        ):
            raise RuntimeError("Replacement did not join in time on distinct workers")
        record.update(kill_replacement(process))
    return record


def observe_replacements(
    case: str,
    victims: list[Slot],
    processes: dict[str, subprocess.Popen],
    change: str,
    path: Path,
    history: dict[str, list[dict]],
) -> list[str]:
    """Record partial starts separately from the old survivors' terminal replies."""
    errors = []
    for slot in victims:
        name = slot.name
        events = history.setdefault(name, [])
        if name not in replacement_slots(case):
            if not events:
                events.append({"withheld": True})
            continue
        proc = processes[name]
        state: dict = {"pid": proc.pid, "exit": proc.poll()}
        if state["exit"] is None:
            try:
                code, data = request(slot, f"/afd/changes/{change}", timeout=1)
            except (OSError, http.client.HTTPException):
                state["http"] = None  # Model loading or rendezvous can precede HTTP.
            else:
                state.update(http=code, body=data)
                if code == 200:
                    if data not in (
                        {"change_id": change, "status": "pending"},
                        {"change_id": change, "status": "failed"},
                    ):
                        errors.append(f"{name} unexpected replacement state: {data}")
                    elif name.startswith("A"):
                        status, body = request(slot, "/v1/completions", REQUEST)
                        state["admission"] = status
                        if status != 503 or error_detail(body) != "AFD service paused":
                            errors.append(f"{name} replacement did not stay paused")
                elif code not in (404, 503):
                    errors.append(f"{name} replacement HTTP {code}: {data}")
        if not events or events[-1] != state:
            events.append(state)
    save(path / "replacements.json", {"change_id": change, "events": history})
    return errors


def propagation_evidence(case, hit, survivors, before, targets, path):
    """A timeout, a disconnected owner or a failed HTTP request cannot pass."""
    change = hit["change_id"]
    source = hit["rank"]
    pgid = hit["pgid"]
    profile = case == "profile-A0"
    label = "holding" if profile else "probing"
    origin = graph_record(
        f"graph-{pgid}-{source}-", pgid, source, {hit["pid"]: True}, f"{label}-{change}"
    )
    if profile:
        if hit["pid"] not in group_members(pgid):
            raise RuntimeError("Replacement Store owner exited before verification")
    elif not origin["pending"] or not origin["replays"]:
        raise RuntimeError("No outstanding receiver batch during injection")
    received = {}
    for slot in survivors:
        processes = before[slot.name]
        leader = processes["leader"][0]
        first = slot.offset * slot.tp
        if slot.name.startswith("F"):
            first += targets[slot.name]["target"]["num_attention_ranks"]
        for rank in range(first, first + len(slot.devices)):
            if rank == source:
                continue
            record = graph_record(
                f"graph-{leader}-{rank}-",
                leader,
                rank,
                processes["workers"],
                f"received-{change}",
            )
            if (
                record["error"] != f"A3 injected failure: {case}"
                or record["epoch"] != origin["epoch"]
                or record["ns"] < hit["reached"] * 1e9
            ):
                raise RuntimeError(f"Unexpected propagation evidence: {record}")
            received[rank] = record
    now = time.monotonic()
    elapsed = now - hit["reached"]
    if elapsed >= PROPAGATION_LIMIT_SECONDS or now >= hit["deadline"]:
        raise RuntimeError(f"Late failure propagation: {elapsed:.3f}s")
    if any(RESULTS.glob(f"graph-*-verified-{change}.json")):
        raise RuntimeError("Failed startup emitted verified")
    save(
        path / "propagation.json",
        dict(origin=origin, received=received, elapsed_s=elapsed),
    )
    if profile:
        (RESULTS / f"release-{change}").touch()


def verify_failure(
    case: str,
    survivors: list[Slot],
    victims: list[Slot],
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
    injected = case not in STAGED_EVENTS
    propagation_hit = None
    history: dict[str, list[dict]] = {}
    connected: set[int] = set()
    tp = len(before["A1"]["workers"]) // len(before["A1"]["engines"])
    a1 = targets["A1"]["target"]["dp_rank_offset"] * tp
    expected_a1 = set(range(a1, a1 + len(before["A1"]["workers"])))
    store_marker = re.compile(
        rf"AFD replacement change={change} rank=(\d+) stage=store_connected"
    )
    while True:
        if not injected:
            if case.startswith("joined-") and (
                replays or time.monotonic() >= deadline - FAILURE_GRACE_SECONDS
            ):
                raise RuntimeError("F1 did not reach the join boundary before failure")
            record = stage_evidence(case, processes, targets, before)
            if record is not None:
                save(path / "injection.json", record)
                injected = True
                if case in PROPAGATION_CASES:
                    propagation_hit = record["hits"][0]
                    deadline = min(
                        deadline, propagation_hit["reached"] + PROPAGATION_LIMIT_SECONDS
                    )
        statuses = {}
        paused = {}
        after = {}
        errors = []
        if len(victims) > 1 or case == "recapture-F1" or case in PROPAGATION_CASES:
            errors.extend(
                observe_replacements(case, victims, processes, change, path, history)
            )
            # C09 must actually reach the new Store without F1. A launcher
            # failure or an unrelated timeout is not partial-join evidence.
            if len(victims) > 1 and connected != expected_a1:
                log = (path / "A1.log").read_text(errors="replace")
                connected = {int(rank) for rank in store_marker.findall(log)}
                if connected != expected_a1 and (
                    replays or time.monotonic() >= deadline - FAILURE_GRACE_SECONDS
                ):
                    errors.append(f"A1 did not reach the Store: ranks={connected}")
            if processes["A1"].poll() is not None and (
                not injected
                or (
                    case == "timeout-A1+F1"
                    and time.monotonic() < deadline - FAILURE_GRACE_SECONDS
                )
            ):
                errors.append("Replacement A1 exited before the intended failure")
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
            if not injected:
                errors.append(f"Missing injection evidence: {case}")
            missing = sorted(
                slot.name for slot in survivors if slot.name not in replays
            )
            if missing:
                errors.append(f"Missing failed status: {missing}")
            elif not confirmed:
                errors.append("Missing post-replay observation")
        # Warmup tests a failed probe after successful retirement. A delayed
        # Worker prevents its entire service from reaching the local barrier.
        warmup = case in ("warmup-F1", "recapture-F1", *PROPAGATION_CASES)
        if case == "cancel-F1" and any(RESULTS.glob(f"graph-*-released-{change}.json")):
            errors.append("Graph released before all workers finished")
        evidence = retirement_evidence(
            path,
            targets,
            survivors,
            ["prepared", "destroying", "released"]
            if warmup
            else ["prepared", "retained"],
            unprepared="A1" if case == "cancel-F1" else None,
        )
        save(path / "retirement.json", {**evidence, "paused": paused})
        if not warmup and any(
            stage in ("destroying", "released")
            for seq in evidence["stages"].values()
            for stage in seq
        ):
            errors.append("Unsafe retirement before candidate readiness")
        if now >= deadline:
            errors.extend(evidence["errors"])
        save(
            path / "failure-checks.json",
            {
                "change_id": change,
                "paused_samples": paused_samples,
                "terminal_replays": replays,
                "replacement_a1_store_ranks": sorted(connected),
                "errors": errors,
            },
        )
        if errors:
            raise RuntimeError("; ".join(errors))
        if (
            injected
            and len(replays) == len(survivors)
            and (case in STAGED_EVENTS or now >= deadline - FAILURE_GRACE_SECONDS)
        ):
            if confirmed and not evidence["errors"]:
                if propagation_hit is not None:
                    propagation_evidence(
                        case, propagation_hit, survivors, before, targets, path
                    )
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
    if sys.platform != "linux":
        raise RuntimeError("Fault injection requires a Linux container")
    victims = failed_slots(case)
    lost = {name: processes[name] for name in victims}
    survivors = [slot for name, slot in slots.items() if name not in lost]
    change = targets[victims[0]]["change_id"]
    save(path / "target.json", targets)
    current = {name: identity(processes[name], slot) for name, slot in slots.items()}
    save(path / "before.json", current)
    if current != before:
        raise RuntimeError("Service identity changed before injection")
    if case == skew.CASE:
        gate = RESULTS / "skew"
        gate.mkdir()
        save(gate / "arm.json", {"change_id": change})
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
            if case == skew.CASE:
                bound = json.loads((RESULTS / "00-cold/tp.json").read_text())
                skew.wait_for_skew(gate, change, bound)
        # Validate the entire set before signalling any private process group.
        for name, proc in lost.items():
            if identity(proc, slots[name]) != before[name]:
                raise RuntimeError(f"{name} changed before injection")
        if any(future.done() for _, future in streams.values()):
            raise RuntimeError("Generation ended before fault injection")
        deadline = time.monotonic() + args.timeout
        stopped = {}
        for name, proc in lost.items():
            print(f"SIGKILL {name} pgid={proc.pid}, change_id={change}")
            stopped[name] = {"pgid": proc.pid, "sent": time.monotonic()}
            if case == skew.CASE or args.msprof or args.collect_plog:
                stopped[name]["sent_ns"] = time.monotonic_ns()
                stopped[name]["sent_wall_ns"] = time.time_ns()
            os.killpg(proc.pid, signal.SIGKILL)
        for name, proc in lost.items():
            if proc.wait(timeout=30) != -signal.SIGKILL:
                raise RuntimeError(f"Old {name} did not exit by SIGKILL")
            while group_members(proc.pid):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Old {name} group still present")
                time.sleep(0.5)
            stopped[name].update(exit=proc.returncode, empty=time.monotonic())
            if case == skew.CASE or args.msprof or args.collect_plog:
                stopped[name]["empty_ns"] = time.monotonic_ns()
                stopped[name]["empty_wall_ns"] = time.time_ns()
        save(path / "stopped.json", {"change_id": change, "groups": stopped})
        failure_deadline = (
            time.monotonic() + control_timeout(args) + FAILURE_GRACE_SECONDS
        )
        pending = [
            pool.submit(notify, slot, targets[slot.name], path, deadline)
            for slot in survivors
        ]
        for task in pending:
            task.result()
        # Popen starts each service asynchronously. No wait for readiness until
        # all replacements (including a possible Store owner) have launched.
        for name in replacement_slots(case):
            store = targets[name]["target"]
            processes[name] = launch(
                args, slots[name], store["host"], path, store["port"], change
            )
        if case in FAILURE_CASES:
            if case == "kill-F1":
                save(path / "injection.json", kill_replacement(processes["F1"]))
            verify_failure(
                case,
                survivors,
                [slots[name] for name in victims],
                processes,
                before,
                targets,
                path,
                failure_deadline,
            )
            return before
        readiness = pool.submit(await_ready, slots, processes, path, deadline, change)
        for name, (_, future) in streams.items():
            reason = future.result(timeout=120)
            print(name, "old stream", reason)
            expected = "disconnected" if name in lost else "abort"
            if reason != expected:
                raise RuntimeError(f"{name} expected {expected}, got {reason}")
        after = readiness.result()
    for slot in survivors:
        reply = request(slot, "/afd/topology", targets[slot.name])
        if reply != (200, {"change_id": change, "status": "ready"}):
            raise RuntimeError(f"{slot.name} failed terminal replay: {reply}")
        if before[slot.name] != after[slot.name]:
            raise RuntimeError(f"Survivor restarted: {slot.name}")
    for name in victims:
        old, new = before[name], after[name]
        if old["leader"] == new["leader"] or (
            old["engines"].items() & new["engines"].items()
            or old["workers"].items() & new["workers"].items()
        ):
            raise RuntimeError(f"Incomplete replacement for {name}")
    return after


def inside(args: argparse.Namespace) -> None:
    digest = hashlib.sha256((ROOT / SCRIPT).read_bytes()).hexdigest()
    if digest != os.environ.get("AFD_DRIVER_SHA256"):
        raise RuntimeError("A3 driver differs from host; rebuild the image")
    injector_digest = hashlib.sha256(INJECTOR.read_bytes()).hexdigest()
    if injector_digest != os.environ.get("AFD_INJECTOR_SHA256"):
        raise RuntimeError("A3 injector differs from host; rebuild the image")
    skew_digest = hashlib.sha256(Path(skew.__file__).read_bytes()).hexdigest()
    if skew_digest != os.environ.get("AFD_SKEW_SHA256"):
        raise RuntimeError("A3 skew helper differs from host; rebuild the image")
    if args.mode == "pull" and os.environ.get("AFD_PUSH_ONLY") == "1":
        raise RuntimeError("MegaPull needs a full build without --push-only")
    if not RESULTS.is_dir() or not Path("/model/config.json").is_file():
        raise RuntimeError("Use the run subcommand on the A3 Docker host")
    ip = config_environment(args.interface, args.devices)
    processes: dict[str, subprocess.Popen] = {}
    passed: list[str] = []
    report: dict[str, Any] = {
        "driver_sha256": digest,
        "injector_sha256": injector_digest,
        "skew_sha256": skew_digest,
        "push_only": os.environ.get("AFD_PUSH_ONLY") == "1",
        "control_timeout_s": control_timeout(args),
        "mode": args.mode,
        "attention_tp": args.attention_tp,
        "graph_requested": args.graph,
        "diagnose_graph": args.diagnose_graph,
        "forensics": args.forensics,
        "collect_plog": args.collect_plog or args.diagnose_graph,
        "all_buckets": args.all_buckets,
        "ip": ip,
        "cases": args.cases,
        "devices": args.devices,
        "passed": passed,
        "status": "running",
    }
    summary = RESULTS / "summary.json"
    if args.forensics:
        helper = Path(__file__).with_name("afd_recovery_evidence.py")
        signature = hashlib.sha256(helper.read_bytes()).hexdigest()
        if os.environ.get("AFD_EVIDENCE_SHA256") != signature:
            raise RuntimeError("A3 evidence helper differs from host")
        report["evidence_sha256"] = signature
    save(summary, report)
    stop = Event()
    sampler = None
    try:
        if (
            args.msprof or (args.forensics and args.cases == ["stream-F1"])
        ) and not shutil.which("msprof"):
            raise RuntimeError("Missing msprof in the A3 image")
        run_check("devices", ["npu-smi", "info"], 30)
        if report["collect_plog"]:
            (RESULTS / "plog").mkdir()
            os.environ["ASCEND_PROCESS_LOG_PATH"] = str(RESULTS / "plog")
        if args.collect_plog:
            sampler = Thread(target=sample_devices, args=(stop,), daemon=True)
            sampler.start()
        if args.cases == [NATIVE_TP_CASE]:
            native_tp_restart(args, ip)
            passed.append(NATIVE_TP_CASE)
            report["status"] = "passed"
            return
        slots = layout(args.devices, args.attention_tp)
        run_check(
            "preflight",
            [sys.executable, "-c", PREFLIGHT],
            90,
            AFD_A3_MODE=args.mode,
            AFD_A3_GRAPH=args.graph or "",
        )
        if args.mode == "push" and not args.skip_b2:
            check_push(args.devices)
            passed.append("B2")
        cold = RESULTS / "00-cold"
        cold.mkdir()
        for slot in slots.values():
            processes[slot.name] = launch(args, slot, ip, cold)
        before = await_ready(slots, processes, cold, time.monotonic() + args.timeout)
        epoch = tp_evidence(cold, before) if args.attention_tp > 1 else None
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
        baseline = answers(slots, cold, "first", args)
        if answers(slots, cold, "repeat", args) != baseline:
            raise RuntimeError("Unstable cold baseline, stopped before fault injection")
        if args.graph:
            graphs = graph_evidence(cold, slots, before, args)
            history = [graphs]
            if "A0" in args.cases:
                store_evidence(cold, graphs[0], INITIAL_STORE_PORT)
        passed.append("B1")
        save(summary, report)
        for i, case in enumerate(args.cases, 1):
            if case == "cold":
                break
            path = RESULTS / f"{i:02d}-{case}"
            path.mkdir()
            targets = topology(slots, ip, INITIAL_STORE_PORT + i)
            capture = (
                skew.profile_workers(path, before, include_f1=bool(args.graph))
                if args.msprof
                else nullcontext()
            )
            observe = nullcontext()
            if args.forensics:
                from afd_recovery_evidence import observe_round

                observe = observe_round(path, targets, case)
            with observe:
                with capture:
                    after = recover(args, case, slots, processes, before, targets, path)
                if case == skew.CASE:
                    skew.verify_skew(
                        path, targets["A0"]["change_id"], before, args.msprof
                    )
                    report["device_timeline"] = (
                        "needs_review" if args.msprof else "not_collected"
                    )
                before = after
                # Do not delay post-ready inference behind msprof's automatic export.
                if (
                    case not in FAILURE_CASES
                    and answers(slots, path, "after", args) != baseline
                ):
                    raise RuntimeError(
                        f"Output differs from cold baseline after {case}"
                    )
            if case not in FAILURE_CASES:
                if args.graph:
                    graphs = graph_evidence(
                        path, slots, before, args, graphs, targets, case
                    )
                    history.append(graphs)
                    if case == "A0":
                        store_evidence(
                            path,
                            graphs[0],
                            targets["A0"]["target"]["port"],
                            targets["A0"]["change_id"],
                        )
                    if args.all_buckets and i >= 2:
                        report["memory"] = memory_evidence(history)
                if epoch is not None:
                    epoch = tp_evidence(path, before, epoch, targets)
                victims = failed_slots(case)
                survivors = [s for s in slots.values() if s.name not in victims]
                evidence = retirement_evidence(
                    path, targets, survivors, ["prepared", "destroying", "released"]
                )
                save(path / "retirement.json", evidence)
                if evidence["errors"]:
                    raise RuntimeError("; ".join(evidence["errors"]))
                if args.graph and (
                    args.msprof or (args.forensics and case == "stream-F1")
                ):
                    report["device_timeline"] = timeline_evidence(
                        path,
                        args.devices,
                        history[-2],
                        graphs,
                        evidence,
                        system=args.forensics,
                    )
            passed.append(case)
            save(summary, report)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        stop.set()
        save(summary, report)
        print(json.dumps(report, ensure_ascii=False))
        # Docker --init tears down this dedicated container after evidence is saved.
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        if sampler is not None:
            sampler.join(timeout=SMI_TIMEOUT_SECONDS + 1)


def device_list(value: str) -> tuple[int, ...]:
    devices = tuple(int(d) for d in value.split(","))
    if (
        len(devices) not in (NATIVE_TP_WIDTH, 6, 8)
        or len(set(devices)) != len(devices)
        or min(devices) < 0
    ):
        raise argparse.ArgumentTypeError(
            "Provide two (native-tp only), six or eight distinct nonnegative DIE IDs"
        )
    return devices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    probe = commands.add_parser("check-pull", help="Check MC2 headers or A3 build")
    images = probe.add_mutually_exclusive_group(required=True)
    images.add_argument("--base-image", help="Check SDK header adaptation before build")
    images.add_argument("--built-image", help="Check CMake output and ACLNN exports")
    probe.add_argument("--dry-run", action="store_true")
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
    host.add_argument(
        "--mount-harness",
        action="store_true",
        help="Mount the three host test scripts read-only over a recovery image",
    )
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
        sub.add_argument(
            "--forensics",
            action="store_true",
            help="Trace one TP2 graph recovery without changing the control protocol",
        )
        sub.add_argument(
            "--graph",
            choices=GRAPH_MODES,
            help="Attention ACL graph mode (default: eager)",
        )
        sub.add_argument("--attention-tp", type=int, choices=(1, 2), default=1)
        sub.add_argument(
            "--collect-plog",
            action="store_true",
            help="Collect CANN process logs and periodic npu-smi without graph hooks",
        )
        sub.add_argument(
            "--diagnose-graph",
            action="store_true",
            help="Trace new-session verification for one graph A0 or A1 replacement",
        )
        sub.add_argument(
            "--all-buckets",
            action="store_true",
            help="Require HTTP replay of all three buckets on each Attention rank",
        )
        sub.add_argument(
            "--msprof",
            action="store_true",
            help="Profile TP2 Eager stream-skew-F1 or graph stream-F1",
        )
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
            choices=("cold", NATIVE_TP_CASE, *CASES, *FAILURE_CASES),
            default=["F1", "A1"],
            help="Run pairs, failures, cold or standalone native-tp alone.",
        )
    args = parser.parse_args()
    if args.action in ("inside", "run") and args.forensics:
        if (
            args.cases not in (["A0"], ["A1"], ["stream-F1"])
            or not args.graph
            or args.attention_tp != 2
            or args.msprof
            or (args.cases == ["stream-F1"] and args.diagnose_graph)
        ):
            parser.error(
                "Use --forensics for TP2 graph A0, A1 or stream-F1 without --msprof"
            )
        args.collect_plog = True
        args.diagnose_graph = args.cases != ["stream-F1"]
    if args.action == "check-pull":
        check_pull(
            args.built_image or args.base_image,
            built=args.built_image is not None,
            dry_run=args.dry_run,
        )
        return
    elif args.action == "build":
        build(args)
        return
    elif NATIVE_TP_CASE in args.cases:
        if (
            args.cases != [NATIVE_TP_CASE]
            or args.mode != "push"
            or args.attention_tp != NATIVE_TP_WIDTH
            or len(args.devices) != NATIVE_TP_WIDTH
            or args.graph
            or args.all_buckets
            or args.diagnose_graph
            or args.msprof
            or args.timeout <= 0
        ):
            parser.error(
                "Run native-tp alone with --attention-tp 2, two DIEs, "
                "positive timeout and no graph or profiling options"
            )
        args.collect_plog = True
        args.skip_b2 = True
        if args.devices != tuple(sorted(args.devices)):
            parser.error("native-tp requires ascending DIE IDs")
    elif len(args.devices) == NATIVE_TP_WIDTH:
        parser.error("Two DIEs are only valid for native-tp")
    elif args.all_buckets and not args.graph:
        parser.error("--all-buckets requires --graph")
    elif args.diagnose_graph and (not args.graph or args.cases not in (["A0"], ["A1"])):
        parser.error("--diagnose-graph requires --graph and a single A0 or A1 case")
    elif args.cases[0] in PROPAGATION_CASES and (
        not args.graph
        or args.attention_tp != (2 if args.cases[0] == "receiver-F1" else 1)
        or args.timeout <= PROPAGATION_LIMIT_SECONDS
    ):
        parser.error(
            "Use graph TP2 for receiver-F1 or graph TP1 for profile-A0, timeout > 30s"
        )
    elif "recapture-F1" in args.cases and (not args.graph or args.attention_tp != 1):
        parser.error("Run recapture-F1 with graph TP1 to isolate the failing worker")
    elif args.graph and (
        args.mode != "push"
        or len(args.devices) != 4 + 2 * args.attention_tp
        or any(case not in GRAPH_CASES for case in args.cases)
    ):
        parser.error(
            "Graph validation requires Push, one TP domain per A and a graph case"
        )
    elif (args.msprof or skew.CASE in args.cases) and (
        args.cases != (["stream-F1"] if args.graph else [skew.CASE])
        or args.attention_tp != 2
    ):
        parser.error(
            "Use TP2 and a single Eager stream-skew-F1 or graph stream-F1 for profiling"
        )
    elif args.attention_tp == 2 and (args.mode != "push" or len(args.devices) != 8):
        parser.error("Attention TP2 requires AsyncPush and eight distinct DIEs")
    elif args.timeout <= 0 or (
        len(args.cases) > 1
        and any(case in ("cold", *FAILURE_CASES, *PAIR_CASES) for case in args.cases)
    ):
        parser.error("Use a positive timeout and run cold, failures or pairs alone")
    if args.cases != [NATIVE_TP_CASE]:
        for slot in layout(args.devices, args.attention_tp).values():
            if slot.devices != tuple(sorted(slot.devices)):
                parser.error(f"{slot.name} requires ascending DIE IDs: {slot.visible}")
    if args.action == "run":
        docker_run(args)
    else:
        inside(args)


if __name__ == "__main__":
    main()
