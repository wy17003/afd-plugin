# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Read-only A3 planning report for afd-plugin. Python 3.6+ on the Docker host."""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path


def base_image() -> str:
    # Use the same image reference as afd_recovery_a3.py build.
    guide = Path(__file__).resolve().parent.parent.parent / "docs/installation.md"
    if guide.is_file():
        for line in guide.read_text(encoding="utf-8").splitlines():
            if line.startswith("quay.io/ascend/vllm-ascend@sha256:"):
                return line
    return ""


def run(*cmd: str, optional: bool = False) -> str:
    try:
        p = subprocess.run(  # noqa: UP022 - capture_output needs Python 3.7
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        if not optional:
            print(cmd[0], type(exc).__name__)
        return ""
    if p.returncode:
        if not optional:
            detail = p.stderr.decode(errors="replace").lower()
            hint = next(
                (
                    s
                    for s in ("permission denied", "cannot connect", "not found")
                    if s in detail
                ),
                "unavailable",
            )
            print(" ".join(cmd[:3]), "exit", p.returncode, hint)
        return ""
    return p.stdout.decode(errors="replace").strip()


def disk(path: Path) -> None:
    try:
        space = shutil.disk_usage(str(path))
        print("Disk", path, "free/total GiB", space.free >> 30, "/", space.total >> 30)
    except OSError:
        print("Disk", path, "unavailable")


def model_info(root: Path) -> None:
    print("\n[Model] ", root)
    if not root.is_dir():
        print("Model directory unavailable")
        return
    print(
        "Filesystem",
        run("stat", "-f", "-c", "%T", str(root), optional=True) or "unknown",
    )
    print("Tokenizer files", [p.name for p in sorted(root.glob("tokenizer*"))][:8])
    for name in (
        "config.json",
        "quant_model_description.json",
        "quant_model_weights.safetensors.index.json",
        "model.safetensors.index.json",
    ):
        path = root / name
        if not path.is_file():
            print(name, "not present (alternate names possible)")
            continue
        try:
            data = json.loads(path.read_bytes())
        except (ValueError, OSError) as exc:
            print(name, type(exc).__name__)
            continue
        if not isinstance(data, dict):
            print(name, "unexpected format")
            continue
        if name == "config.json":
            keys = (
                "architectures",
                "model_type",
                "torch_dtype",
                "dtype",
                "num_hidden_layers",
                "hidden_size",
                "moe_intermediate_size",
                "n_routed_experts",
                "num_experts_per_tok",
                "num_nextn_predict_layers",
            )
            print(name, {k: data[k] for k in keys if k in data})
            qc = data.get("quantization_config")
            if isinstance(qc, dict):
                print(
                    "quantization_config",
                    {
                        k: qc[k]
                        for k in ("quant_method", "group_size", "bits")
                        if k in qc
                    },
                )
        elif name == "quant_model_description.json":
            print(name, "group_size", data.get("group_size", "unspecified"))
            experts = Counter(
                v
                for k, v in data.items()
                if ".experts." in k and k.endswith(".weight") and isinstance(v, str)
            )
            print("Expert weight types", experts.most_common(8))
        else:
            weights = data.get("weight_map")
            if not isinstance(weights, dict):
                print(name, "no weight_map")
                continue
            shards = {v for v in weights.values() if isinstance(v, str)}
            outside = missing = size = 0
            for shard in shards:
                try:
                    f = (root / shard).resolve()
                    if root not in f.parents:
                        outside += 1
                    elif (
                        not f.is_file()
                        or not os.access(str(f), os.R_OK)
                        or not f.stat().st_size
                    ):
                        missing += 1
                    else:
                        size += f.stat().st_size
                except (OSError, RuntimeError):
                    missing += 1
            print(
                name,
                "shards",
                len(shards),
                "missing/empty/unreadable",
                missing,
                "outside-model",
                outside,
                "in-directory GiB",
                round(size / 2**30, 2),
            )
    print("Top-level safetensors", sum(1 for _ in root.glob("*.safetensors")))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="Host checkpoint directory")
    p.add_argument("--image", help="Optional local base image tag or ID")
    args = p.parse_args()
    print("[Host]")
    print(
        platform.system(),
        platform.release(),
        platform.machine(),
        "CPUs",
        os.cpu_count(),
        "Python",
        platform.python_version(),
        run("git", "--version"),
    )
    print("/.dockerenv present", Path("/.dockerenv").exists())
    for path, pattern in [
        ("/etc/os-release", "PRETTY_NAME="),
        ("/proc/meminfo", "MemTotal:|MemAvailable:"),
        (
            "/usr/local/Ascend/driver/version.info",
            r"(?i)(version|driver_version|package_version|firmware_version)\s*=",
        ),
    ]:
        try:
            for line in Path(path).read_text(errors="replace").splitlines():
                if re.match(pattern, line):
                    print(line)
        except OSError:
            print("Unreadable", path)
    disk(Path.cwd())
    if Path("tests/npu/afd_recovery_a3.py").is_file():
        print(
            "AFD",
            Path.cwd(),
            run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            run("git", "rev-parse", "HEAD"),
        )
    print("\n[NPU]")
    print("npu-smi", shutil.which("npu-smi"))
    print(
        "Devices", " ".join(str(d) for d in sorted(Path("/dev").glob("davinci[0-9]*")))
    )
    for name in (
        "/dev/davinci_manager",
        "/dev/devmm_svm",
        "/dev/hisi_hdc",
        "/usr/local/dcmi",
        "/usr/local/Ascend/driver",
        "/etc/ascend_install.info",
    ):
        print(name, "present" if Path(name).exists() else "absent")
    print(run("npu-smi", "info"))
    print(
        run("npu-smi", "info", "-m", optional=True) or "No device mapping from npu-smi"
    )
    print(
        run("npu-smi", "info", "-t", "topo", optional=True)
        or "No topology from npu-smi"
    )
    print("\n[Docker]")
    print(
        run(
            "docker",
            "version",
            "--format",
            "Client={{.Client.Version}} Server={{.Server.Version}}",
        )
    )
    docker_root = run("docker", "info", "--format", "{{.DockerRootDir}}", optional=True)
    if docker_root:
        disk(Path(docker_root))
    print(
        run(
            "docker",
            "info",
            "--format",
            "Default runtime={{.DefaultRuntime}} Storage={{.Driver}}",
            optional=True,
        )
    )
    for tag in dict.fromkeys(
        t for t in [base_image(), args.image, "afd-a3:recovery"] if t
    ):
        info = run(
            "docker",
            "image",
            "inspect",
            "--format",
            "{{.Id}} {{.Os}}/{{.Architecture}}",
            "--",
            tag,
            optional=True,
        )
        print(tag, info or "not found locally or Docker inaccessible")
    if not args.image:
        images = run(
            "docker",
            "image",
            "ls",
            "--format",
            "{{.Repository}}:{{.Tag}} {{.ID}}",
            optional=True,
        )
        for line in [
            s for s in images.splitlines() if re.search("vllm|ascend|afd-", s, re.I)
        ][:10]:
            print("Local candidate", line.rsplit("/", 1)[-1])
    print("\n[Host network, only relevant with --network host]")
    addresses = run("ip", "-o", "-4", "addr", "show", "up", optional=True)
    print(
        "IPv4 interfaces",
        sorted(
            {
                s.split()[1].split("@")[0]
                for s in addresses.splitlines()
                if len(s.split()) > 1
            }
        ),
    )
    wanted = (
        set(range(7100, 7104)) | set(range(17100, 17104)) | set(range(12499, 12505))
    )
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = [s.split() for s in Path(table).read_text().splitlines()[1:]]
            busy = {
                int(r[1].split(":")[-1], 16)
                for r in rows
                if len(r) > 3 and r[3] == "0A"
            }
            print(table, "listening on planned ports", sorted(wanted & busy))
        except OSError:
            print("No data", table)
    if args.model:
        model_info(args.model.expanduser().resolve())
    else:
        print("\n[Model] Not supplied. Use --model to include checkpoint metadata.")


if __name__ == "__main__":
    main()
