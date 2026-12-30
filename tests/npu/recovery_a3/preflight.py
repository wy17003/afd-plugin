# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""检查实际加载的运行时、端点和完整 Push/Pull 入口。"""

import ctypes
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import acl
import setproctitle  # noqa: F401
import torch
import torch_npu  # noqa: F401
from vllm.tokenizers.deepseek_v4 import DeepseekV4Tokenizer
from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id

from afd_plugin.compat.npu.ops import (
    ensure_afd_async_ops_available,
    ensure_push_graph_recovery_available,
)
from afd_plugin.connectors.npu.async_cam_runtime.backend import (
    CAMBackend,
    select_cam_backend,
)
from afd_plugin.v1.worker.npu.recovery_streams import ensure_host_queue_drained
from tests.npu.recovery_a3.weights import check_checkpoint, check_quantization

if not __debug__:
    raise RuntimeError("预检不支持 python -O")
expected = {
    "vllm": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
    "vllm-ascend": "7dcdb690caf879a17ab07382880d5773f5202e20",
}
for name in (*expected, "torch", "torch-npu", "vllm-afd-plugin"):
    dist = metadata.distribution(name)
    info = json.loads(dist.read_text("direct_url.json") or "{}")
    rev = info.get("vcs_info", {}).get("commit_id")
    if name in expected:
        spec = find_spec(name.replace("-", "_"))
        assert spec and spec.origin, name
        source = Path(spec.origin).resolve().parents[1]
        if (source / ".git").exists():
            rev = subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
            ).strip()
    print(name, dist.version, rev or "未提供源码提交号")
    if name in expected and rev != expected[name]:
        raise RuntimeError(f"{name} 版本偏离固定基线: {rev}")
for name, pin in (("torch", "2.10.0+cpu"), ("torch-npu", "2.10.0.post7")):
    if metadata.version(name) != pin:
        raise RuntimeError(f"{name} requires {pin}")
expected_plugin = "0.0.0+g" + os.environ["AFD_REV"]
if metadata.version("vllm-afd-plugin") != expected_plugin:
    raise RuntimeError(f"Expected the rebuilt temporary checkout: {expected_plugin}")
assert {"afd", "afd_recovery"} <= {
    e.name for e in metadata.distribution("vllm-afd-plugin").entry_points
}
assert callable(acl.rt.stream_abort)
if sys.platform != "linux":
    raise RuntimeError("A3 进程清理需要 Linux pidfd 支持")
pidfd = os.pidfd_open(os.getpid())
try:
    signal.pidfd_send_signal(pidfd, 0)
finally:
    os.close(pidfd)
assert torch.npu.is_available()
assert torch.npu.device_count() == len(os.environ["AFD_E2E_DEVICES"].split(","))
print("网卡及地址", os.environ["HCCL_SOCKET_IFNAME"], os.environ["HCCL_IF_IP"])
with socket.socket() as s:
    s.bind((os.environ["HCCL_IF_IP"], 0))
sdk = Path(os.environ["ASCEND_CANN_PACKAGE_PATH"])
versions = [p for p in (sdk / "version.cfg", sdk / "version.info") if p.is_file()]
text = "\n".join(p.read_text(errors="replace") for p in versions)
print(sdk, text[:500])
if (
    os.environ["CANN"] not in text
    and sdk.resolve().name != "cann-" + os.environ["CANN"]
):
    raise RuntimeError(
        "未从 CANN 实际目录或 version.cfg/info 确认目标版本，请核对基础镜像"
    )
ensure_host_queue_drained()
ensure_afd_async_ops_available()
ensure_push_graph_recovery_available()
if (select_cam_backend(pull=False), select_cam_backend(pull=True)) != (
    CAMBackend.PUSH,
    CAMBackend.PULL,
):
    raise RuntimeError(
        "A3 requires the compact Push and Pull build, not the A5 registered backend"
    )
extension = find_spec("afd_plugin._C_ascend")
if (
    not extension
    or not extension.origin
    or Path(extension.origin).resolve().parent != Path.cwd() / "afd_plugin"
):
    raise RuntimeError(f"Wrong 910C extension: {extension}")
lib = ctypes.CDLL(os.environ["AFD_CUST_OPAPI_LIB_PATH"])
for op in ("aclnnAfdMegaMoeComm", "aclnnAfdMegaMoePullNative"):
    for symbol in (op, op + "GetWorkspaceSize"):
        lib[symbol]
for op in (
    "afd_mega_pull_init",
    "afd_mega_dispatch_send",
    "afd_mega_combine_recv",
    "afd_mega_moe_pull_workspace_size",
    "afd_mega_moe_pull_native",
):
    print(getattr(torch.ops.afd_ascend, op))
family = sys.argv[1]
root = Path("/model")
if family == "w4a8":
    config = json.loads((root / "config.json").read_bytes())
    if config.get("model_type") != "deepseek_v4" or config["num_hidden_layers"] <= 0:
        raise ValueError(f"需要 DeepSeek-V4，实际为 {config.get('model_type')}")
    check_quantization(root)
    files = ("config.json", "quant_model_description.json")
    info = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    }
elif family == "dspark":
    info = check_checkpoint(root)
    config = json.loads(Path("/model/config.json").read_bytes())
    try:
        noise = get_parallel_drafting_token_id(SimpleNamespace(**config))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "DSpark 缺少有效的并行草拟 token ID，请核对原始 config.json"
        ) from exc
    if not 0 <= noise < config["vocab_size"]:
        raise ValueError(f"DSpark 噪声 token 越界: {noise}")
    print("DSpark 并行草拟 token ID", noise)
    tokenizer = DeepseekV4Tokenizer.from_pretrained("/model", local_files_only=True)
    prompt = "17 + 25 ="
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not ids or tokenizer.decode(ids) != prompt or max(ids) >= config["vocab_size"]:
        raise ValueError(f"分词器预检失败: {ids}")
    print("DeepSeek-V4 分词器预检通过", ids)
else:
    raise ValueError(f"Unknown checkpoint family: {family}")
Path("/results/weights.json").write_text(json.dumps(info, indent=2) + "\n")
print("Push、Pull、图恢复和权重预检通过", family, info)
