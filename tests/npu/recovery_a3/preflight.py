# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""检查实际加载的运行时、端点和完整 Push/Pull 入口。"""

import ctypes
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
from afd_plugin.v1.worker.npu.recovery_streams import ensure_host_queue_drained
from tests.npu.recovery_a3.weights import check_quantization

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
    if name in expected and rev and rev != expected[name]:
        raise RuntimeError(f"{name} 版本偏离固定基线: {rev}")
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
family = sys.argv[1] if len(sys.argv) > 1 else ""
if family == "online":
    print("P0/P1 运行时预检通过，使用合成 W4A8 权重")
    sys.exit(0)
precision = "W8A8" if family == "w8a8" else "W4A8"
if not family:
    check_quantization(Path("/model"), precision)
else:
    config = json.loads(Path("/model/config.json").read_bytes())
    if family == "dspark":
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
print("Push、Pull、图恢复和权重预检通过", precision)
