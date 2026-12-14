# 在 Ascend A3 上用 Docker 验证 AFD 推理与接收取消

首轮只准备 **DeepSeek-V2-Lite**。在同一个容器中依次跑两项实验，共需 3 个可见 NPU 逻辑设备。如果只有 2 个设备或权重还没准备好，可以先单独跑第二项。

| 实验 | 设备与输入 | 通过后能确认什么 |
| --- | --- | --- |
| V2-Lite 推理 | 设备 0、1 跑 Attention，设备 2 跑 FFN，使用本地权重 | 镜像能启动两个服务，同步 CAMP2P 能完成真实推理，结果达到仓库的 GSM8K 冒烟门槛 |
| Async CAM Push 算子 | 复用设备 0、1，使用合成数据，无需模型权重 | 正常 Dispatch/Combine 精度通过，缺少对应发送时，两种接收算子都能响应取消信号并退出 |

**两项都通过后，独立恢复仍待验证。** V2-Lite 在这个分支上使用 `CAMP2pAFDConnector`。[固定槽位恢复](../../docs/configuration.md#fixed-slot-recovery) 需要独立编号的 `CAMAsyncAFDConnector` 和 `async_dp=true`。[NPU 启动校验](../../afd_plugin/compat/npu/feature_validation.py) 要求该路径使用 DeepSeek V4 和分层 W4A8/W8A8 FFN 专家。[V2-Lite 的异步模型路径已移除](../e2e/README.md#dsv4-flash-async-cam-and-pull-megamoe-local-a3-16-npus)。给 V2-Lite 打开 `afd_recovery` 或只改 Connector 名称都无法完成故障替换。

## 1. 在 A3 宿主机构建镜像

从待测分支的干净工作区根目录执行，避免把旧的 `.so` 或 `_cann_ops_custom` 复制进镜像。以下模板读取[安装指南](../../docs/installation.md#ascend-npu-installation)中的 arm64 基础镜像。构建前核对宿主机驱动、固件和镜像内的 CANN 编译环境、[构建依赖](../../pyproject.toml)。仓库的 `docker/Dockerfile.ci` 面向 CUDA。

```bash
set -euo pipefail
REV=$(git rev-parse HEAD)
IMAGE="afd-a3:$REV"
BASE_IMAGE=$(grep -m1 '^quay.io/ascend/vllm-ascend@sha256:' docs/installation.md)
docker build --build-arg BASE_IMAGE="$BASE_IMAGE" --build-arg AFD_REV="$REV" \
  -t "$IMAGE" -f - . <<'DOCKERFILE'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG AFD_REV
LABEL org.opencontainers.image.revision=$AFD_REV
WORKDIR /opt/afd-plugin
COPY . .
RUN SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN="0.0.0+g$AFD_REV" \
    AFD_BUILD_ASCEND_OPS=1 SOC_VERSION=910c \
    python -m pip install -v --no-build-isolation --no-deps -e .
RUN test -f afd_plugin/_cann_ops_custom/vendors/afd-plugin/op_api/lib/libcust_opapi.so
DOCKERFILE
docker image inspect "$IMAGE" --format '{{.Id}} {{.Config.Labels}}'
```

`.dockerignore` 排除了 Git 元数据，因此构建时显式传入提交号。保留镜像 ID、提交号和构建日志。若基础镜像需要手动激活 CANN，在执行安装的同一条 `RUN` 中先加载现场的环境脚本。编译失败时先检查[原生算子构建说明](../../csrc/npu/README.md)。

## 2. 启动一个容器并检查设备

以下命令使用 Bash。按现场 Ascend Docker 配置，在宿主机定义 `A3_RUNTIME_ARGS` 数组，填入已验证的运行时、设备、驱动及共享内存参数。核对映射后再使用下文中的容器内设备号。把 `MODEL_DIR` 改为宿主机上的 `deepseek-ai/DeepSeek-V2-Lite` 权重目录。离线环境需要预先缓存 `openai/gsm8k` 的 `main` 数据集和评测依赖。

```bash
MODEL_DIR=/path/to/DeepSeek-V2-Lite
CACHE_DIR="$HOME/.cache/huggingface"
RESULTS="$HOME/afd-results/$REV/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RESULTS" "$CACHE_DIR"
test -f "$MODEL_DIR/config.json"
docker image inspect "$IMAGE" > "$RESULTS/image.json"
docker run --rm -it "${A3_RUNTIME_ARGS[@]}" \
  -v "$MODEL_DIR:/models/DeepSeek-V2-Lite:ro" \
  -v "$CACHE_DIR:/hf" -e HF_HOME=/hf \
  -v "$RESULTS:/results" -w /opt/afd-plugin \
  --entrypoint /bin/bash "$IMAGE"
```

只跑算子时，跳过权重检查，去掉模型和缓存挂载。进入容器后先激活 CANN，再依次执行后续命令。保持同一个 Bash 会话，日志和报告会写回宿主机的 `$RESULTS`。

```bash
set -eo pipefail
RUN=/results
npu-smi info | tee "$RUN/devices-before.log"
afd_vendor="$PWD/afd_plugin/_cann_ops_custom/vendors/afd-plugin"
export ASCEND_CUSTOM_OPP_PATH="$afd_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$afd_vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export AFD_CUST_OPAPI_LIB_PATH="$afd_vendor/op_api/lib/libcust_opapi.so"
python - <<'PY' | tee "$RUN/preflight.log"
import torch
import torch_npu
import afd_plugin
from afd_plugin.compat.npu.ops import ensure_afd_async_ops_available

print(afd_plugin.__file__, torch.__version__, torch_npu.__version__)
assert torch.npu.is_available()
print("Visible NPUs:", torch.npu.device_count())
ensure_afd_async_ops_available()
PY
```

核对插件从镜像内的 `/opt/afd-plugin` 加载。确认设备空闲，推理至少需要 3 个，算子至少需要 2 个。算子注册检查通过后还要实际执行收发。

## 3. 运行 V2-Lite 2A1F 推理

复用[仓库 E2E 用例](../e2e/models/deepseek_v2_lite/cases.py)的 `afd-eager-2a1f`。这里的 2A1F 指 3 个 Rank。测试程序启动两个 `vllm serve` 服务，Attention 使用 DP2 × TP1，FFN 使用 DP1 × TP1，路由 Gate 在 FFN 侧执行。首轮关闭图模式和 DBO。

先按 [E2E 依赖说明](../e2e/README.md#prerequisites-and-environment)准备环境。若镜像缺少评测包，可在容器内执行下面的安装命令，保留已有运行栈的版本约束。离线时使用对应的本地包源。

```bash
python -m pip list --format=freeze > "$RUN/base-versions.txt"
python -m pip install -c "$RUN/base-versions.txt" \
  'lm_eval[api]==0.4.12' datasets huggingface_hub pytest
python -m pip list --format=freeze > "$RUN/versions.txt"
```

先查看启动计划。默认端口为 Attention `8000`、FFN `8001`、AFD `1239`。若有冲突，在生成计划前设置 `AFD_E2E_API_PORT_BASE` 和 `AFD_E2E_AFD_PORT`。不要给本用例附加恢复插件或角色偏移。

```bash
unset AFD_GSM8K_LIMIT AFD_GSM8K_THRESHOLD
LITE=(python -m tests.e2e.models.deepseek_v2_lite.cases
  --scenario afd-eager-2a1f --model /models/DeepSeek-V2-Lite
  --device-backend npu --devices 0,1,2 --output-path "$RUN/lite")
"${LITE[@]}" --describe > "$RUN/plan.json"
cat "$RUN/plan.json"
```

确认 `effective.deployment.connector` 为 `CAMP2pAFDConnector`，并核对 `commands` 中的两个启动命令。`--describe` 只生成计划，`execution.status=not_started` 是预期结果。然后运行同一用例。

```bash
"${LITE[@]}" 2>&1 | tee "$RUN/lite.log"
python - "$RUN/lite/run.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
print(report["execution"], report["cleanup"], report.get("shutdown"))
assert report["acceptance_passed"] is True
assert report["cleanup"]["status"] == "passed"
PY
npu-smi info | tee "$RUN/devices-after-lite.log"
```

默认 GSM8K 采用 8-shot、前 7 题，exact match 门槛为 0.25，至少答对 2 题。失败时查看 `lite/run.json`、`lite/attention.log` 和 `lite/ffn.log`。单独记录退出方式和清理结果，强制清理成功不能计作正常退出。确认服务进程已退出、端口和设备已释放后再复用设备。

## 4. 单独验证 Push 接收取消

使用[两设备算子测试](README.md#push-receive-cancellation)，每个命令独立启动一个 Attention Rank 和一个 FFN Rank。普通 BF16 与取消 BF16 使用相同的量化配置，最后一条可选命令覆盖非量化 FP16。

```bash
run_push_check() {
  ASCEND_RT_VISIBLE_DEVICES=0,1 TASK_QUEUE_ENABLE=0 \
    timeout --kill-after=30s 300s torchrun --standalone --nproc_per_node=2 \
    tests/npu/afd_async_precision.py --attn-ranks 1 --moe-ranks 1 --tp-size 1 "$@"
}
run_push_check --dtype bf16 --dynamic-quant 1 \
  --output "$RUN/normal.json" 2>&1 | tee "$RUN/normal.log"
run_push_check --dtype bf16 --dynamic-quant 1 --cancel-receives \
  --output "$RUN/cancel-bf16.json" 2>&1 | tee "$RUN/cancel-bf16.log"
run_push_check --dtype fp16 --dynamic-quant 0 --lengths 64 --capacity 64 \
  --cancel-receives --output "$RUN/cancel-fp16.json" 2>&1 | tee "$RUN/cancel-fp16.log"
npu-smi info | tee "$RUN/devices-after-push.log"
```

每份报告都应有 `status=passed` 和 `cleanup_complete=true`。带 `--cancel-receives` 的报告还要检查 `cancellation` 数组里两个 Rank 的 `cancelled` 字段，分别为 `dispatch_recv` 和 `combine_recv`。超时、报告缺失或设备被遗留进程占用都要保留日志排查。

测试先用有效发送验证数值，再省略对应发送，确认接收仍在等待后写入取消字。Attention 检查取消后的输出清零，FFN 丢弃本轮无效元数据。两个进程始终存活。这项实验没有覆盖对端退出、在途 Send、Worker 的 `stream_abort` 或新旧 HCCL 组的切换。

## 附录　后续独立恢复验收（首轮跳过）

此阶段需要支持 Async CAM Push 的模型及权重。先确认[兼容范围](../../docs/support.md)和[恢复配置](../../docs/configuration.md#fixed-slot-recovery)，再按[独立编号配方](../../recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash/README.md#independently-numbered-services)规划资源。若后续仍选用 V2-Lite，须先补齐异步模型和 FFN 执行路径。以下是待执行的实验设计，四容器编排、故障注入及逐 Rank 采集需另行准备。

由宿主机脚本模拟 Motor 的编排，实际请求经过 HTTP、EngineCore、Executor 和 Worker。管理接口没有插件级鉴权，将 `/afd/*` 限制在隔离的测试网络内。四端及替换端使用相同镜像和模型版本。先关闭投机解码。

### 四服务冷启动

这里的 2A2F 指四个服务，每个服务有两个本地 DP Rank，合计 4 个 Attention Rank 和 4 个 FFN Rank。表中的设备编号指示例宿主机可见的 NPU 逻辑设备，实际要核对容器重映射和故障隔离边界。

| 槽位 | instance_id | 设备 | HTTP / DP RPC | 本地 DP | 角色偏移 | CAM 全局 Rank |
| --- | ---: | --- | --- | --- | --- | --- |
| A0 | 10 | 0,1 | 7100 / 17100 | 0,1 | dp_rank_offset=0 | 0,1 |
| A1 | 11 | 2,3 | 7102 / 17102 | 0,1 | dp_rank_offset=2 | 2,3 |
| F0 | 16 | 4,5 | 7101 / 17101 | 0,1 | ep_rank_offset=0 | 4,5 |
| F1 | 17 | 6,7 | 7103 / 17103 | 0,1 | ep_rank_offset=2 | 6,7 |

- 公共参数使用 `--api-server-count 1 --enforce-eager --tensor-parallel-size 1 --data-parallel-size 2 --data-parallel-size-local 2`，本地 uni 或 mp 执行器，每个 EngineCore 一个 Worker。四端使用 MRV2，关闭 DBO、ubatching 和原生 vLLM FT。FFN 也保留 API 前端。
- `VLLM_USE_V2_MODEL_RUNNER=1`、`TASK_QUEUE_ENABLE=0`。先跑一次关闭恢复的推理对照组，再启用恢复。对照组用 `VLLM_PLUGINS=ascend,afd`，恢复组四端都用 `VLLM_PLUGINS=ascend,afd,afd_recovery`。核实现场实际插件名，避免启动脚本覆盖。使用配方的 W4A8 eager 配置，初始建议 MBT 512、上下文 4096、并发上限 4，并为存活 Rank 同时持有两块 HCCL 窗口留出显存。
- 四端 `afd` 共用 `connector=CAMAsyncAFDConnector`、`async_dp=true`、`compute_gate_on_attention=true`、`num_attention_ranks=4`、`num_ffn_ranks=4`、`connector_extra_config={"dynamicQuant":1,"attn_ranks_per_dp":1}`。按表填本端 `role` 和一种偏移。初次 Store 用 A0 所在主机可达地址和端口 12499，冷启动省略 `change_id`。
- 先提交四端启动任务再等就绪。记录每个服务容器 ID、EngineCore 和 Worker 的宿主机 PID 及启动时间、显存和启动各阶段耗时。恢复组需核实四个服务均已注册管理接口，FFN 接收循环工作。向两个 Attention 各发同一批固定请求，保存 prompt、token ID、完成原因与耗时，并确认路由覆盖两个 FFN 服务。
- 恢复组的四个服务初次启动时显式填入同一个 `control_timeout_s`。代码默认 30 秒。先根据冷启动实测设置足够覆盖替换加载、建组、回收与 Probe 的有限调试预算，记录原始耗时。默认值能否达标单独测。恢复期间，存活端从接受拓扑请求开始计时，替换端的阶段计时与之独立。另加宿主机总超时看门狗，避免底层调用挂住却被 API 超时掩盖。

### 替换 F1

第一次无在途用户请求，FFN 接收循环照常运行。完成后重新构造同样的初始条件，在两个 Attention 持续生成时重复。故障只作用于专用实验环境中已核对身份的 F1 测试容器，关闭自动重启。保留容器退出记录和日志。

1. 测试脚本停止分配新请求，记录在途请求 ID、故障时间和四端进程身份。模拟突发故障时，先使 F1 容器退出，随即关闭外部流量。确认旧 F1 的两个 Rank 已退出并释放目标设备。
2. 生成新 UUID 和未使用的 Store 端口，如 A0 地址的 12502。用原镜像、原 F1 偏移 2、原设备和原 HTTP 端口重建 F1，在其启动配置 `afd` 中设置本轮 `change_id`、新 `host` 和 `port`。只重建该容器，单纯重启旧容器会沿用旧配置。
3. 协调替换进程启动和三端 POST，使启动加载与恢复预算匹配。向 A0、A1、F0 **并行**下发 `POST /afd/topology`，不要等待替换容器先 ready。替换端会加入同一新组，等待存活方参与。不给替换端发送本轮 POST。
4. 记录各端 HTTP 响应。首次接受为 202，存活端阶段为 `prepare → rebuild`，替换端为 `startup`。连续查询四端 `GET /afd/changes/{change_id}`。替换前端启动前可能尚不可达，须在总预算内重试和记录。对 pending 的存活 Attention 发一条探测请求，应返回 503。
5. 四端对同一 UUID 均返回 `status=ready` 后，重新向 A0 和 A1 分别发小流量请求，验证业务后再放开外部路由。任一端失败、超时、进程意外变化或结果异常时，保持停流并保存现场。`/health`、HTTP 202 和单端 ready 均不足以恢复全组流量。

#### F1 替换时发给 A0 的示例请求

将示例地址替换为 A0 所在主机实际可达的通信地址。每轮均使用新 UUID 和新 Store 端口。

```json
{
  "change_id": "4ff3de0f-c22f-495e-9470-432cf18bf696",
  "previous_change_id": null,
  "attention": [{"instance_id": 10, "ranks": 2}, {"instance_id": 11, "ranks": 2}],
  "ffn": [{"instance_id": 16, "ranks": 2}, {"instance_id": 17, "ranks": 2}],
  "replacement": 17,
  "store_endpoint": {"host": "192.0.2.10", "port": 12502},
  "afd": {"role": "attention", "dp_rank_offset": 0}
}
```

发给 A1 时只把 `afd` 改成 `{"role":"attention","dp_rank_offset":2}`，发给 F0 时改成 `{"role":"ffn","ep_rank_offset":0}`。`replacement` 使用实例 ID 17。下一轮的 `previous_change_id` 填上一轮四端都成功的 UUID。下一轮若替换 A0，原 F1 也属于本轮存活方。

#### 对照代码定位失败阶段

| 现象 | 重点检查 | 需要保留的证据 |
| --- | --- | --- |
| 首次请求未获 202 | 插件注册、旧轮次 ID、目标实例、偏移和 Store 端口 | 三份请求体、HTTP 码和响应 |
| 停在 prepare | 输入线程分发、Worker 控制线程、输出截断、取消字、旧执行流 abort、设备同步及主循环 pause | 各 Rank 的 ACCEPTED、PREPARED、同步完成时间、主循环处理 barrier 的时间 |
| 停在 rebuild 或 startup | 新旧 HCCL 窗口是否重叠、旧组销毁、接收线程重启、每个 A 的 Dispatch/Combine 和全员 phase | 各 Rank 的组名、窗口范围、建组与销毁起止、首个失败码和设备时间线 |
| 四端 ready 但新请求失败 | 路由偏移、专家权重分片、存活方旧状态、旧流或迟到写入 | 模型版本、请求 ID、token、实际命中的 FFN Rank、显存及运行时错误 |

HTTP 只公开粗粒度状态。上述内部时间点需要用可用日志、测试专用观测点或 profiler 补齐。不能把缺失的内部事件直接记作成功。

### 专项用例和判定

| 用例 | 故障时机 | 通过条件 |
| --- | --- | --- |
| R1 | F1 空载时退出，FFN 在等 Dispatch | 仅替换 F1，存活 FFN 退出旧接收循环，重建后两个 A 均恢复推理 |
| R2 | F1 在两个 A 正在生成时退出 | 存活 A 的未完成请求有明确终止，旧输出不混入新轮次，两个 A 均可继续处理新请求 |
| R3 | A1 在生成时退出 | 已退出 A1 的客户端可观察到断连。存活 A0 的旧请求正常收口或终止，F0/F1 能够恢复 |
| R4 | 替换承载 CAM Rank 0 的 A0 | 新 A0 用新端口承担新组 rendezvous。记录旧 Store 消失对其他 Rank 的影响，观察新组能否建成 |
| S1 | A 的 `dispatch_send` 正在写入 F1 时停止 F1 | 对应旧写入能完成或被运行时终止，设备同步返回。新组完成收发、推理和正确性检查后方可判恢复成功 |
| S2 | F 的 `combine_send` 正在写入 A1 时停止 A1 | 同 S1，重点排查旧返回数据污染新请求 |
| N1 | 重投相同拓扑，再用同一 ID 改动端口或成员 | 相同请求幂等且不重复建组，冲突返回 409。未知 UUID 查询返回 404 |
| N2 | 不启动替换容器，单独使用有限的短超时 | 在预算到期后观察到 failed，失败端拒绝新推理，全组不恢复路由。额外检查底层线程是否仍挂住 |
| R5 | 同一批进程连续替换 F1 → A1 → F1，按需扩到 10 轮 | 每轮用新 Store、正确前驱 ID。存活端无重启，旧组不重复销毁，稳定负载下无持续增长的显存或残留进程 |

**如何验证 Send 的风险**　先在两个设备上做可控的单向重复写入实验。发送端与接收端分属两个独立容器，控制器在容器外，避免一个 torchrun 父进程连带结束存活端。单独触发两个方向的发送，扩大合法数据规模或重复次数，捕获发送前后设备事件、目标 Rank 和故障时间，并用算子时间线及可用的 DMA 记录确认重叠。下一步再在四服务中复现，观察实际 Worker 的 `stream_abort` 和 `synchronize_device`。这两个方向需要补充定向测试和观测。仅凭 CPU 已返回、发送事件未完成或随机杀容器，只能记为并发故障，不能声称命中在途 DMA。若运行时只返回错误且不能恢复，归为可控失败，不能计入恢复成功率。

**输出验收**　固定模型、采样参数、输入、生成长度和两端的请求顺序。建议选择短问答、长 prefill、多 token decode 三类输入。先做 `temperature=0`、固定 seed 的串行基线，重复跑以确定稳定性。重建后先在每个 A 上回放相同请求，再跑并发。比较稳定样例的 token ID，其他样例核对预先定义的答案、结束原因及长度。有差异保留样例排查。恢复 Probe 只判断 HCCL 收发是否完成，精度核对放在外部测试中。

**现场记录**　每轮单独保存镜像 ID、实际启动参数、设备与进程映射、请求及响应、四端时间线、日志、监控与清理结果。统计从故障到四端 ready、从首次 POST 到四端 ready、从故障到两个 A 均有成功推理的耗时。单列权重加载、取消、建组、旧组销毁、Probe 和显存峰值。区分“恢复成功”“可控失败”“挂死或需强制清理”“目标时机未命中”。失败后保留现场，按分配范围清理本次实验容器、检查 PID、端口与设备，再从干净冷启动继续。
