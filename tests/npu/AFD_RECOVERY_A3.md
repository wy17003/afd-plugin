# 在 A3 上验证 DeepSeek-V4-Flash 的 AFD 独立恢复

**验收目标是只重启故障服务，让其余三个服务继续用原来的进程和权重完成推理。** 在一个 Docker 容器里启动 A0、A1、F0、F1，强制结束 F1。在原位置重新启动 F1，四个服务重建 HCCL 通信组。最后让两个 Attention 服务分别回答冷启动时的同一道题。

本文使用 DeepSeek-V4-Flash **W4A8**、Async CAM **Push**、TP1、Eager。关闭 DBO、ubatching、投机解码和 vLLM 原生容错。成员数和每个服务的 Rank 数保持不变。

**第一次上机只做前三项。** 先按第 1、2 节准备环境。每一项通过后再往下走。

| 顺序 | 操作 | 这一步回答的问题 |
| --- | --- | --- |
| 第 3 节 · B2 | 用两个逻辑设备测试接收取消，不加载模型 | 对端没有发送数据，等待中的算子能退出吗？ |
| 第 4 节 · B1 | 启动四个服务，分别向两个 Attention 发请求 | 注入故障前，模型和通信都能正常工作吗？ |
| 第 5 节 · R1 | 没有用户请求时停止并替换 F1 | 另外三个服务能保留原进程并恢复推理吗？ |
| 第 6 节 · 后续验证 | 生成中替换、连续替换、替换失败和专项检查 | 旧请求能终止吗？失败时能保持停流吗？ |

> [已有 A3 记录](../../docs/support.md#tested-runtime-matrix)覆盖四服务冷启动。本文是待执行的故障验证方案。下文的 Bash 函数在当前终端定义，手动完成 Motor 的编排工作。仓库尚无一键故障注入脚本。

## 1. 先分清服务、进程和设备

一个容器内启动四次 `vllm serve`。每个服务都有自己的 API 前端、EngineCore 和 Worker。一个服务可能包含多个进程。这里的 **2A2F 指四个服务**，每个服务用两个本地 DP Rank，合计使用 8 个 NPU 逻辑设备。

| 服务 | 实例 ID | 设备 | HTTP / DP RPC 端口 | 角色内偏移 | CAM 全局 Rank |
| --- | ---: | --- | --- | --- | --- |
| A0 | 10 | 0,1 | 7100 / 17100 | `dp_rank_offset=0` | 0,1 |
| A1 | 11 | 2,3 | 7102 / 17102 | `dp_rank_offset=2` | 2,3 |
| F0 | 16 | 4,5 | 7101 / 17101 | `ep_rank_offset=0` | 4,5 |
| F1 | 17 | 6,7 | 7103 / 17103 | `ep_rank_offset=2` | 6,7 |

A0 和 A1 各自接收用户请求。两者都可以把专家计算分给 F0 和 F1。由 A0 的 CAM Rank 0 建立 Store，四个服务通过它协调建组，初始端口为 `12499`。每个服务的本地 DP 都从 0 开始，偏移量用来区分同一角色的不同服务。

```text
一次 MoE 计算            Attention                  FFN
等候请求                                           dispatch_recv 等待数据
收到请求                计算路由，dispatch_send  ──► 接到数据，执行专家计算
等待专家结果            combine_recv           ◄── combine_send
继续下一层              合并结果                   再次进入 dispatch_recv
```

**为什么空载也能测恢复？** [FFN Worker](../../afd_plugin/v1/worker/npu/ffn_worker.py) 初始化时启动接收线程。没有新请求时，[接收算子](../../csrc/npu/ascend_kernels/afd_async_dispatch_recv/op_kernel/afd_async_dispatch_recv.h)会轮询通信窗口。F1 退出后，仍在运行的 F0 需要取消旧接收，才能切换到新组。观察对象是存活的 F0。

## 2. 准备镜像和容器

### 在宿主机构建

使用当前功能分支的干净工作区，在仓库根目录用 Bash 执行。先按[安装指南](../../docs/installation.md#ascend-npu-installation)核对 arm64 基础镜像、驱动、固件、CANN 编译环境和[构建依赖](../../pyproject.toml)。清理构建上下文中的旧算子产物，保证 Python 绑定和 CANN 算子来自同一提交。

<details>
<summary>展开构建命令（已有本次提交的镜像可跳过）</summary>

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

`.dockerignore` 排除了 Git 元数据，所以构建时传入提交号。若基础镜像需要手动加载 CANN 环境，在安装插件的同一条 `RUN` 中先加载环境脚本。

</details>

### 在宿主机启动一个容器

把 `MODEL_DIR` 改为可信的本地 W4A8 权重目录。使用现场验证过的 Ascend Docker 参数，将运行时、设备、驱动和共享内存选项放在 Bash 数组 `A3_RUNTIME_ARGS` 中。下文假设容器内能访问设备 0 至 7。使用独占测试环境，管理接口限于容器内回环地址。

```bash
IMAGE="afd-a3:$(git rev-parse HEAD)"
MODEL_DIR=/path/to/DeepSeek-V4-Flash-W4A8
RESULTS="$HOME/afd-results/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RESULTS"
test -f "$MODEL_DIR/config.json"
docker image inspect "$IMAGE" > "$RESULTS/image.json"
docker run --rm --init -it "${A3_RUNTIME_ARGS[@]}" \
  -v "$MODEL_DIR:/model:ro" -v "$RESULTS:/results" \
  -w /opt/afd-plugin --entrypoint /bin/bash "$IMAGE"
```

### 在容器中检查环境

后续命令在**同一个 Bash 终端**执行。先加载 CANN 环境。将 `LOCAL_IP` 和 `INTERFACE` 改为容器内实际可用的通信地址和网卡。检查 `npu-smi info` 的设备映射和空闲显存。恢复期间存活 Rank 会同时持有新旧两个 HCCL 窗口。

```bash
set -o pipefail
set +m
RUN=/results
LOCAL_IP=192.0.2.10    # 换成本机通信 IP
INTERFACE=eth0         # 换成对应网卡
command -v vllm jq curl setsid ps timeout torchrun
npu-smi info | tee "$RUN/devices-before.log"
export HCCL_SOCKET_IFNAME="$INTERFACE" GLOO_SOCKET_IFNAME="$INTERFACE"
export TP_SOCKET_IFNAME="$INTERFACE" HCCL_IF_IP="$LOCAL_IP"
export TASK_QUEUE_ENABLE=0 VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS=ascend,afd,afd_recovery VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export HCCL_BUFFSIZE=256 LCCL_BUFFER_SIZE=408 OMP_NUM_THREADS=4
OPP="$PWD/afd_plugin/_cann_ops_custom/vendors/afd-plugin"
export ASCEND_CUSTOM_OPP_PATH="$OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$OPP/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export AFD_CUST_OPAPI_LIB_PATH="$OPP/op_api/lib/libcust_opapi.so"
python - <<'PY'
import torch
import torch_npu
from afd_plugin.compat.npu.ops import ensure_afd_async_ops_available

assert torch.npu.is_available()
print("Visible NPUs", torch.npu.device_count())
ensure_afd_async_ops_available()
PY
```

若缺工具或算子注册失败，先补齐环境。容器内 `/results` 对应宿主机 `$RESULTS`。每次冷启动都使用新的结果目录。

## 3. 先验证接收算子可以退出（B2）

先用设备 0 和 1 跑[无权重算子测试](README.md#push-receive-cancellation)。它先正常收发并检查数值，再故意省略两侧的发送。确认两个接收都在等待后，测试程序写入取消信号。两个 Rank 全程存活。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 timeout --kill-after=30s 300s \
  torchrun --standalone --nproc_per_node=2 tests/npu/afd_async_precision.py \
  --attn-ranks 1 --moe-ranks 1 --tp-size 1 --dtype bf16 --dynamic-quant 1 \
  --cancel-receives --output "$RUN/cancel.json" 2>&1 | tee "$RUN/cancel.log"
jq -e '.status == "passed" and .cleanup_complete == true and
  ([.cancellation[].cancelled] | sort) == ["combine_recv","dispatch_recv"]' "$RUN/cancel.json"
```

**通过条件**是测试退出码为 0、`jq` 返回 `true`，且两个设备均已释放。Attention 的取消输出应清零，FFN 丢弃无效元数据。超时或报告缺失时先排查算子，暂停后续故障实验。此处还没有覆盖服务退出和 HCCL 重建。

## 4. 启动四个服务，保存推理基线（B1）

以下示例沿用[独立编号配方](../../recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash/README.md#independently-numbered-services)的 TP1 布局，启用[固定槽位恢复](../../docs/configuration.md#fixed-slot-recovery)。冷启动四端都加载 `afd_recovery`，都不填 `change_id`。在替换 F1 时，只有新 F1 的启动配置填这个字段。

<details>
<summary>展开并执行一次，定义服务参数和启动函数</summary>

`slot` 按第 1 节的表设置参数。`start_service` 为每个服务单独创建 Linux 进程组，用于只终止目标服务。`BUDGET` 是恢复超时秒数，示例值只用于调试。存活服务从接受 POST 开始计时，所以预算要覆盖新 F1 加载权重、建组和通信探测的时间。替换端在加载权重后才开始自己的建组计时。

```bash
BUDGET=900
export BATCH_SIZE_FACTOR=0.00390625
slot() {
  case "$1" in
    A0) devices=0,1; api=7100; offset=0; instance=10 ;;
    A1) devices=2,3; api=7102; offset=2; instance=11 ;;
    F0) devices=4,5; api=7101; offset=0; instance=16 ;;
    F1) devices=6,7; api=7103; offset=2; instance=17 ;;
    *) return 1 ;;
  esac
  if [[ "$1" == A* ]]; then
    backend=allgather_reducescatter
    assignment="{\"role\":\"attention\",\"dp_rank_offset\":$offset}"
  else
    backend=flashinfer_all2allv
    assignment="{\"role\":\"ffn\",\"ep_rank_offset\":$offset}"
  fi
}

start_service() {
  local name=$1 store=$2 change=${3:-} config log
  slot "$name" || return 1
  log="$RUN/$name.${change:-cold}"
  config=$(jq -cn --argjson slot "$assignment" --arg ip "$LOCAL_IP" \
    --argjson port "$store" --arg change "$change" --argjson timeout "$BUDGET" '
    {enable_cpu_binding:false,enable_force_eplb:false,multistream_dsv4_dsa_overlap:false,
     afd:($slot + {
       connector:"CAMAsyncAFDConnector",async_dp:true,host:$ip,port:$port,
       num_attention_ranks:4,num_ffn_ranks:4,compute_gate_on_attention:true,
       connector_extra_config:{dynamicQuant:1,attn_ranks_per_dp:1},
       control_timeout_s:$timeout,afd_process_group_timeout_s:900
     } + (if $change == "" then {} else {change_id:$change} end))}') || return 1
  echo "$config" > "$log.json"
  ASCEND_RT_VISIBLE_DEVICES="$devices" setsid vllm serve /model \
    --host 127.0.0.1 --port "$api" --data-parallel-rpc-port "$((api+10000))" \
    --served-model-name dsv4 --api-server-count 1 --enforce-eager \
    --tensor-parallel-size 1 --data-parallel-size 2 --data-parallel-size-local 2 \
    --enable-expert-parallel --all2all-backend "$backend" --seed 1024 \
    --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 4 \
    --block-size 128 --gpu-memory-utilization 0.85 --quantization ascend \
    --attention_config.indexer_kv_dtype int8 --tokenizer-mode deepseek_v4 \
    --trust-remote-code --no-enable-prefix-caching --enable-chunked-prefill \
    --no-disable-hybrid-kv-cache-manager --additional-config "$config" \
    </dev/null > "$log.log" 2>&1 &
  echo "$!" > "$RUN/$name.pid"
}
```

</details>

启动时四个服务要一起参与建组。先提交四个后台任务，再等待就绪。

```bash
for name in A0 A1 F0 F1; do start_service "$name" 12499; done
tail -n 10 "$RUN"/*.cold.log
```

模型加载完成后逐个检查。若仍在加载，查看各自的 `*.cold.log`，不要重复执行启动命令。`/health` 应返回 200。用未使用过的 UUID 查询，四端都应返回 `404` 和 `Unknown AFD change`。若返回通用的 `Not Found`，检查恢复插件是否注册。

```bash
for port in 7100 7102 7101 7103; do
  curl -sS -m 5 -w " $port health %{http_code}\n" "http://127.0.0.1:$port/health"
  curl -sS -m 5 -w " $port change %{http_code}\n" \
    "http://127.0.0.1:$port/afd/changes/00000000-0000-0000-0000-000000000000"
done
```

用固定请求在 A0、A1 各跑两次。确认都有可读结果、答案为 42，记录同一端两次结果是否稳定。保存进程树，后续用 PID 和启动时间识别原进程。

```bash
snapshot() {
  ps -eo pid,ppid,pgid,sid,lstart,args --forest > "$RUN/$1.ps"
  npu-smi info > "$RUN/$1.npu"
}
ask() {
  curl -fsS --max-time 120 "http://127.0.0.1:$1/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"dsv4","prompt":"17 + 25 =","max_tokens":32,"temperature":0,"seed":7}' |
    tee "$RUN/$2-$1.json" | jq -e '.choices[0] | {text,finish_reason}'
}
for port in 7100 7102; do ask "$port" base1; ask "$port" base2; done
snapshot before
```

若任一端失败，先修复冷启动。保留真实基线结果，单题只用于快速判断服务是否还能回答。正式验收再加入长输入和多 Token 生成，并确认请求覆盖 F0、F1。

## 5. 第一次故障，空载替换 F1（R1）

这一轮不发送推理请求。先看懂三个动作，再执行命令。

| 谁 | 要做什么 | 观察什么 |
| --- | --- | --- |
| 测试人员 | 终止旧 F1，在同一槽位启动新 F1 | 只有 F1 的进程身份变化 |
| A0、A1、F0 | 接受 `POST /afd/topology`，停止旧工作并重建通信组 | `prepare` 期间能退出旧算子，`rebuild` 期间能加入新组 |
| 新 F1 | 从启动配置读取本轮 UUID 和新 Store，直接加入 | `startup` 完成，无需接收本轮 POST |

### 5.1 确认目标进程组，停止旧 F1

只在专用测试容器执行。先核对下方输出和 `before.ps`。F1 的进程组必须只包含 F1，且包含它的 EngineCore 和 Worker。若某个子进程创建了独立进程组，先查明归属，停止本例。只杀 API 父进程可能让旧 Rank 继续占用设备。

```bash
VICTIM=F1
leader=$(cat "$RUN/$VICTIM.pid")
snapshot "before-$leader"
ps -eo pid,ppid,pgid,sid,args | awk -v g="$leader" 'NR==1 || $3==g'
```

确认无误后，向这个测试进程组发送 `SIGKILL`，模拟异常退出。下方检查确保记录的 PID 仍是该组的组长。

```bash
if [[ "$leader" =~ ^[1-9][0-9]+$ && "$leader" -gt 1 &&
      "$(ps -o pgid= -p "$leader" | tr -d ' ')" == "$leader" ]]; then
  date -Ins | tee "$RUN/$VICTIM-$leader-fault.time"
  kill -KILL -- "-$leader"
else
  echo "进程组不匹配，未注入故障。停止本轮并核对 PID。" >&2
fi
snapshot "stopped-$leader"
```

**暂停核对。** 旧 F1 的两个 Rank 都要退出，设备 6、7 释放，端口 7103 和 17103 空闲。回收可能有延迟。确认设备回收后再继续。若始终有残留，或其他服务也已退出，保留现场并判本轮失败。

### 5.2 启动替换服务，并行通知三个存活服务

示例将 Store 从 `12499` 换到 `12502`，执行前确认新端口空闲。每轮都生成新的 `change_id`。第一轮的 `previous_change_id` 是 `null`。`replacement=17` 指 F1 的实例 ID。发给三个存活服务的成员表相同，`afd` 填**接收方自己**的角色和偏移。

```bash
PREVIOUS=""    # 仅首次恢复为空
STORE=12502
CHANGE=$(python -c 'import uuid; print(uuid.uuid4())')
ROUND="$RUN/$CHANGE"
mkdir "$ROUND"
slot "$VICTIM"
jq -n --arg id "$CHANGE" --arg prev "$PREVIOUS" --argjson victim "$instance" \
  --arg host "$LOCAL_IP" --argjson port "$STORE" '
  {change_id:$id,previous_change_id:(if $prev=="" then null else $prev end),
   attention:[{instance_id:10,ranks:2},{instance_id:11,ranks:2}],
   ffn:[{instance_id:16,ranks:2},{instance_id:17,ranks:2}],
   replacement:$victim,store_endpoint:{host:$host,port:$port}}' > "$ROUND/target.json"

notify_survivors() {
  local name pid
  local jobs=()
  date -Ins > "$ROUND/submitted.time"
  for name in A0 A1 F0 F1; do
    [[ "$name" == "$VICTIM" ]] && continue
    slot "$name" || return 1
    jq --argjson local_slot "$assignment" '. + {afd:$local_slot}' \
      "$ROUND/target.json" > "$ROUND/$name.request.json" || return 1
    curl -sS -m 10 -w " $name HTTP %{http_code}\n" \
      -H 'Content-Type: application/json' --data-binary "@$ROUND/$name.request.json" \
      "http://127.0.0.1:$api/afd/topology" > "$ROUND/$name.response" &
    jobs+=("$!")
  done
  for pid in "${jobs[@]}"; do wait "$pid"; done
  cat "$ROUND"/*.response
}
```

下面两行一起执行。**不能先等新 F1 就绪**，它需要三个存活服务参与建组。只等待三个 HTTP 请求返回，不能用不带参数的 `wait` 等待所有后台服务。

```bash
start_service "$VICTIM" "$STORE" "$CHANGE"
notify_survivors
```

在 `$ROUND` 中应看到 A0、A1、F0 的请求和响应文件。核对三份 `afd` 分别为 Attention 偏移 0、Attention 偏移 2、FFN 偏移 0。首次提交应收到三份 HTTP 202。此时三个存活方刚接受恢复任务。若 A0 仍为 `pending`，执行 `ask 7100 "pending-$CHANGE"` 应看到 curl 报 HTTP 503。替换服务加载权重期间 HTTP 可能暂时不可达。

### 5.3 四端是否真的恢复

每隔几秒执行一次下方查询。每次查看同一个 `change_id`。若任一端报告 `failed`、超过本轮预算还未就绪，或存活服务失联，停止发流并保存日志。记录从故障到恢复的总时间，单独记录从提交 POST 到四端就绪的时间。

```bash
date -Ins | tee -a "$ROUND/status.log"
for port in 7100 7102 7101 7103; do
  curl -sS -m 5 -w " $port HTTP %{http_code}\n" \
    "http://127.0.0.1:$port/afd/changes/$CHANGE"
done | tee -a "$ROUND/status.log"
```

**只有四端都返回本轮的 `status=ready` 后**，才向 A0、A1 回放基线请求。恢复 Probe 只验证 HCCL 收发，推理结果需要单独检查。

```bash
for port in 7100 7102; do ask "$port" "$CHANGE"; done
snapshot "$CHANGE"
```

| 验收项 | 通过条件 |
| --- | --- |
| 独立替换 | 对比 `before-$leader.ps` 和 `$CHANGE.ps`。A0、A1、F0 的 EngineCore 和 Worker PID、启动时间均不变。新 F1 占用原设备。 |
| 通信恢复 | 四端同一轮 ready。检查各 Rank 日志或设备时间线，确认旧接收结束，新旧 HCCL 窗口不重叠，旧组只销毁一次。 |
| 推理恢复 | 两端都能完成新请求。核对答案、结束原因和稳定样例的输出。旧请求的结果不得混入新请求。 |

HTTP 状态不包含旧组释放细节。日志不足时，将这项标为“缺少证据”，补采 profiler 或逐 Rank 记录。`/health` 返回 200 不能代替以上验收。

## 6. 加入在途请求和异常情况

除 R5 外，建议各用例从一次新的冷启动开始。复用第 5 节的流程，按下表更换目标和触发时机。更换目标后按第 1 节的表核对设备、端口和存活方。这里的“存活”按每轮故障前的进程身份判断。

| 用例 | 改动哪一步 | 重点观察 |
| --- | --- | --- |
| R2 生成时替换 F1 | 两个 A 都在输出 Token 时终止 F1 | 等待 `combine_recv` 的 A 能退出，未完成的旧请求有明确终点，两个 A 均恢复推理 |
| R3 生成时替换 A1 | 将 `VICTIM` 改为 `A1` | A1 客户端可能断连。A0 能结束旧请求，两个 F 能退出旧循环并服务新请求 |
| R4 替换 A0 | 将 `VICTIM` 改为 `A0` | 旧 Store 随 Rank 0 消失。新 A0 用新端口建 Store，其余服务不重启 |
| R5 连续替换 | 同一批服务依次替换 F1、A1、F1，再扩到 10 轮 | 每轮都重新验证推理，记录显存、线程和进程数，检查资源是否持续增长 |
| R6 缺少替换服务 | 在定义启动函数后、冷启动前调短 `BUDGET`。停止 F1 后跳过 `start_service`，生成目标文件并执行 `notify_survivors` | 存活端应在预算内进入 `failed`，拒绝推理。检查底层线程有无卡死，禁止恢复流量 |

### R2 和 R3 如何确认故障发生在生成期间

在第 5.1 节核对完进程组后、发送信号前，启动两个长请求。先确认两份日志都出现非空生成文本，且两个请求仍在进行，再终止目标服务。若请求已结束，本轮未命中目标时机。

```bash
for port in 7100 7102; do
  curl -sS -N --max-time 300 "http://127.0.0.1:$port/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"dsv4","prompt":"Count from 1 to 1000.","stream":true,"max_tokens":1024,"ignore_eos":true}' \
    > "$RUN/stream-$port.log" 2> "$RUN/stream-$port.err" &
done
tail -n 3 "$RUN"/stream-*.log
```

检查流式响应的结束原因和客户端错误。等到客户端超时才断开，不能证明旧请求被正确终止。

### R5 如何开始下一轮

四端就绪且推理复查通过后，用 `PREVIOUS=$CHANGE` 保存上一轮 UUID，再生成新 UUID。换一个未用过的 Store 端口。第 5.2 节不能再清空 `PREVIOUS`。每轮重新读取目标服务的 PID 文件，单独保存故障前后的进程和设备快照。

### 三项专项检查

- **S1、S2 发送中断。** 分别在 A 的 `dispatch_send` 写 F1、F 的 `combine_send` 写 A1 时终止对端。重点检查旧写入能否结束、设备同步能否返回、新结果是否被污染。需要额外采集设备事件和 DMA 时间线。R2、R3 的流式输出只能证明请求在途。
- **S3 控制接口重试。** 向同一存活服务重发原请求，确认返回同一轮状态且没有重复建组。保留 UUID，改动新 Store 端口后提交应返回 409。查询未知 UUID 应返回 404。

## 7. 失败时先查哪里

| 现象 | 优先查看 |
| --- | --- |
| 四端起不来 | `*.cold.log`、设备映射、端口、权重格式、算子注册、各端偏移和全局 Rank 数 |
| POST 返回 409 | `$ROUND/*.request.json` 中的前驱 UUID、成员顺序、本端偏移和新 Store 地址 |
| 停在 `prepare` | 哪个 Worker 仍在提交旧任务，取消字是否写入，旧接收、流中止和设备同步是否返回 |
| 停在 `rebuild` 或 `startup` | 替换服务日志、新 Store 可达性、四端 UUID、显存余量、旧组销毁以及 Probe 收发 |
| 四端 ready 但答案异常 | 对比基线和新请求，检查专家分片、路由偏移、旧请求或迟到写入 |

结束时先保存进程和设备快照，再退出本次专用容器。宿主机检查设备已释放，保留 `$RESULTS`。若依赖容器退出才结束挂起任务，将该轮记为强制清理。

接口细节见[恢复配置](../../docs/configuration.md#fixed-slot-recovery)、[Worker 恢复流程](../../docs/design/module/execution_platforms.md#npu-worker-recovery)和[通信组切换顺序](../../docs/design/module/connector_contracts.md#push-session-recovery)。
