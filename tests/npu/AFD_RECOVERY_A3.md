# 在 A3 上验证 DeepSeek-V4-Flash 的 AFD 独立恢复

**D5 双端 DS/CS 算子取证直接执行[第 6.18 节](#618-d5双端-dscs-算子取证)，无需重建镜像或启动服务。**

**AsyncPush FULL 图恢复执行第 6.10 节；debug11 之后的四项 TP2 补测直接执行第 6.11 节。**

**Attention TP2 服务验收执行第 6.6 节；只补测真实模型 rank 进度不一致时，执行第 6.7 节。** 第 6.5 节是独立的算子预研，前面的 TP1 操作仅供单独复现。

**首轮目标是用一个容器连续验证两次单服务故障。** 先停 F1，恢复推理后再停 A1。每轮只有目标服务换进程，其余三个服务接收新拓扑、重建 CAMWorld，保持原 API 和 EngineCore 进程。

在 **A3 宿主机的同一个 Bash 终端** 按第 1 至 5 节执行。第 6 节再测生成中故障和 MegaPull。命令失败时先看第 7 节，避免用旧镜像或上一轮结果继续验收。[历史记录](../../docs/support.md#tested-runtime-matrix)中的 `8fb1914` 已覆盖 Push 的 F1/A1 恢复和两种早期故障。`bfdcf55` 的 A3 记录覆盖第 6.2 节全部 12 个 Push 用例。沿用已核实的实验环境、仅补测 MegaPull 时，可直接执行 **6.3（B）**。

| 步骤 | 在哪里做 | 何时继续 |
| --- | --- | --- |
| 1–2 准备 | 宿主机 | 找到正确的权重、空闲 DIE 和基础镜像 |
| 3 构建 | 宿主机执行 `build` | 恢复镜像的版本标签与当前提交一致 |
| 4 AsyncPush | 宿主机执行一次 `run` | 自动完成取消测试、四服务冷启动、F1 故障、A1 故障 |
| 5 验收 | 宿主机读结果 | 两轮均只有目标换进程，两端推理输出与冷启动一致 |

## 1. 准备代码和本机报告

**已有 `afd-results/afd_a3_env.txt`** 时，从保存报告的原仓库根目录执行。将代码拉到同级新目录，保留原报告。即使旧分支与远端历史分叉，也无需合并或重新推送旧提交。若已在最新代码目录，只需执行第一行。

```bash
REPORT="$PWD/afd-results/afd_a3_env.txt"
test -r "$REPORT" &&
git clone --single-branch -b codex/afd-recovery-and-scaling \
    https://github.com/wy17003/afd-plugin.git ../afd-plugin-a3-run &&
cd ../afd-plugin-a3-run
```

**还没有报告** 时，先从上面 `git clone` 那行开始拉取代码，再在新仓库根目录执行下面这组命令。将 `MODEL` 指向宿主机上包含 `config.json` 的可信权重目录。若已有本地基础镜像，在采集命令的 `--model "$MODEL"` 后加 `--image 镜像名或ID`。

```bash
umask 077
MODEL=/data/models/DeepSeek-V4-Flash-W4A8
mkdir -p afd-results
REPORT="$PWD/afd-results/afd_a3_env.txt"
python3 -u tests/npu/afd_a3_collect.py --model "$MODEL" 2>&1 | tee "$REPORT"
```

[采集脚本](afd_a3_collect.py)只查询本机和权重元数据。报告、命令预览和日志可能包含本机路径、进程和镜像名称。只在本地使用，不要强制添加到 Git。

## 2. 确认本轮参数

### 2.1 从报告读取模型和镜像

以下命令读取报告中的模型目录和第一个已成功识别的 Linux arm64 基础镜像，跳过恢复镜像。没有候选时使用[安装指南](../../docs/installation.md#ascend-npu-installation)锁定的镜像。报告是采集时的快照，运行前请核对打印出的路径、镜像和当前设备状态。

```bash
umask 077
set -o pipefail
A3=tests/npu/afd_recovery_a3.py
DEVICES=0,1,2,3,4,5
IMAGE=afd-a3:recovery
mkdir -p afd-results
OUT=$(mktemp -d "$PWD/afd-results/check.XXXXXXXX")
MODEL=$(awk '/^\[Model\][[:space:]]+\// {sub(/^\[Model\][[:space:]]+/, ""); print; exit}' "$REPORT")
PINNED=$(awk '/^quay\.io\/ascend\/vllm-ascend@sha256:/ {print; exit}' docs/installation.md)
BASE=$(awk '/^\[Docker\]$/ {inside=1; next} /^\[/ {inside=0}
    inside && $2 ~ /^sha256:/ && $3 == "linux/arm64" && $1 != "afd-a3:recovery" {print $1; exit}' "$REPORT")
if [[ -z "$BASE" ]]; then BASE="$PINNED"; fi

printf 'MODEL=%s\nBASE=%s\nDEVICES=%s\nOUT=%s\n' "$MODEL" "$BASE" "$DEVICES" "$OUT"
git log -1 --oneline
python3 --version
docker version --format 'Docker server {{.Server.Version}}'
npu-smi info
npu-smi info -m
npu-smi info -t topo
```

宿主机需要 Python 3.9+、Git、Docker 和可用的 `npu-smi`。若 `MODEL` 为空，回到第 1 节补采模型信息。只使用你信任的镜像和权重，启动命令启用了 `--trust-remote-code`。

### 2.2 核对设备分配

先确认本次分配的 **6 个 DIE** 空闲。按 A3 每卡两个 DIE 计，以下示例使用 **3 张物理卡**。核对 `Phy-ID` 和 `/dev/davinciN` 的对应关系，优先选同卡成对的 DIE。设备状态会变化，不要根据旧报告停掉别人的进程。若需要换设备，按表中顺序修改 `DEVICES`，后续命令会复用它。

| 服务 | DIE 示例 | 本地 DP | 角色内偏移 | CAM Rank | HTTP / DP RPC |
| --- | --- | ---: | --- | --- | --- |
| A0 | 0 | 1 | `dp_rank_offset=0` | 0 | 7100 / 17100 |
| A1 | 1 | 1 | `dp_rank_offset=1` | 1 | 7102 / 17102 |
| F0 | 2,3 | 2 | `ep_rank_offset=0` | 2,3 | 7101 / 17101 |
| F1 | 4,5 | 2 | `ep_rank_offset=2` | 4,5 | 7103 / 17103 |

按[模型结构](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)，43 层、256 个路由专家的三块 4 bit 矩阵约占 `43 × 256 × 3 × 4096 × 2048 × 0.5 B = 129 GiB`。每个 FFN DIE 分一半约 64.5 GiB，超过 64 GiB 级设备容量。EP4 下每个 DIE 约 32.25 GiB，另需量化参数、工作区和通信窗口。6 DIE 是估算的最小尝试，实际峰值待测。

默认 TP1 时也可在运行前设 `DEVICES=0,1,2,3,4,5,6,7`。此时前四个 DIE 均分给 A0、A1，A1 偏移为 2。最后四个仍分给 F0、F1，FFN 的 EP4 和每个 DIE 的专家数不变。

### 2.3 核对权重和挂载

```bash
grep -E '^(config\.json|quant_model_description\.json|Expert weight types|.*safetensors\.index\.json|Top-level safetensors)' "$REPORT"
ls -lh "$MODEL"/{config.json,tokenizer.json,tokenizer_config.json,quant_model_description.json,quant_model_weights.safetensors.index.json}
ls -l /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc
for dev in ${DEVICES//,/ }; do ls -l "/dev/davinci$dev"; done
ls -ld /usr/local/dcmi /usr/local/Ascend/driver /etc/ascend_install.info
command -v npu-smi
```

- 本流程使用 DeepSeek-V4-Flash **ModelSlim W4A8**。检查路由专家的 `W4A8_DYNAMIC` 和 `group_size 0`，以便同一套 per-channel 权重先跑 Push 再跑 Pull。权重带有 MTP 层也保持投机解码关闭。
- 查看 `quant_model_weights.safetensors.index.json` 对应的统计，`missing/empty/unreadable` 和 `outside-model` 都应为 0。此格式可以没有 `model.safetensors.index.json`。容器只读挂载模型目录，指向目录外的分片需要先处理。
- 脚本会按选定的 DIE 逐个传入 `--device`，并挂载管理设备、驱动、DCMI 和实际找到的 `npu-smi`。宿主机已有 Ascend Docker runtime 时，先沿用现有配置，不需要把整机设备传入容器。

## 3. 检查基础镜像并构建

### 3.1 先核对本地镜像

```bash
docker image inspect "$BASE" --format '{{.Os}}/{{.Architecture}} {{.Id}}'
if [[ "$BASE" != "$PINNED" ]]; then
    echo '当前选择的是本地候选镜像，请核对容器内版本'
fi
```

本地标签（包括 RC 版）不能证明镜像内容与锁定版本相同。第一次使用候选镜像时，先用下面的临时容器查版本。它不挂载权重、不指定 NPU，退出即删除。若镜像已不在本机或依赖不匹配，直接看本节末尾的切换命令。

```bash
docker run --rm -i --pull=never --network none --entrypoint /bin/bash "$BASE" -s <<'SH'
for env in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh; do
    if [[ -f "$env" ]]; then source "$env" || exit 1; break; fi
done
set -e
python --version
cmake --version
command -v g++
python - <<'PY'
from importlib.metadata import version
for package in ("vllm", "vllm-ascend", "torch", "torch-npu", "setproctitle"):
    print(package, version(package))
PY
echo "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
for file in "$ASCEND_HOME_PATH"/{version.cfg,version.info} /usr/local/Ascend/cann/version.info; do
    if [[ -f "$file" ]]; then head -n 5 "$file"; break; fi
done
SH
```

对照[运行栈与镜像来源](../../docs/installation.md#ascend-npu-installation)检查架构、Python、vLLM、vLLM-Ascend、torch-npu 和 CANN。宿主机驱动版本无法代替镜像内的 CANN 版本。仅凭包版本无法确认源码提交完全一致。驱动从安装指南提取两个源码提交并写入实验镜像。预检会检查可识别的 Git 工作树或安装元数据，发现不一致即停止。若记录为 `unknown`，需保留上游镜像构建记录佐证，不能凭版本号认定已对齐。已决定使用本地候选时跳过下面两行。要复现仓库基线，或本地候选无法满足要求时，执行这两行。

```bash
BASE="$PINNED"
docker image inspect "$BASE" >/dev/null 2>&1 || docker pull "$BASE"
```

### 3.2 编译并核对版本

```bash
python3 -u "$A3" build --base-image "$BASE" --image "$IMAGE" 2>&1 | tee "$OUT/build.log" &&
docker image inspect "$IMAGE" --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' &&
git rev-parse HEAD
```

最后两行的提交号应一致。存在未提交改动时，镜像标签会带 `.dirty`。[Dockerfile](../../docker/Dockerfile.a3-recovery)编译 Ascend 绑定和 CANN 算子，再安装当前分支的 `afd` 与 `afd_recovery` 入口。已有基础镜像也可能需要从 Python 包源安装缺少的 `setuptools-scm`、`pybind11` 和 `wheel`。构建失败时检查 `build.log`，不要拿旧的同名镜像继续。

## 4. 一次运行 AsyncPush 的两轮恢复

先预览实际命令。`--dry-run` 不访问设备，示例地址 `192.0.2.1` 和 UUID 只用于展示。

```bash
python3 "$A3" run --image "$IMAGE" --model "$MODEL" --devices "$DEVICES" \
    --mode push --cases F1 A1 --dry-run > "$OUT/push-plan.txt"
grep -E '^[AF][01] ASCEND_RT_VISIBLE_DEVICES=|^[AF][01]: stop' "$OUT/push-plan.txt" | cut -d' ' -f1-3
```

确认四端分配和 `F1: stop F1`、`A1: stop A1` 的顺序。下面这一条命令会实际占用设备，自动发送请求、注入故障、下发拓扑和验收。无需另开服务或手动杀进程。

```bash
python3 -u "$A3" run --image "$IMAGE" --model "$MODEL" --devices "$DEVICES" \
    --mode push --cases F1 A1 --out "$OUT/push" 2>&1 | tee "$OUT/push.log" &&
cat "$OUT/push/summary.json"
```

[脚本](afd_recovery_a3.py)使用一个 `--rm --init` 容器、16 GiB 共享内存、Docker bridge 和容器内 `eth0`。它从网卡读取 IPv4 地址设置 HCCL、Gloo 和 CAM Store。四个 HTTP 服务只在容器内监听 `127.0.0.1`。如确需宿主机网络，在 `run` 后加 `--network host --interface 实际网卡名`，先核对 HTTP、DP RPC 和 Store 端口。`/afd/*` 没有独立鉴权。

| 阶段 | 自动执行的动作 | 通过条件 |
| --- | --- | --- |
| 预检 | 记录设备和包版本，检查 `acl.rt.stream_abort`、直发模式和算子 | 查看 `devices.log` 与 `preflight.log`，确认可见 DIE 数符合分配 |
| B2 | 前两个 DIE 做[无权重收发及接收取消](README.md#push-receive-cancellation) | `cancel.json` 记录 `dispatch_recv` 和 `combine_recv` 均能取消，数值和清理检查通过 |
| B1 | 四端冷启动，A0、A1 各答两次 `17 + 25 =` | 四端健康，两个 A 各自的文本、token ID 和结束原因稳定。人工确认答案为 42 |
| F1 | 停 F1，通知 A0、A1、F0，原槽位启动新 F1 | 三个存活端身份不变，四端同轮就绪，两端输出各自匹配 B1 |
| A1 | F1 验收通过后才停 A1，通知 A0、F0、F1 | 新 F1 也必须保持原进程。只有 A1 换进程，推理再次匹配 B1 |

**通过标准**为 `summary.json` 中 `status` 等于 `passed`，`passed` 数组依次是 `["B2", "B1", "F1", "A1"]`。一次 `run` 结束后才统一退出容器，结果保留在宿主机。不能用两次独立 `run` 的 PID 证明进程连续存活。

## 5. 检查三个健康服务是否真的没有重启

这一步只读宿主机结果。对比的是 API 组长的 PID 和启动时刻，以及全部 EngineCore 的 PID 和启动时刻。当前 `uni` 执行器下 Worker 与 EngineCore 同进程。下列命令还会核对第二轮的起点与第一轮恢复结果一致。

```bash
python3 - "$OUT/push" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])

def read(path):
    return json.loads(path.read_text())

summary = read(root / "summary.json")
if summary["status"] != "passed" or summary["passed"] != ["B2", "B1", "F1", "A1"]:
    raise SystemExit("Check summary.json before accepting this run")
previous = read(root / "00-cold/processes.json")
seen_ids, seen_ports = set(), {12499}
for case in ("01-F1", "02-A1"):
    folder = root / case
    before = read(folder / "before.json")
    after = read(folder / "processes.json")
    target = read(folder / "target.json")
    status = read(folder / "status.json")
    ids = {entry["change_id"] for entry in target.values()}
    ports = {entry["target"]["port"] for entry in target.values()}
    if len(ids) != 1 or len(ports) != 1 or ids & seen_ids or ports & seen_ports:
        raise SystemExit("Missing or reused UUID / Store")
    seen_ids.update(ids)
    seen_ports.update(ports)
    change_id = ids.pop()
    changed = [name for name in before if before[name] != after[name]]
    print(case, "changed", changed, "store", ports.pop())
    if before != previous or changed != [case.split("-")[1]]:
        raise SystemExit("Unexpected process change")
    for name in ("A0", "A1", "F0", "F1"):
        item = status[name]
        print(name, before[name]["leader"], "->", after[name]["leader"], item)
        if item != {"change_id": change_id, "status": "ready"}:
            raise SystemExit("Incomplete topology change")
    previous = after
PY
```

预期先看到 `01-F1 changed ['F1'] store 12500`，再看到 `02-A1 changed ['A1'] store 12501`。三端是 `rebuild ready`，替换端是 `startup ready`。如果需要逐条核对控制面，按以下顺序看每轮目录。

1. 冷启动不传 `change_id`，由 A0 的 CAM Rank 0 在 `12499` 创建初始 Store。每轮脚本代行 Motor，记录 `before.json`，只向本次启动的目标进程组发送 `SIGKILL`。
2. 确认故障进程组已退出。`target.json` 按服务名记录四份本地配置，同一轮共用新 UUID 和新 Store。每份请求只有 `change_id` 和 `target`，后者只含地址、端口、两个全局 Worker 总数及接收方的唯一偏移。
3. 三个健康端并行接收 POST，检查 `*.topology.json` 和 `*.accepted.json`。首次受理和原样重试均为 `202 pending`，GET 为 `200 pending`，同 ID 不同目标为 409。存活 A 的 `*.paused.json` 应记录 `503 AFD service paused`。
4. 目标旧进程组退出后立即在原槽位、原端口拉起替换端，携带新 Store 和本轮 UUID。替换端不接收本轮 POST。不能在启动替换端之前等待其余三端就绪。
5. 四端 GET 结果仅含本轮 `change_id` 和 `status`。所有实例就绪后，存活端原样重试返回 `200 ready`。核对 `status.json`、`processes.json`，比较 `00-cold/*.first.json` 与本轮 `*.after.json`。
6. 检查 `00-cold/rejections.json`：缺少目标和空对象由 vLLM 返回 400，显式移出和变更 F 总数均返回 409，随后查询这些 UUID 均为 404。脚本在基线推理前执行这些检查。

[AFDTopologyEndpoints](../../afd_plugin/entrypoints/serve/fault_tolerance/api_router.py)复用各自的 vLLM HTTP 端口。[AFDTopologyManager](../../afd_plugin/v1/fault_tolerance/manager.py)只控制本地 EngineCore。服务间无需转发拓扑。四端均使用 `CAMAsyncAFDConnector`、`async_dp=true`、TP1、eager、单 API、`TASK_QUEUE_ENABLE=0`，关闭异步调度、DBO、投机解码和 vLLM 原生容错。

## 6. 扩展用例，先 Push 再 Pull

每条命令会启动一个新容器并重做 B1。按顺序执行，检查本次 `summary.json` 后再继续。仅在同一套镜像和算子已通过 B2 时使用 `--skip-b2`。

```bash
# AsyncPush，两个 A 均开始输出后依次验证单边故障
python3 -u "$A3" run --image "$IMAGE" --model "$MODEL" --devices "$DEVICES" \
    --mode push --skip-b2 --cases stream-F1 stream-A1 --out "$OUT/push-stream"
```

```bash
# 可选，单独验证初始 Store 所在的 A0
python3 -u "$A3" run --image "$IMAGE" --model "$MODEL" --devices "$DEVICES" \
    --mode push --skip-b2 --cases A0 --out "$OUT/push-A0"
```

```bash
# MegaPull，先空载再流式，仍然每轮只停一个服务
python3 -u "$A3" run --image "$IMAGE" --model "$MODEL" --devices "$DEVICES" \
    --mode pull --cases F1 A1 stream-F1 stream-A1 --out "$OUT/pull"
```

A3 的 Pull 仍使用 `CAMAsyncAFDConnector`，四端一致设置 `ffn_mega_moe=true` 和 `dynamicQuant=1`，需要 per-channel 权重，跳过 Push 专用的 B2。Pull 的预期通过顺序为 `B1 → F1 → A1 → stream-F1 → stream-A1`。

| 用例 | 额外检查 |
| --- | --- |
| `stream-F1` | 两个 A 都已输出且仍在生成。两条旧流都以 `finish_reason=abort` 结束，检查 `*.sse` |
| `stream-A1` | 故障侧 A1 的旧连接断开，存活 A0 返回 `abort`。新 A1 能完成推理 |
| `A0` | 原 Store 随 A0 消失，新 A0 在本轮新端口创建 Store，另外三端存活 |
| `F0` 或重复 `F1` | 不同专家分片正确，上一轮替换端能作为下一轮的健康端参与恢复 |

流式用例证明故障发生在请求期间。若要确认命中了 `dispatch_send` 或 `combine_send` 的实际写入，还需要设备事件和 DMA 时间线。固定问答只检查输出稳定性。验收旧窗口安全时，对照设备时间线确认所有存活 rank 的最后一次旧写入完成，之后才能销毁旧通信组。另做一次隔离实验：在确认故障组退出后不启动替代实例，让存活端超过时限，检查 GET 为 `failed`、A 推理持续返回 503，且没有释放旧窗口。单凭 PID 和 HTTP 结果不能证明设备安全，也不能证明模型权重和原生并行组复用；需结合加载日志和通信组创建记录核对。

### 6.1 Step 2.1 故障退出与复现

以下命令复测同槽替换、流式中止和两个早期失败场景。需要本批全槽位和分阶段验证时，直接使用第 6.2 节，不要求先执行本节。

在干净的 Linux 检出上执行。沿用第 2 节变量，确认设备空闲、模型和已核实源码提交的基础镜像可用。若 CANN 的 Mega 激活头编译失败，用以下 Push 专用构建。它仅在镜像内排除两个 Mega 算子，无法运行 Pull。保留基础镜像 ID、构建日志、驱动摘要和各次运行的结果目录，勿挂载其他驱动。宿主与镜像内脚本 SHA-256 不一致时验证会中止。

```bash
set -euo pipefail
test -z "$(git status --porcelain)"
git rev-parse HEAD | tee "$OUT/commit.txt"
docker image inspect "$BASE" --format '{{.Id}}' | tee "$OUT/base-image.txt"
IMAGE="afd-a3:push-$(git rev-parse --short HEAD)"
python3 "$A3" build --push-only --base-image "$BASE" --image "$IMAGE" 2>&1 | tee "$OUT/build-push.log"
run=(python3 -u "$A3" run --image "$IMAGE" --model "$MODEL" --devices "$DEVICES" --mode push)
"${run[@]}" --cases F1 A1 --out "$OUT/recheck"
"${run[@]}" --skip-b2 --cases stream-F1 stream-A1 --out "$OUT/recheck-stream"
for case in timeout-F1 kill-F1; do
    "${run[@]}" --skip-b2 --cases "$case" --out "$OUT/$case"
done
```

驱动在容器内设置 `VLLM_LOGGING_LEVEL=INFO`。每轮按 UUID 从各实例的启动目录提取退组事件，包括前一轮启动的替代实例。正向用例在恢复推理后核对每个存活 rank 均按 `prepared → destroying → released` 退出同一旧 epoch。每轮的 `retirement.json` 保存阶段序列和差异。缺事件表示证据不完整，不能据此判断设备操作是否发生。

每个负向用例独占容器。前者不启动替代 F1，后者启动后立即终止其独立进程组并记录 `injection.json`。60 秒控制时限后最多再等待 60 秒。以下条件全部满足，驱动才报告 `passed`：

- `status.json` 中三个存活实例均返回本轮 `failed`，`processes.json` 中的存活进程身份与注入前一致。
- 每个实例首次报告失败时立即原样重试 POST，返回 200 和相同结果，随后再次查询。两个 A 应持续返回 503。`failure-checks.json` 记录重试响应、503 采样数和控制检查错误；重试无需等待退组日志齐全。
- `retirement.json` 中每个存活 rank 仅有 `prepared → retained`，旧 epoch 相同且非零。出现销毁或释放事件立即判失败。

设备侧还需采集各 rank 的 CANN/HCCL 时间线，关联同一 UUID、旧 epoch 和设备。核对旧 dispatch/combine 最后一次远端写入已完成，再发生旧组销毁。若只能看到主机调用或缺少远端完成事件，记录为未确认。环境变更时重跑第 1 节采集并附带 profiler 版本、驱动与固件版本、DIE 拓扑及采集配置。

### 6.2 Step 2.1-A+：全槽位与分阶段注入

所有命令均在 **A3 宿主机** 仓库根目录执行，驱动自动建立一次性容器。先同步本批两笔提交。以下沿用上次的路径、基础镜像和 DIE 分配；用 `npu-smi info` 确认设备当前仍空闲。如换机或换权重，先按第 1–2 节重新核实。每个用例从独立冷启动开始，只注入一轮故障，不跨容器比较 PID。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
test -z "$(git status --porcelain)"
A3=tests/npu/afd_recovery_a3.py
MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
BASE=afd-a3:recovery-pinned
DEVICES=0,1,2,3,8,9
npu-smi info
mkdir -p afd-results
OUT=$(mktemp -d "$PWD/afd-results/check.XXXXXXXX")
echo "OUT=$OUT"
git rev-parse HEAD | tee "$OUT/commit.txt"
docker image inspect "$BASE" --format '{{.Id}}' | tee "$OUT/base-image.txt"
PUSH=afd-a3:push-$(git rev-parse --short HEAD)
python3 "$A3" build --push-only --base-image "$BASE" --image "$PUSH" \
    2>&1 | tee "$OUT/build-push.log"
run=(python3 -u "$A3" run --model "$MODEL" --devices "$DEVICES")
push=("${run[@]}" --image "$PUSH" --mode push)
"${push[@]}" --cases A0 --out "$OUT/push-A0"
for c in A1 F0 F1 stream-F1 stream-A1 timeout-F1 kill-F1 joined-F1 window-F1 warmup-F1 cancel-F1; do
    "${push[@]}" --skip-b2 --cases "$c" --out "$OUT/push-$c"
done
```

首个 A0 用例包含 B2。四个槽位分别复测 Store 所有者、非零 A 偏移和两个专家分片；两条流式用例验证在途请求中止。每轮要求 B1 稳定、仅故障槽位换进程、四端同 UUID 就绪、存活 rank 的旧 epoch 一致且退组顺序完整、两个 A 输出分别匹配本轮冷启动。A0 被杀后，新 A0 在新端口提供 Store。固定问答不等于专家权重摘要校验。

以下负向用例都先终止原 F1。前两项沿用 60 秒控制时限，后四项预留 240 秒以覆盖替换端模型加载，另有最多 60 秒收集终态。每轮都核实三个存活实例的进程身份、`failed` 终态、同 UUID 重试 200、重试后再次查询、两个 A 在采样期间持续返回 503。

| 用例 | 注入位置 | 存活 rank 预期 |
| --- | --- | --- |
| `timeout-F1` | 不启动新 F1 | 全部 `prepared → retained` |
| `kill-F1` | 新 F1 启动后立即被杀 | 全部 `prepared → retained` |
| `joined-F1` | 新 F1 的两个 Worker 均已建组、完成窗口检查，在发布候选确认前停住；驱动核实后杀掉整个新 F1 | 全部 `prepared → retained`，新 F1 退出码 -9 |
| `window-F1` | A1 首个 CAM rank 在获取新窗口前抛错，模拟窗口查询失败 | 全部 `prepared → retained`，不得开始销毁 |
| `warmup-F1` | A1 首个 CAM rank 在真实通信预热返回后、全员 probe 确认前拒绝结果 | 全部 `prepared → destroying → released`，验证失败后不得恢复服务；不要求回滚已退组资源 |
| `cancel-F1` | A1 本地 Worker 0 已接受命令，在发起取消拷贝前阻塞至原截止时间 | A1 不得进入重建，其他存活 rank 均为 `prepared → retained` |

后四项通过测试镜像中的 [注入器](afd_recovery_inject.py) 监听 Python 审计事件，只对指定进程树设置加载路径。宿主脚本和注入器摘要必须分别与镜像一致。每轮查看 `summary.json` 及 `01-<用例>/` 下的 `injection.json`、`retirement.json`、`failure-checks.json`。命中记录需匹配变更 UUID、事件、rank 和进程身份；缺少记录的普通超时不能算通过。上述注入是主机侧阶段故障，未模拟实际硬件损坏，也未验证设备侧远端写入时序。

### 6.3 Step 2.1-B：MegaPull TP1 Eager

在 **A3 宿主机** 同步两笔提交后执行，无需进入容器或先跑第 6.2 节。以下命令从已核实的基础镜像构建新镜像，使用独立结果目录。预检和构建均不传入 DIE 或权重。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
test -z "$(git status --porcelain)"
A3=tests/npu/afd_recovery_a3.py
BASE=afd-a3:recovery-pinned
PULL=afd-a3:pull-$(git rev-parse --short HEAD)
mkdir -p afd-results
OUT=$(mktemp -d "$PWD/afd-results/pull.XXXXXXXX")
echo "OUT=$OUT"
git rev-parse HEAD | tee "$OUT/commit.txt"
docker image inspect "$BASE" --format '{{.Id}}' | tee "$OUT/base-image.txt"
python3 "$A3" check-pull --base-image "$BASE" 2>&1 | tee "$OUT/check-pull.log"
python3 "$A3" build --base-image "$BASE" --image "$PULL" \
    2>&1 | tee "$OUT/build-pull.log"
docker image inspect "$PULL" --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' \
    | tee "$OUT/pull-image.txt"
test "$(awk '{print $2}' "$OUT/pull-image.txt")" = "$(cat "$OUT/commit.txt")"
```

1. **基础镜像预检**：`check-pull.log` 应出现 `MC2 activation adaptation passed`。临时容器只读挂载当前适配脚本，检查 MC2 头文件及依赖并生成临时激活头。此次 CANN 9.3.0.P257 样本的原始头 SHA-256 为 `9d4406b82c39e7d99c3ab7cfd0aa7861d3bf752316f74d0729d23869f7a97415`，生成头为 `ed914003a0ebf3987a4f74ecf340d5419be795da6371b24cf32b0daca4234502`。这两个值仅用于复核该样本。
2. **完整构建**：不传 `--push-only`。构建后驱动自动在新镜像中重新生成激活头，与 CMake 使用的脚本和生成头分别逐字节比对，记录扩展及算子库摘要，并用 `nm` 检查 `aclnnAfdMegaMoeComm`、`aclnnAfdMegaMoePullNative` 及各自的 `GetWorkspaceSize` 导出。命令需正常退出且 `build-pull.log` 出现 `MegaPull build verification passed`。如仅复核已构建的镜像，可执行 `python3 "$A3" check-pull --built-image "$PULL"`。

任一步失败即停止，保留本轮 `OUT` 下的提交号、镜像 ID 和已有日志，B 记为**构建阻塞**。两步通过仅证明头文件适配和构建产物检查通过。继续在同一宿主机终端执行 `npu-smi info`，确认示例中的 6 个 DIE 仍空闲，再执行以下命令。

```bash
MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
DEVICES=0,1,2,3,8,9
pull=(python3 -u "$A3" run --model "$MODEL" --devices "$DEVICES" --image "$PULL" --mode pull)
for c in F1 A1 stream-F1 stream-A1 timeout-F1 kill-F1; do
    "${pull[@]}" --cases "$c" --out "$OUT/pull-$c" 2>&1 | tee "$OUT/pull-$c.log"
done
```

每个 Pull 用例都检查两组 Mega ACLNN 符号、五个 PyTorch 入口及 ModelSlim 路由专家 W4A8 per-channel 配置。四端均使用 `ffn_mega_moe=true`；不执行 Push 专用 B2。检查每份 `summary.json` 的 `mode=pull`、`push_only=false`、`status=passed` 和 `passed=["B1", "<用例>"]`。正向使用各自的 Pull 冷启动基线；流式要求故障前两端均已出 token，健康端中止旧流，随后新请求恢复；负向沿用第 6.2 节对应条件。流式证据仅证明请求在途，不能定位到具体 Mega 融合算子的执行时刻。Push 与 Pull 分别归档。

### 6.4 Step 2.1-C：同轮双实例故障重启

本节可独立执行。沿用已核实的 A3 环境，先同步本批两笔提交。在 **A3 宿主机** 的同一个 Bash 终端执行以下命令。驱动自动启动容器。Push 和 Pull 共用新构建的完整镜像，不能沿用旧版驱动或 Push-only 镜像。每例独占容器，四个服务重新冷启动后只下发一轮变更。

**准备与构建（不占用 DIE）。** 首先核对当前提交号和输出目录。第 6.3 节的 MC2 预检及构建验收标准同样适用。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
test -z "$(git status --porcelain)"
A3=tests/npu/afd_recovery_a3.py
MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
BASE=afd-a3:recovery-pinned
DEVICES=0,1,2,3,8,9
IMAGE=afd-a3:pairs-$(git rev-parse --short HEAD)
mkdir -p afd-results
OUT=$(mktemp -d "$PWD/afd-results/pairs.XXXXXXXX")
echo "OUT=$OUT"
git rev-parse HEAD | tee "$OUT/commit.txt"
docker image inspect "$BASE" --format '{{.Id}}' | tee "$OUT/base-image.txt"
python3 "$A3" check-pull --base-image "$BASE" 2>&1 | tee "$OUT/check-pull.log"
python3 -u "$A3" build --base-image "$BASE" --image "$IMAGE" 2>&1 | tee "$OUT/build.log"
docker image inspect "$IMAGE" --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' \
    | tee "$OUT/image.txt"
test "$(awk '{print $2}' "$OUT/image.txt")" = "$(cat "$OUT/commit.txt")"
npu-smi info
```

**核对分配与预演。** 先确认这 6 个 DIE 仍空闲。需要调整时先重设 `DEVICES`，再执行下列命令。`A1+F1` 是同一轮两个故障，`F1 A1` 是依次发生的两轮单故障。双实例用例不能与其他用例合并到同一次 `run`。

```bash
cases=(A1+F1 A0+F1 A1+F0 A0+F0 A0+A1 F0+F1 stream-A1+F1 stream-F0+F1 timeout-A1+F1 joined-A1+F1)
run=(python3 -u "$A3" run --image "$IMAGE" --model "$MODEL" --devices "$DEVICES")
"${run[@]}" --mode push --cases A1+F1 --dry-run > "$OUT/plan.txt"
grep -E '^(A1\+F1:|[AF][01] POST|restart )' "$OUT/plan.txt" | cut -d' ' -f1-3
```

预期停止 A1、F1，只有 A0、F0 收到 POST，随后启动新 A1、新 F1。两个旧进程组连续收到信号，均确认退出后才提交变更。各替代端异步启动，不等第一个就绪才启动第二个。这里验证同一轮的故障集合，不要求信号同一时刻送达。

**实机执行。** 按顺序运行 20 个独立容器。首例 Push 运行 B2，其余 Push 复用同一镜像的 B2 结果；Pull 跳过 B2。任一命令失败即停止，保留整个 `OUT`。若新开终端，先恢复变量和结果目录；重跑时使用新目录，避免混入旧证据。

```bash
for mode in push pull; do
    for c in "${cases[@]}"; do
        extra=()
        if [[ "$mode" == push && "$c" != A1+F1 ]]; then extra+=(--skip-b2); fi
        "${run[@]}" --mode "$mode" --cases "$c" "${extra[@]}" --out "$OUT/$mode-$c" \
            2>&1 | tee "$OUT/$mode-$c.log"
    done
done
```

| 编号 | 用例 | 原存活实例 | 6 DIE 存活 rank 数 | 检查重点 |
| --- | --- | --- | ---: | --- |
| C01 | `A1+F1` | A0、F0 | 3 | 两个非零偏移同时替换 |
| C02 | `A0+F1` | A1、F0 | 3 | 新 A0 提供 Store |
| C03 | `A1+F0` | A0、F1 | 3 | 首段专家分片替换 |
| C04 | `A0+F0` | A1、F1 | 3 | 两个零偏移同时替换 |
| C05 | `A0+A1` | F0、F1 | 4 | 两个新 A 启动，旧 F 均保留；无存活 A 可采样 |
| C06 | `F0+F1` | A0、A1 | 2 | 两个新 F 加载原分片，旧 A 均保留 |
| C07 | `stream-A1+F1` | A0、F0 | 3 | A0 旧流 abort，A1 连接断开 |
| C08 | `stream-F0+F1` | A0、A1 | 2 | 两个 A 旧流均 abort |
| C09 | `timeout-A1+F1` | A0、F0 | 3 | 仅新 A1 接入 Store，故意不启动 F1 |
| C10 | `joined-A1+F1` | A0、F0 | 3 | 新 A1、F1 都启动，新 F1 两个 Worker 均进入候选确认前被杀 |

**逐轮验收。** 每例查看 `$OUT/<模式>-<用例>/01-<用例>/`。每个变更只有一个 UUID、一个新 Store，规模、偏移及设备分配不变。核对 `before.json`、`stopped.json`、`target.json` 和各端启动记录。两组旧进程退出码均为 -9，`sent` 和 `empty` 是本容器单调时钟秒数。只向两个原存活服务分发目标，首次受理为 202；两端 API 和全部 EngineCore 身份保持不变。

- C01–C08：四端以本轮 UUID 返回 ready，两个目标的 API 和全部 Worker 都换代。每个存活 rank 的 `retirement.json` 阶段为 `prepared → destroying → released`，同轮旧 epoch 一致且非零。A0、A1 恢复后的文本、token ID 和结束原因均匹配各自冷启动基线。C07、C08 还需两端在故障前已出 token，存活端旧流以 abort 和 `[DONE]` 结束。
- C09、C10：控制时限 240 秒，另留最多 60 秒采集终态。A0、F0 均为 failed，原样重放返回 200 failed，A0 保持 503，存活 rank 均为 `prepared → retained`。检查 `failure-checks.json` 中的 `replacement_a1_store_ranks`（6 DIE 为 `[1]`）和 `replacements.json` 中的启动、HTTP 与退出观测；`http: null` 表示未取得响应，不推断为 failed。新 A1 的 Store 接入仅证明到达握手入口，不能替代 ready。C09 的 F1 标记为 withheld；C10 的 `injection.json` 必须包含新 F1 两个不同 Worker 在该 UUID 的候选事件及进程组退出码 -9。普通启动失败不能代替指定注入。

**整批核对。** 以下命令检查 20 份独立汇总及镜像身份，不跨容器比较 PID。此批不覆盖恢复中追加故障、全组退出、连续压力、设备远端写入时序、扩缩容或重分片。

```bash
python3 - "$OUT" "${cases[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
image, revision = (root / "image.txt").read_text().split()
changes = set()
for mode in ("push", "pull"):
    for case in sys.argv[2:]:
        folder = root / f"{mode}-{case}"
        report = json.loads((folder / "summary.json").read_text())
        built = (folder / "image.txt").read_text()
        result = json.loads((folder / f"01-{case}/retirement.json").read_text())
        want = ["B1", case]
        if mode == "push" and case == "A1+F1":
            want.insert(0, "B2")
        if (report["status"] != "passed" or report["mode"] != mode or report["push_only"]
                or report["passed"] != want or result["errors"] or image not in built
                or revision not in built or result["change_id"] in changes):
            raise SystemExit(f"Check {folder}")
        changes.add(result["change_id"])
        print(mode, case, result["change_id"], "passed")
if len(changes) != 20:
    raise SystemExit("Incomplete pair matrix")
PY
```

### 6.5 TP2 Eager

本节是独立的[算子级探针](afd_tp_recovery_a3.py)。**等第 6.4 节整批实验结束、容器退出且设备空闲后，再由操作者手动启动。** 复用那一批的完整镜像和其中的 AsyncPush、恢复函数及测试框架。只读挂载新脚本，不重建镜像，不加载模型，不启动服务。不要给第 6.4 节的服务命令追加 TP 参数。

目标是验证：存活 A 的两个 rank 都在，CAM Cancel 后自然排空或中止忙执行流，能否在原进程、原 TP 组、原执行流上继续正确通信。每例四个进程，按 `--devices` 顺序将前两个 DIE 分给 A TP2，后两个分给 F 的两个专家分片（各 TP1）。四端先做一次 BF16、动态量化的 Push 收发，对照 CPU 参考值；随后 F 不再发送，只等 CPU 汇总。A 另建独立的双 rank HCCL 组并预热，用 Gloo 协调注入。这里不模拟完整 vLLM 的原生并行组、Worker 控制、CAM 换代或推理恢复，也不覆盖 MegaPull、FULL、扩缩容。

**准备。** 在 A3 宿主机同步本次测试提交，另开 Bash 终端。将 `PAIRS` 换成第 6.4 节的**批次根目录**（含 `commit.txt`、`image.txt`），不要选某个用例子目录。按旧记录中的不可变 ID 核对本地镜像；新测试提交号只标识宿主机脚本。下例只复用原来六个 DIE 中的前四个。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
PAIRS="$PWD/afd-results/pairs.XXXXXXXX"
TP=tests/npu/afd_tp_recovery_a3.py
TP_DEVICES=0,1,2,3
read -r IMAGE_ID IMAGE_REV < "$PAIRS/image.txt"
test "$IMAGE_REV" = "$(cat "$PAIRS/commit.txt")"
test "$(docker image inspect "$IMAGE_ID" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" = "$IMAGE_REV"
test "$(docker image inspect "$IMAGE_ID" --format '{{index .Config.Labels "afd.recovery.push-only"}}')" = 0
docker ps
npu-smi info
TP_OUT=$(mktemp -d "$PWD/afd-results/tp2.XXXXXXXX")
echo "TP_OUT=$TP_OUT"
git rev-parse HEAD > "$TP_OUT/commit.txt"
cp "$PAIRS/image.txt" "$TP_OUT/image.txt"
probe=(python3 -u "$TP" run --image-record "$TP_OUT/image.txt" --devices "$TP_DEVICES")
"${probe[@]}" --case delayed --out "$TP_OUT/delayed" --dry-run
```

预演只读镜像记录、校验参数并打印命令，不调用 Docker、不创建用例目录。确认镜像 ID、四个设备、只读脚本和独立结果路径正确。实机每条命令启动一个新容器，**逐条执行并检查**，不要并行。上一例未释放设备时停止，不能直接继续。

**补充实验 T1–T4。** 已完成原四例时，只需重新执行上面的准备步骤，使用新 `TP_OUT`，然后执行下面六条命令。优先跑 T2，与原 `asymmetric` 对照。T1–T3 仅发 CAM Cancel，不调用 Abort；T4 检查实际中止。任一例非零退出时，启用了 `set -e` 的 Bash 可能退出，请保留结果并按下文判定。

| 编号 | 用例 | 注入与验收重点 |
| --- | --- | --- |
| T2 | `delayed` | TP0 先提交 AllReduce，TP1 等 Combine。两端发出 Cancel，TP0 确认 Work 未完成，TP1 确认 Combine 后的 Event 完成，再经 Gloo 会合。TP1 此时才提交同一轮 AllReduce；两端结果应全为 3。 |
| T1 | `cancel-cam` | 两端等 Combine，取消后本地结果全零。 |
| T1 | `cancel-matched` | 两端的匹配 AllReduce 在取消前均未完成，随后自然完成，结果全为 3。 |
| T1 | `cancel-event` | 两端在 Combine 后排入匹配 AllReduce。取消后两端 Combine 全零，AllReduce 结果全为 3。 |
| T3 | `gather` | 模拟非序列并行模式的输出恢复。先以不同非零值验证 BF16 行顺序，再将两端各 7 行的 Combine 输出直接送入同流排队的 AllGather。取消后本地及拼接出的 14 行均应全零。 |
| T4 | `busy-matched` | 两端提交匹配 AllReduce。要求 Cancel 拷贝提交后执行流仍忙、调用 Abort 辅助函数前 Work 仍未完成，两端均实际中止执行流并通过原组复用检查。 |

```bash
"${probe[@]}" --case delayed --out "$TP_OUT/delayed"
"${probe[@]}" --case cancel-cam --out "$TP_OUT/cancel-cam"
"${probe[@]}" --case cancel-matched --out "$TP_OUT/cancel-matched"
"${probe[@]}" --case cancel-event --out "$TP_OUT/cancel-event"
"${probe[@]}" --case gather --out "$TP_OUT/gather"
"${probe[@]}" --case busy-matched --out "$TP_OUT/busy-matched"
```

T2 的匹配操作由原测试执行线程按预定顺序提交，不使用新探针或恢复控制线程补齐旧操作。核对 TP0 的 `waiting_for_peer` 和 TP1 的 `combine_exited → submit_delayed_tp → delayed_tp_submitted`；两端随后都应出现 `old_outputs_checked`。T3 的 `gather_ready` 应为 `[14, 256]`。T4 默认每端 1024 MiB，其余 AllReduce 注入默认每端 256 MiB；`--payload-mb` 可指定 1 到 1024 MiB。若 T4 提前完成，保留未命中记录，不能按自然排空通过来替代。

**原四例（可选对照）。** 保持原有实际 Abort 判定。`asymmetric` 故意不匹配，可能停在设备同步直至外层超时，建议最后单独运行。

| 用例 | TP0 | TP1 | 要验证的边界 |
| --- | --- | --- | --- |
| `cam` | 等 Combine | 等 Combine | TP 空闲，观察 Cancel 与 Abort 的竞争 |
| `matched` | 提交 AllReduce | 提交同一 AllReduce | 两端通信都已提交且采样时均未完成 |
| `event` | 等 Combine，后排 AllReduce | 同 TP0 | 两端 TP 都依赖被阻塞的执行流，观察依赖能否解除 |
| `asymmetric` | 只提交 AllReduce | 只等 Combine | TP1 不补发旧 collective，观察 TP0 能否退出 |

```bash
"${probe[@]}" --case cam --out "$TP_OUT/cam"
"${probe[@]}" --case matched --out "$TP_OUT/matched"
"${probe[@]}" --case event --out "$TP_OUT/event"
"${probe[@]}" --case asymmetric --out "$TP_OUT/asymmetric"
```

**判定。** 查看每例的 `summary.json`、`torchrun.log`、`rank-{0,1,2,3}.jsonl`，正常退出另有 `evidence.json`。只有 `passed` 返回 0。每次重跑换新目录；不要覆盖上一次的记录。

- `passed`：CAM 和 TP 基线通过；两个 A rank 在 `cancel_begin` 的适用项均为待完成（未提交项为 `null`），`hit_ranks=[0,1]`。T1–T3 要求 `aborted_ranks=[]` 且旧输出通过校验；T4 和原四例要求 `aborted_ranks=[0,1]`。取消走专用拷贝流，未向 HCCL 内部流发 Abort。两端设备同步、流空闲及已提交的旧 Work 完成与成功检查通过后，才允许新 TP 探针。每端的 PID、ProcessGroup 对象、通信名与句柄、通信流 ID、执行流句柄在原进程内保持一致，连续 8 轮 AllReduce 求和与 AllGather 按 rank 排列的数值全部正确，容器正常退出。仅在最终清理时销毁原组。
- `inconclusive`：后续通信正确，但至少一端未命中目标，例如 Cancel 已唤醒 Combine、忙流被跳过，或匹配通信提前完成。查看 `pending` 和 `aborted`。可在显存允许时给 `matched` 增加 `--payload-mb 512`（默认 256，最大 1024），用新目录重跑。未命中不能算通过。
- `failed`：查看各 rank 最后阶段和异常；区分基线失败、提交失败、旧 Work 异常、同步失败及复用数值错误。若某端停在 `tp_submitted` 而未到 `armed`，先排查 `Work.wait()` 是否在主机阻塞，此时未证明执行过 Abort。
- `timeout` / `interrupted`：默认宿主机从启动容器起计时 240 秒（`--timeout` 可调），超时或 Ctrl+C 只对本例随机容器名执行强制清理。检查 `cleanup.log`、`docker ps` 和 `npu-smi info`。若停在 `device_sync_begin`，对照另一端及 HCCL 日志定位；不能把容器被杀当作旧任务安全退出。

下面的命令汇总本批已有结果，包括失败或超时的用例。缺少某例时，请核对是否实际执行及是否使用了其他输出目录。

```bash
python3 - "$TP_OUT" <<'PY'
import json, sys
from pathlib import Path
for path in sorted(Path(sys.argv[1]).glob("*/summary.json")):
    result = json.loads(path.read_text())
    print(path.parent.name, result["status"], "hit", result.get("hit_ranks"),
          "aborted", result.get("aborted_ranks"))
PY
```

`rank-*.jsonl` 的 `ns` 是主机单调时钟。A 端在注入前加载 ACL，`cancel_issued` 分列拷贝提交、执行流查询和 Abort 辅助函数耗时（含内部复查，未调用为 `null`），`device_sync_end` 记录设备同步耗时，单位均为纳秒。Combine 后的 Event、Work 和执行流查询只说明采样时未完成；不能据此断言某个 HCCL 内核已开始或正停在特定 Event。全部通过也只说明本次算子级实验满足条件，不能据此宣称已支持 TP2 服务恢复。

### 6.6 Step 2.1-D：Attention TP2 服务恢复

在原 A3 宿主机执行这一节即可，无需重跑 44 轮 TP1 或第 6.5 节的算子探针。用本次两笔提交的代码重新构建镜像，原 debug8 镜像不含多 Worker 恢复逻辑。以下沿用第 6.4 节的基础镜像、权重、容器网络和 Eager 直发设置。仅验证 AsyncPush，关闭异步调度、DBO、投机解码和 KV 传输。

**准备。** 先核对 `npu-smi info -m` 和空闲 HBM。TP2 需要额外一对空闲 DIE，示例用 10、11；按实际空闲情况调整 `TP_DIES`，每个 A 的两个 DIE 放在同一张卡上。原 6 DIE 分配留给 TP1 回归。每次只启动一个测试容器。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
test -z "$(git status --porcelain)"
A3=tests/npu/afd_recovery_a3.py
BASE=afd-a3:recovery-pinned
MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
TP_DIES=0,1,2,3,8,9,10,11
TP1_DIES=0,1,2,3,8,9
IMAGE=afd-a3:tp2-$(git rev-parse --short HEAD)
mkdir -p afd-results
OUT=$(mktemp -d "$PWD/afd-results/service-tp2.XXXXXXXX")
echo "OUT=$OUT"
git rev-parse HEAD | tee "$OUT/commit.txt"
npu-smi info -m
npu-smi info | tee "$OUT/host.log"
docker image inspect "$BASE" --format '{{.Id}}' | tee "$OUT/base-image.txt"
python3 -u "$A3" build --base-image "$BASE" --image "$IMAGE" 2>&1 | tee "$OUT/build.log"
docker image inspect "$IMAGE" --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' | tee "$OUT/image.txt"
test "$(awk '{print $2}' "$OUT/image.txt")" = "$(cat "$OUT/commit.txt")"
run=(python3 -u "$A3" run --image "$IMAGE" --model "$MODEL" --mode push)
tp2=("${run[@]}" --attention-tp 2 --devices "$TP_DIES")
"${tp2[@]}" --cases F1 A1 --dry-run | tee "$OUT/plan.txt"
```

| 槽位 | 示例 DIE | 执行器 | 本地 DP / TP | 角色偏移 | CAM rank |
| --- | --- | --- | --- | --- | --- |
| A0 | 0,1 | mp | 1 / 2 | DP 0 | 0,1 |
| A1 | 2,3 | mp | 1 / 2 | DP 1 | 2,3 |
| F0 | 8,9 | uni | 2 / 1 | EP 0 | 4,5 |
| F1 | 10,11 | uni | 2 / 1 | EP 2 | 6,7 |

核对预演中四端总数均为 A4/F4、`attn_ranks_per_dp=2`。A1 的 DP 偏移为 1，F 侧仍为 TP1、全局 EP4。仅增加 DIE 数而不传 `--attention-tp 2` 仍是 TP1。

**四阶段。** 在同一终端依次执行。每行一个新容器，复用 D1 的 B2 结果。每个容器都做冷启动、无效拓扑拒绝及双 A 重复问答。每阶段先确认 `summary.json` 的 `status=passed` 再继续；失败保留整个目录，定位后另建结果目录。

```bash
"${tp2[@]}" --cases F1 A1 --out "$OUT/d1" 2>&1 | tee "$OUT/d1.log"
"${tp2[@]}" --skip-b2 --cases stream-F1 stream-A1 --out "$OUT/d2" 2>&1 | tee "$OUT/d2.log"
"${tp2[@]}" --skip-b2 --cases cancel-F1 --out "$OUT/d3" 2>&1 | tee "$OUT/d3.log"
"${tp2[@]}" --skip-b2 --cases A1+F1 --out "$OUT/d4-pair" 2>&1 | tee "$OUT/d4-pair.log"
"${run[@]}" --devices "$TP1_DIES" --skip-b2 --cases F1 --out "$OUT/d4-tp1" 2>&1 | tee "$OUT/d4-tp1.log"
cat "$OUT"/*/summary.json
```

| 阶段 | 验收要求 |
| --- | --- |
| D1 冷启动与空闲替换 | B2 通过；先替换 F1，再替换 A1。第二轮以第一轮结果为起点，A1 的两个 Worker 一起换代，A0 两轮复用。 |
| D2 在途故障 | 两端收到 token 后才注入。停 F1 时两条旧流均为 `abort` 加 `[DONE]`；停 A1 时仅 A1 断连，A0 正常中止。两轮都应恢复。 |
| D3 单 rank 超时 | 停 F1，A1 的 TP rank 0 在接受后、Cancel 拷贝前被阻塞至 240 秒期限；rank 1 在同一期限内到达 Cancel 边界。核对 `injection.json` 的两端 PID。A1 不得完成 finish 或进入退组；其余存活 rank 仅 `prepared → retained`。三个存活实例均返回 `failed` 且重放一致，存活 A 持续返回 503。这轮只计失败保护。 |
| D4 同轮替换与回归 | A1、F1 同轮替换，A0、F0 保持原身份。另用原六 DIE、默认 TP1 单独跑一次 F1 替换。 |

**正向证据。** 四端按同一 UUID 返回 `ready`，重放一致；`retirement.json` 中每个存活 CAM rank 都按 `prepared → destroying → released` 退组。两端固定问答的文本、token ID、结束原因各自匹配冷启动，人工核对答案为 42。对照 `before.json` 和 `processes.json` 的 API、EngineCore、Worker PID 与启动时刻，只有故障槽位换代。

TP2 的 `00-cold/tp.json` 和每轮 `tp.json` 包含四个 A rank。测试镜像通过 [审计钩子](afd_recovery_inject.py) 在绑定、设备同步后和新会话验证后记录 `tp-*.json`。健康 Worker 的 runner、模型、原 TP ProcessGroup、HCCL 通信名与句柄、NPU 参数名及地址摘要均应一致；排空时仍是上一轮 epoch，验证后四个 A rank 共享新的非零 epoch。替代 A 只绑定并验证新组。缺记录、身份漂移或 epoch 不匹配均不通过。地址摘要不校验权重内容；在途请求不证明具体 kernel 命中点。此处不验证多 TP MegaPull、FULL、扩缩容或专家重分片。

### 6.7 补测：TP2 延迟 AllGather 时替换 F1

只补一轮 `stream-skew-F1`。沿用第 6.6 节的 A3 环境和槽位。在包含本次补测的干净提交上，先执行第 6.6 节**准备**代码块，重新构建镜像、记录提交并设置 `tp2`、`OUT`。无需重跑 D1～D4。预留六个 Worker 的 trace 空间。

```bash
skew=("${tp2[@]}" --cases stream-skew-F1 --msprof)
"${skew[@]}" --dry-run | tee "$OUT/skew-plan.txt"
"${skew[@]}" --out "$OUT/skew" 2>&1 | tee "$OUT/skew.log"
cat "$OUT/skew/summary.json"
ROUND="$OUT/skew/01-stream-skew-F1"
cat "$ROUND/skew.json"
```

**命中条件。** B2、B1 通过后，双 A 发起流式请求。[注入器](afd_recovery_inject.py)仅拦截 A0 首个单 token decode 在 Push Combine 后恢复布局的第一次原生 TP AllGather。rank 1 暂停在调用前；rank 0 调用返回后检查同一流上的前置 Event 已完成、后置 Event 仍未完成。双 A 已收到 token，且 [驱动](afd_recovery_skew.py)核对两端 PID、旧 epoch、请求 ID 与张量签名后才停 F1。驱动等命中最多 45 秒，每个 Worker 的门限为 60 秒。未命中、超时或证据缺失均不计通过，保留 `$OUT/skew/skew/` 和服务日志定位。

**功能验收。** 要求 `summary.json` 为 `status=passed`，且 `skew.json` 为 `execution=passed`。按同机单调时钟 `ns` 核对：

1. rank 0 的 `pending`、rank 1 的 `before_gather` 都早于 F1 的 `sent_ns`。F1 进程组清空后，两个控制线程分别记录 `cancel_begin → cancel_issued`（Cancel 拷贝已提交）。
2. rank 0 再次确认后置 Event 未完成（`pending_after_cancel`），才放行 rank 1 的 `submit`。原执行线程各自完成这一调用、前向和配对的 `sample_tokens`；设备同步后两端后置 Event 都已完成。控制线程不补发 collective。
3. 两条旧流均为 `abort` 加 `[DONE]`。同第 6.6 节正向验收：仅 F1 换代，六个存活 rank 退组，健康 A 的原生 TP 组、权重地址摘要不变，新 epoch 一致，恢复后固定问答匹配基线。人工核对答案为 42。

**设备时间线单独复核。** `--msprof` 让 A0、A1、F0 以 `PROFILING_MODE=dynamic` 启动，B1 后在容器内按 Worker PID 逐个附加，覆盖旧请求至重建完成。核对六份 `<槽位>-<PID>/attach.log` 和 `PROF_*`。若原环境不支持动态采集，可去掉 `--msprof` 用新目录单跑功能；此时 `device_timeline=not_collected`。需要导出时，在同一终端执行：

```bash
docker run --rm -v "$ROUND:/trace" --entrypoint /bin/bash "$IMAGE" -ec '
  for env in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh; do
    if [[ -f "$env" ]]; then source "$env"; break; fi
  done
  for profile in /trace/*-*/PROF_*; do
    msprof --export=on --output="$profile"
  done'
```

采集成功仅标记 `device_timeline=needs_review`。按 UUID、旧 epoch、PID、rank 和流关联 `skew.json`、`retirement.json` 与 CANN/HCCL 时间线；先将设备时间对齐到主机 `wall_ns`，核对目标 AllGather 和 Cancel，再检查旧 Dispatch/Combine 最后一次写入完成时间。六条 `candidate` 记录均在全员屏障之前，取最早时间作为保守界限：计入对时误差后，最后旧写入早于该界限即可证明早于存活端旧组销毁。若晚于界限，需对照实际销毁时间判断，不能直接判失败。只看到 CPU 提交、无法覆盖远端写入（包括被杀 F1 已发出的写入）或时钟无法对齐时，结论为证据不足；确认旧写入晚于销毁则判失败。

### 6.8 AsyncPush 图恢复预研

在原 A3 宿主机上单独执行本节。复用第 6.7 节 debug9 的完整镜像，宿主机同步本次测试提交即可。无需重建镜像、加载模型或启动服务。三个实验共用四个空闲 DIE，按设备顺序分给 A 的两个 TP rank 和 F 的两个专家分片（各 TP1）。每例独立启动一个容器，不并行。

**准备与预演。** 若批次已归档，将 `SOURCE` 指向保留原 `image.txt` 的目录。核对镜像版本、设备空闲状态和只读挂载的[启动器](afd_tp_recovery_a3.py)、[图探针](afd_graph_recovery_a3.py)与[合成权重](async_cam_runtime.py)。预演不启动容器。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
SOURCE="$PWD/afd-results/service-tp2.9BTMD0Eo"
read -r IMAGE_ID IMAGE_REV < "$SOURCE/image.txt"
test "$IMAGE_REV" = 1d5f32bbf3300b131cd5a7a4e928eeec378d1912
test "$(docker image inspect "$IMAGE_ID" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" = "$IMAGE_REV"
test "$(docker image inspect "$IMAGE_ID" --format '{{index .Config.Labels "afd.recovery.push-only"}}')" = 0
docker ps
npu-smi info
GRAPH_OUT=$(mktemp -d "$PWD/afd-results/graph.XXXXXXXX")
echo "GRAPH_OUT=$GRAPH_OUT"
git rev-parse HEAD > "$GRAPH_OUT/commit.txt"
cp "$SOURCE/image.txt" "$GRAPH_OUT/image.txt"
graph=(python3 -u tests/npu/afd_tp_recovery_a3.py run
       --image-record "$GRAPH_OUT/image.txt" --devices 0,1,2,3 --timeout 240)
for c in graph-drain graph-binding graph-recapture; do
  "${graph[@]}" --case "$c" --out "$GRAPH_OUT/$c" --dry-run
done
```

**逐例执行。** 每例完成后检查结果和设备释放情况，再执行下一条。非零退出时保留当前目录，查看 `summary.json`、`torchrun.log` 和各 `rank-*.jsonl`。超时会尝试按唯一容器名清理本例，核对 `cleanup.log` 和 `docker ps`；重跑使用新目录。

```bash
"${graph[@]}" --case graph-drain --out "$GRAPH_OUT/graph-drain"
"${graph[@]}" --case graph-binding --out "$GRAPH_OUT/graph-binding"
"${graph[@]}" --case graph-recapture --out "$GRAPH_OUT/graph-recapture"
cat "$GRAPH_OUT"/*/summary.json
```

**共同判据。** 每例要求 `status=passed`、四个 rank 证据齐全、`aborted_ranks=[]`。先校验一次 BF16 动态量化 Push 与 CPU 参考值，结束后核对 `evidence.json` 中 A 的 PID、原 TP 组、HCCL 通信名、句柄、通信流和执行流身份不变，原组连续 8 轮 AllReduce 和 AllGather 正确。未命中、超时或缺证据不计通过。各例的通过含义如下：

| 用例 | 操作及判据 |
| --- | --- |
| G1 `graph-drain` | 没有匹配发送，A 捕获 CR → TP AllGather，F 捕获 DR，各排队 3 次 Replay。四端均在 Cancel 前观测到前置 Event 完成、3 个尾部 Event 未完成。独立流发 Cancel，设备同步后全部完成，图内尾部计数均为 3；A 每次 CR、AllGather 输出均为零。 |
| G2 `graph-binding` | 先捕获并验证旧图。保留旧组，切换 Python 侧组和会话，确认新旧窗口无重叠、取消字地址不同，新组 Eager 收发正确。旧 A 图配显式旧组 Eager F，再反向测试旧 F 图配显式旧组 Eager A。两次均匹配参考值才记 `binding=old`。**通过表示仅切换会话不能让旧图迁移到新组。** 超时不能反推已迁移。 |
| G3 `graph-recapture` | 旧图正常收发后，F 暂停回复，A 提交一次 DS → CR → TP AllGather。确认 A 两端尾部 Event 未完成，四端 Cancel、同步、重置旧图；创建独立新组后才销毁旧组。新组配对预热，F 先捕图并以 Replay 服务 A 的 Eager 请求，再由 A 捕图。新图双端 Replay 正确，追加 4 轮交替输入均与原 Eager 参考逐元素一致，F 权重、缩放和偏置地址不变。 |

G2、G3 使用真实的 DR → W4A8 Layered GMM → CS 和 A 侧 DS → CR → TP AllGather；两档输入在不同 A rank 上取不同值。按日志中的 `capture_begin`、`capture_end`、`transaction` 和 `checked_output` 核对捕图顺序和数值。旧组销毁后绝不 Replay 旧图。

**结论边界。** 这里直接捕获支持取消的原生算子子图。被取消的 DR 不保证返回有效路由元数据，因此 G1 不把它送入 GMM/CS，G3 注入时 F 不提交旧图。三例均通过也不能证明生产 F 整图可安全取消，或 vLLM FULL 多桶图、真实服务替换已可恢复。此处不验证 MegaPull、远端写入的设备时间线或 Stream Abort。

### 6.9 图取消补充实验

**范围：仅在 afd-plugin 的测试代码中构造算子图，不修改或打补丁到 vLLM、vLLM-Ascend，也不替换镜像内的生产算子。** G4 验证 F 图内空事务方案；G5 测量现有 A 图取消后的真实发送行为。两例都保留所有进程和旧 CAM 窗口直到排空，不能作为 FULL 服务故障恢复验收。

在原 A3 宿主机同步本次测试提交，使用 debug10 的镜像记录（仍是 debug9 的 `1d5f32b` 完整镜像），只需执行本节。确认四个 DIE 空闲，不重建镜像，不重跑 G1～G3。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
SOURCE="$PWD/afd-results/graph.IBW6sspm"
read -r IMAGE_ID IMAGE_REV < "$SOURCE/image.txt"
test "$IMAGE_REV" = 1d5f32bbf3300b131cd5a7a4e928eeec378d1912
test "$(docker image inspect "$IMAGE_ID" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" = "$IMAGE_REV"
test "$(docker image inspect "$IMAGE_ID" --format '{{index .Config.Labels "afd.recovery.push-only"}}')" = 0
docker ps
npu-smi info
GRAPH_OUT=$(mktemp -d "$PWD/afd-results/graph-tail.XXXXXXXX")
echo "GRAPH_OUT=$GRAPH_OUT"
git rev-parse HEAD > "$GRAPH_OUT/commit.txt"
cp "$SOURCE/image.txt" "$GRAPH_OUT/image.txt"
graph=(python3 -u tests/npu/afd_tp_recovery_a3.py run
       --image-record "$GRAPH_OUT/image.txt" --devices 0,1,2,3 --timeout 240)
for c in graph-ffn-tail graph-attn-layers; do
  "${graph[@]}" --case "$c" --out "$GRAPH_OUT/$c" --dry-run
done
```

预演后逐条执行。沿用第 6.8 节的独立容器、超时清理和重跑规则。若 debug10 目录已归档，修改 `SOURCE` 指向原镜像记录所在目录。

```bash
"${graph[@]}" --case graph-ffn-tail --out "$GRAPH_OUT/graph-ffn-tail"
"${graph[@]}" --case graph-attn-layers --out "$GRAPH_OUT/graph-attn-layers"
cat "$GRAPH_OUT"/*/summary.json
```

**G4 · F 完整事务图取消。** 先对照未加保护的 Eager 结果，验证正常输入经保护后数值不变，且 A 的两个 CS 载荷区均能观测到变化。随后 A 停发，F 两端各排队三次完整 Replay。测试图在 DR 后读取设备取消字，用同一条件选择合法层号 2、空载荷、单位缩放、零专家计数和零路由表。令起止专家均为 0；本例每个 F 有四个专家，故 CS 既无数据可发，也不走末分片的就绪标记写入。后续真实 W4A8 Layered GMM 和 CS 仍执行，无图内 Host 分支。

- 要求 `hit_ranks=[2,3]`，F 各有三个未完成 Event，排空后 `completed=cancelled=tails=3`，最终 `counts` 全零，`info` 只有层号非零。
- A 两端的 `peer_observations` 在取消前后摘要相同。脚本按字节比较本地 CAM 布局范围，包括 CS 就绪标记和载荷。快照只能证明最终内容相同，不能排除同值写入或瞬时写入。该结论仅适用于有图内保护的空事务，不外推至未保护的 F 图、单专家分片或 DR 已成功后才发生的取消。

**G5 · A 多层连续通信图取消。** 单张图连续执行层 2、5，每层均为 DS → CR → TP AllGather。先由 F 正常应答，对照两层各自的 Eager 输出。随后 F 只观察、不接收；两个 F 均看到两个 A 来源的首层 DS 就绪后才允许 Cancel。旧组始终有效，禁止用杀掉 F 的方式代替本例。

- 要求 `hit_ranks=[0,1]`，A 各有一个未完成 Replay，排空后两层 CR 和 AllGather 均为零。图内每层 DS 前采样的 `cancel_before_ds` 从正常轮的全零变为 `[0,1]`。
- 两个 F 在 `first_dispatch` 和 `last_dispatch` 记录各自窗口内两个来源的头部。层号由 2 变成 5，其他字段符合原路由，`post_cancel_dispatch=true`。**本例通过表示已复现 Cancel 后下一层 DS 仍写旧窗口，不能据此认为发送已被阻断。** 若不符合，保留日志排查，不把未观察到写入直接判为安全。

两例均要求 `summary.json` 为 `passed`、无 Abort、`evidence.json` 中四端证据完整，F 权重地址不变，A 原 TP 组身份不变且后续 8 轮通信正确。`hit_ranks` 只统计注入时提交 Replay 的一侧，另一侧核对 `peer_observations`。窗口读取失败、正常对照失败、未命中或超时均不计通过。

### 6.10 Step 2.1：AsyncPush FULL 服务恢复

在原 A3 宿主机执行本节，按 H1 至 H4 顺序验收。第 6.8、6.9 节是历史算子实验，G5 的通过条件与新版本相反。**需要重新构建包含本次三个原生算子的镜像。** 使用同一份 DeepSeek-V4-Flash ModelSlim W4A8 权重，固定双 A、双 F、FFN TP1 + EP4。沿用第 6.6 节的网络、设备配对、同步调度及直发设置，禁用前缀缓存。仅在确认对应 DIE 空闲后逐个启动容器。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
test -z "$(git status --porcelain)"
A3=tests/npu/afd_recovery_a3.py
MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
BASE=afd-a3:recovery-pinned
IMAGE=afd-a3:graph-$(git rev-parse --short HEAD)
mkdir -p afd-results
OUT=$(mktemp -d "$PWD/afd-results/service-graph.XXXXXXXX")
echo "OUT=$OUT"
git rev-parse HEAD | tee "$OUT/commit.txt"
docker ps
npu-smi info -m
npu-smi info | tee "$OUT/host.log"
docker image inspect "$BASE" --format '{{.Id}}' | tee "$OUT/base-image.txt"
python3 -u "$A3" build --push-only --base-image "$BASE" --image "$IMAGE" 2>&1 | tee "$OUT/build.log"
docker image inspect "$IMAGE" --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' | tee "$OUT/image.txt"
read -r ID REV < "$OUT/image.txt"
test "$REV" = "$(cat "$OUT/commit.txt")"
probe=(python3 -u tests/npu/afd_tp_recovery_a3.py run --image-record "$OUT/image.txt" --devices 0,1,2,3 --timeout 240)
run=(python3 -u "$A3" run --image "$ID" --model "$MODEL" --mode push)
tp1=("${run[@]}" --devices 0,1,2,3,8,9 --attention-tp 1)
tp2=("${run[@]}" --devices 0,1,2,3,8,9,10,11 --attention-tp 2)
"${tp2[@]}" --graph FULL --cases F1 A1 --dry-run | tee "$OUT/plan.txt"
```

**H1 · 生产算子与图排空。** 四个 DIE，合成输入和真实 Layered GMM。先确认构建与 Pybind、DS/DR/CS 三个 vendor 能力符号一致；每例独立容器。保留所有旧窗口直至设备同步，要求正常收发对照通过、四端证据完整、无 Abort、原 TP 组后续 8 轮正确。

```bash
for c in push-ffn-tail push-single-expert push-attn-layers push-late-cs push-empty-cs push-send-race; do
  "${probe[@]}" --case "$c" --out "$OUT/$c"
done
```

| 用例 | 验收条件 |
| --- | --- |
| `push-ffn-tail`、`push-single-expert` | F 每端排队 3 次，原始 DR 输出直接进入 GMM、CS，`completed=cancelled=tails=3`、`invalid=0`。载荷、路由和计数清零，缩放为 1，层号合法；A 窗口不变。单专家用例覆盖起止专家 0 同时也是末专家。 |
| `push-attn-layers` | 两个 A 均观察到 `[0,1]`，两层 CR 和 TP AllGather 零占位，F 两个来源的头部仍为层 2，整个布局快照不变，`post_cancel_dispatch=false`。 |
| `push-late-cs`、`push-empty-cs` | 非空 DR 已成功、CS 前 Cancel，A 窗口不变；反向对照在未取消时以零 token 末分片执行 CS，仅发布两个值为 1 的就绪字。 |
| `push-send-race` | 固定采样 3 轮，至少同一轮两个 F 在提交 CS 后、发出 Cancel 前的尾部 Event 均未完成。每轮都须正常排空，两个 A 对同一 F 的发布状态一致，只允许未发布或合法偏移，已发布分片的载荷逐字节匹配正常对照；改变载荷再次 Replay，A 窗口不再变化。 |

Event 表示队列有未完成工作，不能定位 Cancel 在 kernel 内的具体指令。窗口按有效布局逐字节比对，只能证明采样结果，不能单独证明无同值写、瞬时写或所有在途 DMA 的远端可见性。出现非法发布、设备异常或同步超时须保留日志并停止后续验收。

**仅补测 debug11 未命中的 CS 竞态。** 原 `c5ec4be` 的两端 F 在采样时已完成 7 KiB 发送。同步本次测试提交后，复用原镜像和前五项结果。以下命令在原宿主机仓库根目录执行，若已归档，调整 `SOURCE`。脚本只读挂载，另存测试提交号，镜像版本仍为 `c5ec4be`。

```bash
set -euo pipefail
SOURCE="$PWD/afd-results/service-graph.1yaAvE2C"
read -r ID REV < "$SOURCE/image.txt"
test "$REV" = c5ec4be40be1e763720bfcce2bc8915eb44349c8
test "$(docker image inspect "$ID" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" = "$REV"
RACE_OUT=$(mktemp -d "$PWD/afd-results/cs-race.XXXXXXXX")
echo "RACE_OUT=$RACE_OUT"
git rev-parse HEAD > "$RACE_OUT/commit.txt"
cp "$SOURCE/image.txt" "$RACE_OUT/image.txt"
race=(python3 -u tests/npu/afd_tp_recovery_a3.py run --case push-send-race
      --image-record "$RACE_OUT/image.txt" --devices 0,1,2,3 --timeout 240
      --out "$RACE_OUT/push-send-race")
"${race[@]}" --dry-run
"${race[@]}"
cat "$RACE_OUT/push-send-race/summary.json"
```

本例每个 A 发出 4096 行，隐藏维度 2048，每个 F 每轮向两个 A 合计回传 32 MiB BF16；`--payload-mb` 仅用于 AllReduce。三轮复用 TP 组和权重，每轮独立 CAM 窗口、取消字和 CS 图。旧窗口保留至三轮结束，避免未消费的就绪字污染下一轮。

查看 `summary.json`：`rounds[].pending_ranks` 是发出 Cancel 前尾部 Event 未完成的 F，`pending_after_copy` 是取消拷贝完成后仍未完成的 F，仅供诊断。两个 A 的 `ready` 每项只能为 0 或对应的前缀加 1（分片 0 为 1，分片 1 为 4097）。要求 `hit_rounds` 非空且 `status=passed`；仅有 `hit_ranks=[2,3]` 可能是跨轮命中，不能判通过。三轮均无双端同时命中为 `inconclusive`。任一轮断言失败即停止，不以其他轮成功抵消。

**H2 · 冷启动和空闲替换。** 每轮只替换一个实例；第一条命令同时完成 B2。A 请求 FULL，按 `graph.json` 记录实际解析模式；F 只用 FULL。H3 显式指定 A 的 FULL_DECODE_ONLY。

```bash
"${tp1[@]}" --graph FULL --cases F1 A1 --out "$OUT/h2-tp1"
"${tp2[@]}" --graph FULL --skip-b2 --cases F1 A1 --out "$OUT/h2-tp2"
```

**H3 · 在途故障和连续换代。** 每个容器连续三轮，沿用 D2 的首 token、旧流中止和故障端断连判据。第三轮再次替换 F1，检查前一轮替代的 A1 能作为健康实例排空并重捕。

```bash
for tp in tp1 tp2; do
  if [[ $tp == tp1 ]]; then cmd=("${tp1[@]}"); else cmd=("${tp2[@]}"); fi
  "${cmd[@]}" --graph FULL_DECODE_ONLY --skip-b2 --cases stream-F1 stream-A1 stream-F1 --out "$OUT/h3-$tp"
done
```

**H2/H3 正向验收。** 核对各目录的 `summary.json`、`graph.json`、`retirement.json`、`processes.json` 和 TP2 的 `tp.json`。每轮按同一 UUID 返回 ready，重放一致，进程与 CAM 退组符合第 6.6 节。图审计只读取 Worker 事件，不增设 Store 同步。

- 每个存活 Worker 依次 Cancel、完成设备同步、释放旧图；所有存活端同步后才允许首次释放。至少一个健康 F 在 Cancel 时有待完成批次，退出时无 pending 且接收循环已退出。新一代所有 rank 共享新的非零 epoch，F 已提交新图，A 保持原有捕图桶和解析模式。
- 健康 PID、runner、模型、A 图管理器或 F Layered 执行器、权重地址摘要和原 TP 组身份不变；对比连续各轮同一 Worker 的 `allocated`、`reserved`，排查持续增长。地址摘要不证明权重内容一致。
- 两个 A 的单请求及四提示请求均对照各自冷启动重复基线，文本、token ID、结束原因一致，人工核对答案为 42。每个 A rank 在 ready 后的 HTTP 请求区间至少命中两个实际图桶，不计内部 dummy 验证。若 FULL 被解析为 FULL_DECODE_ONLY，只计实际路径，不能声称原生 FULL 已通过。

**H4 · 失败隔离与 Eager 回归。** 每条命令使用新容器。两例失败注入只验证隔离，不能计为成功恢复。

```bash
"${tp2[@]}" --graph FULL --skip-b2 --cases cancel-F1 --out "$OUT/h4-timeout"
"${tp1[@]}" --graph FULL --skip-b2 --cases recapture-F1 --out "$OUT/h4-recapture"
"${tp1[@]}" --skip-b2 --cases F1 --out "$OUT/h4-eager1"
"${tp2[@]}" --skip-b2 --cases A1 --out "$OUT/h4-eager2"
cat "$OUT"/*/summary.json
```

- TP2 沿用 D3 的 240 秒单 rank 超时，任何存活端均不得释放旧图或销毁旧 CAM。TP1 在旧组已退、F 已提供新图服务、A1 即将重捕时注入异常，核对 `injection.json` 的 PID、rank、UUID 和 `afd.graph.recapture`，替代 F1 不得 ready。
- 两例均要求存活进程不重启、变更终态 failed、重放一致、A 持续 503。最后两条不传 `--graph`，按 Eager 正向标准验收。每阶段只接受 `status=passed`；失败、缺证据、未命中和超时均保留原目录，定位后另建目录重跑。

### 6.11 Step 2.1：AsyncPush TP2 图恢复补测 H5～H8

沿用第 6.10 节 debug11 通过的运行环境。**仅在原宿主机执行，使用同一个 Bash 终端，四项各用新容器。** 不重跑 H1～H4，不编译算子。同步本次测试提交后，按镜像 ID 和版本标签复用原 Push-only 镜像；`--mount-harness` 只读覆盖驱动、注入器及 msprof 助手，容器内核验三者的 SHA-256。测试提交与镜像版本分开记录。

固定使用 0～7：A0=0,1，A1=2,3，F0=4,5，F1=6,7。A 显式请求 `FULL_DECODE_ONLY`，F 为 `FULL`。在当前 DSA 后端上这与 H2 请求 FULL 后的实际路径一致。每项开始前确认 8 个 DIE 空闲，避免其他进程占用；H8 需为 8 个 Worker 预留 trace 空间。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
test -z "$(git status --porcelain)"
MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
test -f "$MODEL/config.json"
ID=sha256:a72accc1dd4ff035b2f8bfb7f285f861bc5c709ae68f167b53532ca32c481c67
REV=c5ec4be40be1e763720bfcce2bc8915eb44349c8
test "$(docker image inspect "$ID" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" = "$REV"
mkdir -p afd-results
OUT=$(mktemp -d "$PWD/afd-results/graph-extra.XXXXXXXX")
echo "OUT=$OUT"
git rev-parse HEAD | tee "$OUT/commit.txt"
echo "$ID $REV" | tee "$OUT/image.txt"
sha256sum tests/npu/afd_recovery_{a3,inject,skew}.py > "$OUT/harness.sha256"
docker ps
npu-smi info -m
npu-smi info | tee "$OUT/host.log"
df -h "$OUT"
tp2=(python3 -u tests/npu/afd_recovery_a3.py run --image "$ID" --mount-harness
     --model "$MODEL" --mode push --attention-tp 2 --devices 0,1,2,3,4,5,6,7
     --graph FULL_DECODE_ONLY --skip-b2 --all-buckets)
cycles=()
for i in {1..6}; do cycles+=(F1 A1); done
extra() {
  local name=$1
  shift
  "${tp2[@]}" --out "$OUT/$name" "$@" --dry-run | tee "$OUT/$name.plan"
  "${tp2[@]}" --out "$OUT/$name" "$@" 2>&1 | tee "$OUT/$name.log"
  cat "$OUT/$name/summary.json"
}
```

**共同判据。** 沿用 H2/H3 的进程、原生组、图排空、CAM 退组、四端同 UUID ready、重放和固定问答判据。每个容器先重复冷启动基线，恢复后按 A 和请求规模分别对比文本、token ID、结束原因，并人工核对答案为 42。每项必须完成全部指定轮次，任何未命中、失败或超时均保留原目录；不要在已有结果目录续写。四项共 15 次服务变更，B1 不单独计轮。H7 显存和 H8 设备证据另判，不能仅凭服务 `status=passed` 宣告这两项通过。

**H5 · 全桶真实 Replay，1 轮。** 两个 A 分别发单、双、四提示请求。双提示响应为 `A*.pair.*.json`。每次只在相应规模的 HTTP 请求期间记录同大小的桶，排除预热、内部 dummy 和其他规模请求。检查冷启动和替换 F1 后两个 `graph.json`，A 的 4 个 rank 均须捕获并实际命中 `[1,2,4]`，不能用捕图列表代替 Replay。

```bash
extra h5-buckets --cases F1
```

**H6 · Store 所有者故障，1 轮。** 旧 A0 进程组清空后，只有 A1、F0、F1 接收变更，替代 A0 在新端口启动。对照两份 `store.json`、`stopped.json` 和 `target.json`：从容器 TCP 监听表与进程文件描述符交叉核对，冷启动 12499 和新端口 12500 分别归当代 A0 的 CAM rank 0 Worker，PID 与 epoch 均换代，新 UUID 正确。健康六个 rank 排空、退组并重捕。

```bash
extra h6-owner --cases A0
cat "$OUT/h6-owner"/{00-cold,01-A0}/store.json
```

**H7 · 连续换代，12 轮。** 一个容器内交替替换 F1、A1 各 6 次，保留 A0、F0。每轮均执行 H5 的推理及三桶校验。检查 `memory.json` 的 `rounds=12`、常驻 rank 0、1、4、5 和各 13 组显存样本（冷启动加 12 轮，单位字节）。仅比较同一 Worker；首次重捕可建立缓存，以该次为基线。之后 `allocated`、`reserved` 最大值均不超过基线时为 `stable`；出现增长为 `needs_review`，逐轮对照 `graph.json` 判别一次性台阶和持续增长，持续增长或 OOM 不通过。替换过的槽位仍按每轮存活身份核验，不拼接不同进程的显存。此项只说明采样区间内的分配器表现。

```bash
extra h7-soak --cases "${cycles[@]}"
cat "$OUT/h7-soak/memory.json"
```

**H8 · 在途 F1 故障与 CANN/HCCL 时间线，1 轮。** 先检查容器内工具选项。B1 后对原 8 个 Worker 动态附加，开始采集后才发起两条流式请求。沿用 H3 首 token、旧流中止及恢复判据。替代 F1 不附加。原 F1 被 SIGKILL，采集尾部可能丢失；不得以健康六端正常退出推断其远端写入已经完成。

```bash
docker run --rm --entrypoint /bin/bash "$ID" -ec '
  for env in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh; do
    if [[ -f "$env" ]]; then source "$env"; break; fi
  done
  command -v msprof
  msprof --help' 2>&1 | tee "$OUT/msprof-help.log"
extra h8-trace --msprof --cases stream-F1
ROUND="$OUT/h8-trace/01-stream-F1"
cat "$ROUND/timeline.json"
docker run --rm -v "$ROUND:/trace" --entrypoint /bin/bash "$ID" -ec '
  for env in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh; do
    if [[ -f "$env" ]]; then source "$env"; break; fi
  done
  shopt -s nullglob
  profiles=(/trace/*-*/PROF_*)
  (("${#profiles[@]}" > 0))
  errors=0
  for p in "${profiles[@]}"; do
    msprof --export=on --output="$p" || errors=1
  done
  exit "$errors"' 2>&1 | tee "$OUT/h8-export.log"
```

1. 核对 8 份 `<槽位>-<PID>/attach.log` 和原始 `PROF_*`，逐一检查导出结果。缺少存活端采集将报错；缺少故障端文件记为 `incomplete`，文件齐全也仅为 `needs_review`。动态附加不支持或无法导出时，保留日志，不能用无采集的功能轮替代。
2. 用 `timeline.json` 的 UUID、新旧 epoch、物理 DIE、PID、rank、旧通信名和本地窗口地址范围关联 `graph.json`、`retirement.json` 与设备事件。分清不同设备的地址空间；远端映射需由传输记录对应，不能只比较数值地址。用采集工具的时钟映射对齐主机 `wall_ns`，用 `ns` 复核故障及存活端 Cancel、设备同步、旧图释放的先后。Cancel 记录是主机入口，不代表取消字已在设备生效。
3. `first_release` 是六个存活 rank 中最早的旧图释放事件，在候选确认及旧 CAM 销毁之前。包含故障 F1 在内，若能确认所有旧 DS/CS 的最后一次远端写入完成时间加对时误差仍早于此界限，可判本轮通过。若晚于此界限，需查实际旧组销毁时间；确认写入晚于销毁则失败。只有算子结束、主机提交、缺少远端完成事件或被杀端尾部不全，均记为证据不足。保留原始数据和人工判读依据，不能自动判安全。

### 6.12 H6 诊断：替换 A0 与 A1 的新图验证对照

`graph-extra.AWUSf3FV` 的 H5 已通过；H6 八个 rank 都已捕获新图，六个存活 rank 在等 `probe`，四个 F 的接收线程先后报 507011。此处只定位替代 A 首次验证停在哪一步，不改恢复协议、等待时限或同步顺序。

同步诊断提交，在原 A3 宿主机**重新执行第 6.11 节的第一个准备代码块**，取得新 `OUT`、`tp2` 和 `extra`，复用原镜像及 0～7 号 DIE。跳过 H5～H8 的用例命令。先跑 TP2 A1 对照，再单独跑 TP2 A0。每次确认设备空闲；若发生设备异常，先保留整批目录并确认设备正常，再进行其他实验。

```bash
extra diag-tp2-a1 --diagnose-graph --cases A1
extra diag-tp2-a0 --diagnose-graph --cases A0
```

仅当需要区分 TP 协同与 A0 角色差异时，另用 0～5 号 DIE 补 TP1 A0。若因 `set -e` 退出，重新执行准备块，使用新目录。

```bash
python3 -u tests/npu/afd_recovery_a3.py run --image "$ID" --mount-harness \
  --model "$MODEL" --mode push --attention-tp 1 --devices 0,1,2,3,4,5 \
  --graph FULL_DECODE_ONLY --skip-b2 --all-buckets --diagnose-graph \
  --cases A0 --out "$OUT/diag-tp1-a0" 2>&1 | tee "$OUT/diag-tp1-a0.log"
```

**取证。** 仅单轮图模式 A0/A1 可启用此选项。每个 Worker 从新图捕获后开始写入用例根目录的 `verify-<UUID>-<CAM rank>.jsonl`，核对 `01-*/target.json`、PID 和新 epoch，按同机单调时钟 `ns` 排序。诊断覆盖到 `verified`，不改变原通过判据。出现超时也要归档未完成的 JSONL、各端日志及 `plog/`（以 CANN 实际输出为准）。

- A：依次看 `verify_afd_graph`、`_dummy_run`、`run_fullgraph`、有限值读取 `finite_item` 和设备同步 `synchronize`。Replay 调用返回不等于设备执行完成。之后检查 `_run_attention_startup` 内的发送、接收和 `wait_graph_device`。
- F：`_submit_graph` / `_complete_graph` 的起止、异常、累计提交数 `replays` 和 `pending` 反映接收批次进度。正常接收也会等待下一笔请求，不能单凭 pending 判定卡死。
- 全员：`_publish.end` 表示本 rank 的 probe 已写入，`phase.end` 表示全员屏障完成。先找未发布的 rank，再结合其最后事件定位。外层 `verify_session.end` 和 `verified` 才表示后续校验也已返回。
- 若捕图后仍未验证完成，后台约每 45 秒保存一次 `stall` 线程栈，最多两次。F 在 pending 时仅尝试读取本地新窗口各来源的 5 个 int64 头字段，`headers.end` 按 A 的 CAM rank 排列。结合 TP 域对比首字、层号、末字及两次采样变化；非原子快照不能单独证明 DR 阻塞或远端写入完成。只有 `headers.begin` 或出现 `headers.error` 时，按缺少窗口证据处理，不推断为空事务。

### 6.13 H6 诊断：物理 DIE 交叉与原生 TP2 重建

`graph-extra.8gwHB7GU` 的替代 A0 在捕图前的 `profile_run` 暴露 507899，清理时又报 507018（AICPU allreduce）。与八端捕图后 F 报 507011 的故障分开判读。先隔离原生 TP，再对调两个 A 的物理设备；本节不增加服务恢复中的 collective、屏障或重试。

同步本次测试提交，在原 A3 宿主机**重新执行第 6.11 节第一个准备代码块**，复用原 Push-only 镜像和只读脚本挂载。保留 `OUT`、`ID`、`MODEL`，不执行 H5～H8。接着在同一 Bash 终端定义：

```bash
probe() {
  local name=$1 tp=$2 devices=$3 case_name=$4
  shift 4
  local cmd=(python3 -u tests/npu/afd_recovery_a3.py run --image "$ID" --mount-harness
             --model "$MODEL" --mode push --skip-b2 --collect-plog --attention-tp "$tp"
             --devices "$devices" --cases "$case_name" --out "$OUT/$name" "$@")
  "${cmd[@]}" --dry-run | tee "$OUT/$name.plan"
  "${cmd[@]}" 2>&1 | tee "$OUT/$name.log"
  cat "$OUT/$name/summary.json"
}
normal=0,1,2,3,4,5,6,7
swapped=2,3,0,1,4,5,6,7
graph=(--graph FULL_DECODE_ONLY --all-buckets)
npu-smi info -m | tee "$OUT/mapping.log"
```

以下每条单独执行，每次使用新容器，确认所需 DIE 空闲且健康。失败先留存目录并检查设备，勿自动循环；若终端因 `set -e` 退出，重新准备新目录，再执行尚未完成的对照。

**P0a · 原生 TP2 独立对照。** 先跑 2,3，再跑 0,1。

```bash
probe native-23 2 2,3 native-tp
probe native-01 2 0,1 native-tp
```

- 只使用所选两个 DIE。沿用驱动的镜像、模型目录检查和脚本哈希校验；不加载模型、不启 AFD 服务、不建 CAM、不捕图。两个进程用 vLLM 的 HCCL TP 组执行 BF16 AllReduce、AllGather，逐项同步并检查全部元素。待两端均完成，强杀旧进程，确认退出及进程组清空，在原 DIE 上用新进程重新建组。每代独立超时，第二代正常退组。
- 要求 `summary.json` 为 `passed`，`00-native/stopped.json` 两个退出码均为 -9。对照两代 `00-native/`、`01-native/` 的 `rank-{0,1}.json`：物理 DIE 正确，PID 换代，结果依次为 3 与 [1,2]、7 与 [3,4]。通信名与流号可在不同进程中复用。失败查看各自 `rank-*.log` 的最后阶段及异常；`tp.created` 只表示建组 API 返回，不能代替设备通信成功。
- 首代失败说明基线未建立；只有首代成功、次代失败才支持重建相关的判断。若同一对 DIE 在无 CAM 时也复现相同设备错误，优先排查驱动、设备与原生通信。通过仅覆盖轻载、空闲时强杀的 TP 路径，不能排除模型内存压力、其他组或并发时序的影响，不计入服务验收轮次。

**P0b · 服务交叉对照。** 仅交换两个 A 的 DIE，F0=4,5、F1=6,7，A0 仍为 CAM Store 所有者。先测交换布局；原布局用于相同采集条件下的配对对照。

保留 `--devices` 的槽位顺序。CANN 要求每个进程的可见设备按编号升序排列，驱动仅对独立探针使用的设备集合排序。检查 `swap-a0.plan`：预检为 `0,1,2,3,4,5,6,7`，A0 为 `2,3`，A1 为 `0,1`；`preflight.log` 应报告 `Visible DIEs 8`。单个槽位内部或 `native-tp` 的逆序编号会在启动前被拒绝。若 P0a 已通过、P0b 因预检报 EE2002 中断，同步脚本并重新准备新目录后直接从 `swap-a0` 开始。

```bash
probe swap-a0 2 "$swapped" A0 "${graph[@]}"  # 替换 2,3
probe swap-a1 2 "$swapped" A1 "${graph[@]}"  # 替换 0,1
probe base-a1 2 "$normal"  A1 "${graph[@]}"  # 替换 2,3
probe base-a0 2 "$normal"  A0 "${graph[@]}"  # 替换 0,1
```

**P1 · 若仍需区分 TP 和图路径。** TP1 保持 A0 在 DIE 0、A1 在 DIE 2，F 不挪卡；TP2 Eager 沿用原布局。

```bash
probe graph-tp1-a0 1 0,2,4,5,6,7 A0 "${graph[@]}"
probe eager-tp2-a0 2 "$normal" A0
```

服务轮沿用原 B1、正向恢复、推理及相应图模式判据。单独启用 `--collect-plog` 从启动起保留 `plog/`，后台约每 10 秒向 `devices-timeline.log` 追加带时间戳的 `npu-smi info`，不启用 `--diagnose-graph` 的方法包装。核对 `*.launch.json`、`tp-*-bind.json` 的 `die`、`graph.json` 的 `native.die` 和 `stopped.json`。若替代进程在绑定或捕图前失败，用其启动日志、PID、plog 及设备时间线定位首个错误。快照可能错过瞬态，缺日志按证据不足处理。

仅比较**同一阶段、同一报错**：两种角色都在同一物理对失败，优先查该设备对；A0 跨设备失败且 A1 对照正常，优先查 A0 特有路径，不能直接断定 Store 故障。TP2 Eager 同样失败则不依赖捕图；TP1 通过只表明缩小 TP 后未复现。全部通过记为未复现，不据此认定已修复。

### 6.14 图恢复异常传播：R1、R2

仅验证软件异常传播和失败隔离。使用第 6.10 节开头的环境准备命令，**从包含本次生产修复和测试脚本的提交重建 Push 镜像**，核对镜像 revision 并设置 `OUT`、`tp1`、`tp2`。不能只在 `c5ec4be` 上挂载脚本。每例独立容器，均先通过冷启动及基线推理。R1 在新镜像执行 B2，R2 复用该结果。

```bash
"${tp2[@]}" --graph FULL_DECODE_ONLY --cases receiver-F1 --out "$OUT/r1" 2>&1 | tee "$OUT/r1.log"
"${tp1[@]}" --graph FULL_DECODE_ONLY --skip-b2 --cases profile-A0 --out "$OUT/r2" 2>&1 | tee "$OUT/r2.log"
```

| 轮次 | 注入边界 | 必要证据 |
| --- | --- | --- |
| R1 | 替换 F1；健康 F0 首个 rank 在新图入队、发布 service 且本地验证进入 probe 等待后，从接收线程的 `_complete_graph` 入口抛错 | `probing` 记录包含在途 Replay；F0 保持进程身份并返回 failed，其他存活 rank 从 Store 读到原错 |
| R2 | 替换 A0；以 TP1 隔离初始化路径，在新 Store 建连后、Worker 绑定前的 `profile_run` 入口抛错 | `holding` 记录确认发布后暂留 Store 所有者；其进程仍在时所有存活 rank 读到原错并完成失败检查 |

检查各轮 `summary.json` 为 passed，以及 `01-*/` 下的 `injection.json`、`propagation.json`、`failure-checks.json`、`retirement.json` 和 `replacements.json`。脚本按 UUID、epoch、PID 和 CAM rank 核对证据。注入后 30 秒内且在控制期限前，存活实例应全部进入 failed，同一请求重试仍为 failed，存活 A 拒绝推理（503），无 verified 或 ready，旧组只退役一次。30 秒含驱动轮询与复查，仅作为本实验上限，不代表生产恢复时间承诺。R2 验证结束后释放测试门，最迟 60 秒或本地期限自动解除。

没有命中注入、只观察到进程退出、Store 断连或超时均不通过。这里注入的是 Python 异常，不模拟设备故障，也不验证 H6 触发根因或 H8 远端写入时序。

### 6.15 H6：启动阶段取证

仅在原 A3 环境执行。复用通过 R1/R2 的镜像和同一权重，挂载本次测试脚本，不用旧版生产镜像做新验收。下面的命令一次只启动一个容器。先跑同物理 DIE 的 A1 对照，再跑 A0；如出现设备异常，停止后续实验，保留原目录，确认设备恢复后再继续。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
test -z "$(git status --porcelain)"
ID=sha256:11c7b8912a7a291dab7fe56c6dcc5898befbae8f15292dea70db5278337cfed9
REV=489900b19bc526975fdaac79b8311d5a74134934
test "$(docker image inspect "$ID" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" = "$REV"
MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
mkdir -p afd-results
OUT=$(mktemp -d "$PWD/afd-results/evidence.XXXXXXXX")
echo "OUT=$OUT"
git rev-parse HEAD | tee "$OUT/commit.txt"
echo "$ID $REV" | tee "$OUT/image.txt"
docker ps
npu-smi info -m
npu-smi info | tee "$OUT/host.log"
df -h "$OUT"
EVIDENCE=tests/npu/afd_recovery_evidence.py
trace=(python3 -u tests/npu/afd_recovery_a3.py run --image "$ID" --mount-harness
       --model "$MODEL" --mode push --attention-tp 2 --graph FULL_DECODE_ONLY
       --all-buckets --skip-b2 --forensics)
collect() {
  local name=$1 case=$2 devices=$3 rc=0
  local cmd=("${trace[@]}" --devices "$devices" --cases "$case" --out "$OUT/$name")
  "${cmd[@]}" --dry-run | tee "$OUT/$name.plan"
  "${cmd[@]}" 2>&1 | tee "$OUT/$name.log" || rc=$?
  if [[ -f "$OUT/$name/01-$case/target.json" ]]; then
    python3 "$EVIDENCE" "$OUT/$name/01-$case" > "$OUT/$name.json"
  fi
  return "$rc"
}
collect h6-a1 A1 2,3,0,1,4,5,6,7
collect h6-a0 A0 0,1,2,3,4,5,6,7
```

**判读顺序。** 服务功能仍按第 6.11 节判定。失败时也可单独运行 `python3 "$EVIDENCE" "$OUT/h6-a0/01-A0"`。仅分析单轮目录。保存原始日志、镜像、`plog/`、`devices-timeline.log` 和同时间段宿主驱动、slog 记录，勿只保留摘要。

1. `startup-*.jsonl` 在替代 A 初始化前安装，记录原生组初始化、模型加载、建组、预热、profile、KV、捕图；存活端由本地同步完成开始记录。按 PID、物理 DIE、UUID、epoch 对齐。对照 `store.enter`、`store.returned` 和 `sockets.jsonl` 的首个监听样本、连接状态变化（每 250 ms 采样，0A 监听、01 已连接）。回调时间不是监听时间；区分等连接与进入组后等待。探针不连接 Store。
2. `tp_host_prefix_equal` 只比较替代 A 两个 rank 在相同边界之前经 TP coordinator 可见的调用顺序、形状、类型和维度；空值表示无可比调用。差异需核对分支，返回不代表设备完成，不能覆盖原生内部或已捕获图内的通信。分配器计数不等于可用物理内存。
3. 用 `verification` 和原始 `verify-*.jsonl` 区分 Replay 提交、有限值读取、同步、CAM 回环及 probe 发布；本模式不从诊断线程读取设备头。缺文件、时间段或错误现场记证据不足。仅在开启包装后出现的现象，先在同布局仅开 `--collect-plog` 对照。
4. `signals` 保留日志行号和 PC 相对偏移。按原镜像、设备、PID、stream/task 和 kernel ID 对齐 plog、slog、驱动告警及算子二进制；例如历史 `+0x18f8` 需要原 `c5ec4be` 镜像的实际加载映射，不能用当前同名算子直接归因。区分首发与清理阶段错误；只见分配失败、AllReduce 或断连时不判普通显存不足、通信组故障或 Store 根因。

### 6.16 H8：独立系统采集和旧窗口比对

**已有取证包直接离线复核，无需重跑 H6/H8。** 在仓库根目录设置 `DEBUG12` 为两份压缩包的所在目录：

```bash
EVIDENCE=tests/npu/afd_recovery_evidence.py
python3 "$EVIDENCE" "$DEBUG12/h68-review.dI5ZQEEL.tar.gz" \
  --msprof-review "$DEBUG12/h8-msprof-review.kJVCZbLE.tar.gz"
```

主包只将指定的 H8 记录和内存 CSV 暂存到临时目录，合计上限 32 MiB。可选的第二个包按 UUID 和新旧 epoch 核对。只复核 `examples-error.json` 中的候选，排除 C 计数器和 M 元数据；仅从错误码字段识别 507011、507899、507018。比较 `inspected` 和 `candidates`，不能把抽样复核当作扫描完整 trace。原始服务结论保留在 `service`。

**仅在需要新采集时**，在同一 Bash 环境沿用第 6.15 节的准备命令及 `collect` 定义，两项 H6 用例无需重跑。只做一轮在途 F1 硬杀。确认 0～7 号 DIE 空闲且没有其他 profiler。此模式独占系统采集，不叠加 `--msprof` 的动态附加，也不依赖旧 F1 退出时刷新 trace。

```bash
docker run --rm --entrypoint /bin/bash "$ID" -c '
  for env in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh; do
    if [[ -f $env ]]; then source "$env"; break; fi
  done
  command -v msprof && msprof --help' > "$OUT/msprof-help.txt" 2>&1
for opt in sys-devices sys-period sys-hardware-mem; do
  grep -F -- "--$opt" "$OUT/msprof-help.txt"
done
collect h8 stream-F1 0,1,2,3,4,5,6,7
cat "$OUT/h8.json"
```

系统采集后 msprof 会自动导出，系统模式下 `--clear` 无效。脚本先检查恢复后推理，再等待采集器退出。自启动起给 180 秒采样另加 15 分钟导出预算，正常退出立即收尾。达到上限或观测中断时，脚本在终止独立进程组前记录 `kill_requested`、PID、时间及原因。历史记录中没有该标记的 `-9` 不能推断信号来源。

若自动导出未完成或缺少内存 CSV，保留原数据，仅对本轮独立导出并重新生成报告：

```bash
docker run --rm -v "$OUT/h8/01-stream-F1/system:/capture" --entrypoint /bin/bash "$ID" -ec '
  for env in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh; do
    if [[ -f "$env" ]]; then source "$env"; break; fi
  done
  for p in /capture/PROF_*; do
    test -d "$p"
    msprof --export=on --clear=off --output="$p"
  done' 2>&1 | tee "$OUT/h8-export.log"
python3 "$EVIDENCE" "$OUT/h8/01-stream-F1" | tee "$OUT/h8.recheck.json"
```

**采集与服务分开判定。** 检查 `01-stream-F1/system/{collector.jsonl,msprof.log,PROF_*}`。原始 `summary.json` 只检查各 DIE 是否有原始数据。离线报告的 `profiler` 分别给出进程返回码、终止请求、同一 PROF 目录的自动和独立导出完成标记、各 DIE 的计数器时间范围。仅使用该目录最新的 `npu_mem_*.csv`，以主机墙钟对齐 SIGKILL 至最后一个存活端旧组销毁返回。八个 DIE 均覆盖该区间且区间内相邻样本最大间隔不超过 1 秒，才记 `coverage=counters_only`；此阈值只筛查采样中断。缺采样、导出未确认或主机证据残缺时为 `incomplete`。独立导出可补全证据，非零返回码单独保留；证据齐全仍仅为 `needs_review`。设备占用变化不定位某个映射的释放时间。服务是否通过按原流式恢复和推理判据独立记录。

**旧会话证据。** `victim-*.jsonl` 是旧 F1 进入批次完成等待及其同步返回的主机边界，最后一行可能截断。`startup-*.jsonl` 记录每个存活 Worker 在本地同步后、既有全员排空确认及新组创建后、旧图释放后且 candidate 发布前的三次本地旧窗口快照。只读本地有效范围，仅写出分区摘要和就绪字；不接触已退出的进程或销毁后的地址。记录旧组 destroy 调用起止，不把旧图释放或函数返回视为物理解除映射时刻。读取和记录会扰动时序。

- `local_to_quiescent` 有变化时，先看首次读取是否早于其他 rank 的同步完成。A 的 `cs_flag_from_6/7` 属于 F1；共享 CS 载荷变化本身不能归到单个 F。存活 F0 的 `ds_N` 只对应 A rank N 写到 F0 的分区。
- `changed_after_quiescence` 非空表示相同旧窗口在全员确认后仍发生变化。核对原始快照、通信组、地址和设备事件，区分未排空写入、本地修改及布局错误；暂停安全性结论。摘要相同不能排除同值写、两次采样之间的写或 A 写向被杀 F1。
- `remote_write_completion=unproven` 表示仍需驱动或厂商提供带旧映射身份、写入完成和解除映射或复用时刻的记录。只有可关联且时钟误差可界定的 DS/CS 和映射事件才能判定先后。系统内存采样、算子计数和恢复成功都不能代替这些记录。

离线复核已有精简包可执行 `python3 "$EVIDENCE" /path/to/h8-review.9gjYGeF8.tar.gz`，只读检查时间线及被杀端的短导出，不解包。新一轮用 `python3 "$EVIDENCE" "$OUT/h8/01-stream-F1"`，保留容器原始目录。

### 6.17 D5：故障端窗口的安全条件

先取得适用于目标版本的 CANN/HCCL 和驱动说明，记录硬件、互连、固件、驱动、HCCL 与 CANN 实际版本、镜像 ID、答复来源和限制。不能用工具版本代替已加载库版本。以下问题针对使用 HCCL `windowsIn` 的 Ascend C `DataCopy` / `DataCopyPad`，普通 collective 的完成语义不能替代。

1. 接收进程被 SIGKILL 后，存活端持有的旧映射何时失效？失效前已准入但尚未提交的写能否命中新分配？旧映射的引用、撤销和物理页复用分别由谁保证？
2. 发送或接收进程异常退出时，已提交写如何完成或不可逆撤销？失败如何通知存活 Worker？哪些错误意味着不能再复用设备或原生组？
3. `MTE3_S`、算子返回、发送端 `torch.npu.synchronize()` 和旧组销毁分别保证源缓冲可复用、目标可见或跨代隔离中的哪一项？是否有故障路径适用的完成确认接口？

明确覆盖上述故障路径且满足隔离要求时，按适用版本记录依据。若明确不支持，停止该组合的安全放行，评估底层正式支持的映射保留或撤销能力。等待答复期间可先做第 6.18 节的可观测行为取证。若依靠实验判定跨代隔离，仍需取得下述事件，不重复 H6/H8 服务轮次：

- 分别覆盖 A → F 的 DS（包括零 token 头）和 F → A 的 CS。保留正常对照，分别在有可确认的在途写时终止目标端或发送端。按旧 epoch、源/目标 DIE、映射身份、偏移和事务关联提交、远端完成或不可逆撤销、解除映射及首次复用。不得用已释放地址主动探测。
- 对每条旧写核对时间误差上界：写入在相应映射失效前完成，或传输层可证明失效时已阻断旧访问且复用后不能落入新对象。发现跨代写入即失败。未命中竞态、缺事件、仅有本地同步或采样摘要均记为证据不足。若只能确定存活端旧组的销毁时间，不据此给被杀端判通过。

### 6.18 D5：双端 DS/CS 算子取证

本节可先于厂商答复执行。用[独立探针](afd_peer_loss_a3.py)观察目标端或发送端被杀时的发布、取消和排空，不重跑 H6/H8。每例一个隔离容器，一次正常对照和一次条件注入。复用 debug12 的 Push-only 镜像、原生算子和 `NativeHarness`，只读挂载新启动器和探针。不加载权重，不启动服务，不换代、重建组或复用窗口。

**准备。** 在原 A3 宿主机同步本次提交。核对镜像及驱动环境，确认目标 DIE 空闲并独占。以下命令只预演，不启动容器。设备按物理 ID 递增，映射到同序 rank；实测前保存固件、驱动、CANN、HCCL 版本和互连信息。

```bash
cd /home/cyz/afd-plugin-a3-step21
set -euo pipefail
umask 077
test -z "$(git status --porcelain)"
ID=sha256:11c7b8912a7a291dab7fe56c6dcc5898befbae8f15292dea70db5278337cfed9
REV=489900b19bc526975fdaac79b8311d5a74134934
test "$(docker image inspect "$ID" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" = "$REV"
mkdir -p afd-results
OUT=$(mktemp -d "$PWD/afd-results/d5.XXXXXXXX")
echo "OUT=$OUT"
git rev-parse HEAD | tee "$OUT/commit.txt"
echo "$ID $REV" | tee "$OUT/image.txt"
docker ps
npu-smi info | tee "$OUT/devices.before.txt"
probe=(python3 -u tests/npu/afd_tp_recovery_a3.py run
       --image-record "$OUT/image.txt" --timeout 240)
for c in ds-target cs-source ds-source cs-target ds-empty-target ds-empty-source; do
    dies=0,1
    if [[ "$c" == ds-empty-* ]]; then dies=0,1,2; fi
    "${probe[@]}" --case "$c" --devices "$dies" --out "$OUT/$c" --dry-run
done
```

| 顺序 / `case` | 通信与进度见证 | 条件命中后被杀的 rank | 仍可观察 |
| --- | --- | --- | --- |
| 1 · `ds-target` | A0 → F0，F0 见证 | 1 / F0 | A 的尾事件、Cancel 与设备同步；无法再观察 F0 窗口 |
| 2 · `cs-source` | F0 → A0，A0 见证 | 1 / F0 | A 的 CS 发布与载荷 |
| 3 · `ds-source` | A0 → F0，F0 见证 | 0 / A0 | F 的 DS 头、载荷与索引 |
| 4 · `cs-target` | F0 → A0，A0 见证 | 0 / A0 | F 的尾事件、Cancel 与设备同步 |
| 5 · `ds-empty-target` | A0 → F0 + F1，F0 见证 | 2 / F1 | A 和 F0；F1 仅有正常对照 |
| 6 · `ds-empty-source` | 同上 | 0 / A0 | F0 的完整路径和 F1 的零 token 头 |

**单例实测。** 先执行第 1 例。每次只按表改 `c` 和 `dies`，前四例用 `0,1`，末两例用 `0,1,2`。检查结果及设备健康后再手工执行下一例，每例使用新目录。不要并发或循环注入。

```bash
c=ds-target
dies=0,1
rc=0
"${probe[@]}" --case "$c" --devices "$dies" --out "$OUT/$c" || rc=$?
echo "exit=$rc"
cat "$OUT/$c/summary.json"
npu-smi info | tee "$OUT/$c/devices.after.txt"
```

**触发与边界。** A、F 各 TP1；32768 行、隐藏维度 2048、top-k 1。DS 发送动态量化的全 1 输入（约 65 MiB，另有索引和头），CS 使用合法单专家批次元数据及 128 MiB BF16 全 1 载荷。DS 不能传空批次，故另用 1A2F 把全部 token 路由到 F0，让 F1 只收零 token 元数据。先对照 Eager 预热与正常 Replay 的发布和完整有效数据；全员同步的空闲期只清理接收端自有布局，排除旧值。

- 父进程独立托管本轮子进程。观察端就绪后仅提交一次单算子 Replay。接收端本地看到与对照一致的首 32 字节且随后读取的 ready 仍为 0，发送端再确认图尾 Event pending，时间顺序成立才向指定子进程发 SIGKILL。无后置延迟算子。未命中不注入，正常排空并对照。空目标两例的 `other_destination` 只证明同一 DS 的 F0 路径有进度，不能证明 F1 头部写入已提交。
- 发信号后立即通知存活端停止提交、复制 Cancel 字并做本地设备同步。父进程核对被杀子进程退出码 `-9`，确认存活端全体同步完成后，仍存活的接收端才做两次完整本地采样。注入后不调用跨端 collective，不主动销毁旧组，不读取故障端地址。探针持有组和图至采样结束，随后退出隔离进程。这里不验证生产退组或新分配。
- 观察、Event 查询、发信号、进程退出和设备资源撤销是不同事件。首块出现不表示其余块仍在途，Event pending 不等于远端写未完成，`reaped` 是父进程确认退出的时刻。D2H 非原子，两次摘要相同也不能排除同值写、瞬态变化或更晚的写。rank 0 兼任测试进程组 Store 所有者，关联日志时单列断连与设备错误。

**判读和回传。** 保存整个 `$OUT`（包括异常与未命中），按故障时间另附宿主机设备日志。不要把本节计入服务恢复成功率。

- `summary.json` 的 `observed`（退出码 0）只表示命中上述触发条件、被杀进程身份与退出码符合预期、存活端同步和可采样检查完成。检查 `timing` 的查询至发信号间隔、信号后及 Cancel 复制后的 pending；没有观察到 pending 不能反推写入完成。对照 `matches_control`、未发布 `not_published` 和被杀端不可观察 `victim_unobservable` 分开记录。
- `inconclusive` 表示未命中；`needs_review` 表示采样间变化或发布不符。两者及任何非零退出均先停测。设备异常、超时或清理失败时保留原现场，确认容器退出和设备恢复前不继续。不要靠固定等待、增加 Replay 或反复重试获取命中。
- `evidence.json` 分阶段保存 trial、物理 DIE、容器 PID、通信组、本地地址范围与偏移、对照、触发和退出时序；`rank-*.jsonl`、`supervisor.log`、`plog/`（如生成）用于定位同步卡点和首错。时间以同机单调时钟 ns 排序，用 `wall_ns` 对齐外部日志。trial 不是服务 epoch，虚拟地址不是映射身份。缺少第 6.17 节的底层事件时始终为 `remote_write_completion=unproven`，不能据此放行 D5。

## 7. 快速定位和重跑

`OUT` 是本次检查的宿主机目录。容器里的 `/results` 对应单次 `--out`，例如 `$OUT/push`。如果换了终端，请用第 2 节打印的绝对路径恢复 `OUT`。日志一直写在服务**最近一次启动**时的目录中，第 2 轮存活的 F1 仍向 `01-F1/F1.log` 写日志。

```bash
RESULT="$OUT/push"
ls -lh "$RESULT"
if [[ -f "$RESULT/summary.json" ]]; then cat "$RESULT/summary.json"; fi
find "$RESULT" -name '*.log' -exec grep -inHE 'Traceback|RuntimeError|TimeoutError|out of memory' {} + | head -40
```

| 现象 | 先看哪些证据 |
| --- | --- |
| 还没有 `summary.json` | `build.log`、`push.log`、`docker.txt`、`image.txt`。检查镜像、设备映射、驱动挂载和容器网卡 |
| 预检或 B2 失败 | `devices.log`、`preflight.log`、`cancel.log`。检查 CANN、`stream_abort`、可见 DIE 和原生算子 |
| B1 失败 | `00-cold/*.launch.json`、`*.log`、`status.json`。通用 `404 Not Found` 表示路由未加载，已注册接口对未知 UUID 返回 `404 Unknown AFD change` |
| POST 返回 409 | 本轮 UUID 是否冲突、接收方偏移、全局规模、Store 端口和 `*.accepted.json` |
| 停在 `prepare` | 存活端日志中的接收取消、StreamAbort、设备同步和 Worker 异常 |
| 停在 `rebuild` 或 `startup` | 存活端和替换端日志中的新 Store、加载耗时、窗口显存、旧组销毁和收发探测 |
| 进程或结果不符 | 按第 5 节比对进程、拓扑结果和推理输出，再看流式请求的 `*.sse` |

每个 `--out` 必须是新目录。下列排查命令省略该参数，每次自动写入 `afd-results/<时间>-<模式>/`，不会覆盖首轮证据。

```bash
# 只做冷启动和基线推理，不注入故障
python3 -u "$A3" run --image "$IMAGE" --model "$MODEL" --devices "$DEVICES" \
    --mode push --skip-b2 --cases cold
```

```bash
# 修改代码后重新构建，跑 B2、B1 和一次 A1 故障
python3 -u "$A3" build --base-image "$BASE" --image "$IMAGE" &&
python3 -u "$A3" run --image "$IMAGE" --model "$MODEL" --devices "$DEVICES" \
    --mode push --cases A1 --timeout 1800
```

只改运行时 Python 通常可复用原生编译层。修改 `csrc/npu` 后需重建镜像；验证 Push 时在新镜像重跑 B2。仅补测 MegaPull 时按第 6.3 节执行。默认冷启动和正向恢复各有 1200 秒预算；负向控制时限按第 6.2 节固定。恢复预算包括替换端加载权重的时间。超时即失败，不会重启健康服务补救。

协议详见[恢复配置](../../docs/configuration.md#fixed-slot-recovery)、[Worker 取消顺序](../../docs/design/module/execution_platforms.md#npu-worker-recovery)和[通信组切换](../../docs/design/module/connector_contracts.md#cam-session-recovery)。
