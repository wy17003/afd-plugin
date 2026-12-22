# 服务实例级故障恢复：原服务器 A3 验证

这是一条临时 `test(npu)` 提交。构建、预检、[正式 E2E](../../e2e/README.md#async-cam-service-recovery-local-a3)与本轮针对性验证使用同一个 Git 提交。验收后整条移除。无需另取源码包或挂载测试脚本。

## 准备与完整构建

原服务器的代码目录为 `/home/cyz/afd-plugin-a3-step21/`，结果写入 `/home/cyz/afd-plugin-a3-step21/afd-results/` 下按提交号和时间命名的子目录。以下命令假定已由操作者将候选分支推送到 `origin`，使用干净的工作树和独占的八张 DIE。需要原有 Docker 权限、驱动、基础镜像和可用的 pip 源。

```bash
set -euo pipefail
cd /home/cyz/afd-plugin-a3-step21/
git fetch origin backup/service-level-fault-recovery
git switch --detach FETCH_HEAD
git log -2 --oneline
git merge-base --is-ancestor 650fec3 HEAD
export BASE=afd-a3:recovery-pinned
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
export TP1_DIES=8,9,10,11,12,13
export TP2_DIES=8,9,10,11,12,13,14,15
export IFACE=eth0
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
echo "$OUT"
test -r "$MODEL/quant_model_description.json"
docker image inspect "$BASE" --format '{{.Id}}'
npu-smi info
bash "$A3/build.sh"
```

`build.sh` 将 `git archive HEAD` 直接传给 Docker，完整编译 910C ACLNN 和 PyTorch 扩展，安装插件，并校验两个动态库和 CANN 9.3.0.P257 对应的 MegaPull 激活头摘要。
镜像标签随提交变化，构建日志、基础镜像和目标镜像记录写入 `$OUT`。若原服务器已检出本次提交，可跳过 fetch 和 switch。

## 执行与验收

同一 Bash 会话中分步运行，或一次执行 `bash "$A3/run.sh"` 代替下面五条 run 命令。
使用容器 bridge 网络，网卡名指容器内的接口。串行运行，失败即停，不覆盖已有场景目录。

```bash
bash "$A3/run.sh" preflight
bash "$A3/run.sh" push-dbo dbo-tp2
bash "$A3/run.sh" sp-eager push-sp
bash "$A3/run.sh" push-async async-graph
bash "$A3/run.sh" dspark-eager dspark-target push-dspark dbo-async
python3 "$A3/summarize.py" "$OUT"
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

预检核对 CANN 9.3.0.P257、设备、网卡、插件、直接下发、图恢复、Push/Pull 入口、W4A8_DYNAMIC 权重、观测点及 910C Meta 测试。
核对 vLLM `62d4bc3c`、Ascend `7dcdb690`，缺少源码提交号时另查基础镜像来源。
默认均为 AsyncPush、`TASK_QUEUE_ENABLE=0`、F TP1 + EP，A 图为 FULL_DECODE_ONLY。
每行配置从冷启动开始，单独注入一次，共十轮。组合放在独立项之后。

| 场景 | A 端 | F 端 | 流式替换 |
| --- | --- | --- | --- |
| `push-dbo` / `dbo-tp2` | TP1 / TP2，双微批 Eager | FULL | F1 |
| `sp-eager` / `push-sp` | TP2，FlashComm1 Eager / 图，单 A0 本地 DP2 | FULL | F1 |
| `push-async` / `async-graph` | 异步调度 TP1 Eager / TP2 图 | Eager / FULL | F1 |
| `dspark-eager` | TP1，Target/Draft 双 Eager | Eager | F1 |
| `dspark-target` / `push-dspark` | TP1，Target 图，Draft Eager / 图 | FULL | F1 |
| `dbo-async` | TP2，双微批 Eager + 异步调度 | FULL | A1，A0 保持多路流式请求 |

## 观察与判定

终端显示配置、启动及日志路径、特性命中、基线、注入、暂停、旧组释放、建连、probe、就绪耗时、比对和清理。服务原始输出写入每个场景的 `check/tp*/cold/*.log` 和 `check/tp*/1-*/*.log`，终端只摘取关键阶段及每份日志最早几条错误。容器内的 `/results` 对应宿主机 `$OUT/<场景>`。进程异常以退出码、原始堆栈和失败阶段为准。

临时观测只在上述十项的一次性容器内插入插件源码，校验锚点及语法，不修改宿主源码、vLLM、vLLM-Ascend 或镜像。正式 pytest 不依赖观测。业务 Worker 的 execute/sample 范围排除 profile、捕图和验证 dummy decode。每个会话首次命中打印 `AFD_PROOF`，两代分别保存 `proof.json`。下列证据两代均须存在：

- 每个 A 服务至少一个真实 DP 副本的完整 TP 域执行模型。DBO 同一执行内两个 stage 均注册并完成接收；SP 在模型分片路径按本地行数恢复且 CAM 不额外聚合。
- 异步调度需 EngineCore 队列内尚未取结果的 Future 覆盖至少两个请求。按本地代次检查，替代 A 从零开始。这是主机在途证据，不推断设备并发度。
- DSpark 需真实 proposal 返回；A 图和 Draft 图分别要求业务 Replay 返回。F FULL 逐 rank 要求已提交 Replay 并完成同步。两代 CAM epoch 不同；不推断每个桶均有业务命中。
- 冷启动算术答案须以 42 开头。流式请求收到首个 token 后核对进程身份再注入；存活端旧请求须收到 abort 和 DONE。健康实例进程身份不变，替代实例身份全新，全部服务 ready，文本、token ID、结束原因与该场景冷启动一致，清理无错误。
- 按变更 UUID 检查所有 rank 的 probe 和执行模式。替代实例以各 Worker 的 store_connected 截止时间最小值为准，协商、前端及最终 probe 一致。只比较同实例单调时钟，不用固定延时制造故障。

`summary.json` 必须包含预检和十个场景且全部通过。未执行、缺证据或中途失败不能算通过。失败时单独执行上述汇总和归档命令，保留 `console.log`、`exit-code`、`run.json`、服务日志、流式记录及进程身份。重测请用新 OUT，单项重测时汇总会列出未执行项。结果不证明权重字节、原生组对象身份或故障端远端写入时序，历史结果不代替本轮验收。

原有 `cold-start`、`global-compat`（依赖 cold-start）、`roles-tp1`、`roles-tp2`、`pull-eager`、`push-eager`、`push-graph`、`cancel-eager`、`cancel-graph`、`missing-ffn` 仅按需运行，默认不重复注入。
