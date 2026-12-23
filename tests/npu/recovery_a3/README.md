# 服务实例级故障恢复：A3 TP4 与 W8A8 验证

这是一条临时 `test(npu)` 提交。构建、预检、[正式 E2E](../../e2e/README.md#async-cam-service-recovery-local-a3)与本轮针对性验证使用同一个 Git 提交。验收后整条移除。无需另取源码包或挂载测试脚本。

## 准备与完整构建

原服务器的代码目录为 `/home/cyz/afd-plugin-a3-step21/`，结果写入 `/home/cyz/afd-plugin-a3-step21/afd-results/` 下按提交号和时间命名的子目录。以下命令假定已由操作者将候选分支推送到 `origin`，使用干净的工作树和独占的设备。TP4 使用 8 张 DIE，W8A8 使用 10 张；后者默认额外使用 6、7，请先核对空闲情况，按需修改设备列表。需要原有 Docker 权限、驱动、基础镜像和可用的 pip 源。

```bash
set -euo pipefail
cd /home/cyz/afd-plugin-a3-step21/
git fetch origin backup/service-level-fault-recovery
git switch --detach FETCH_HEAD
git log -2 --oneline
git merge-base --is-ancestor 650fec3 HEAD
export BASE=afd-a3:recovery-pinned
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
export W8A8_MODEL=/home/cyz/DeepSeek-V4-Flash-w8a8-mtp
export W8A8_DIES=6,7,8,9,10,11,12,13,14,15
export TP1_DIES=8,9,10,11,12,13
export TP2_DIES=8,9,10,11,12,13,14,15
export IFACE=eth0
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
echo "$OUT"
test -r "$MODEL/quant_model_description.json"
test -r "$W8A8_MODEL/quant_model_description.json"
docker image inspect "$BASE" --format '{{.Id}}'
npu-smi info
bash "$A3/build.sh"
```

`build.sh` 将 `git archive HEAD` 直接传给 Docker，完整编译 910C ACLNN 和 PyTorch 扩展，安装插件，并校验两个动态库和 CANN 9.3.0.P257 对应的 MegaPull 激活头摘要。
镜像标签随提交变化，构建日志、基础镜像和目标镜像记录写入 `$OUT`。若原服务器已检出本次提交，可跳过 fetch 和 switch。

## 执行与验收

同一 Bash 会话中按顺序执行，或用一次 `bash "$A3/run.sh"` 代替三条 run 命令。使用容器 bridge 网络，网卡名指容器内接口。失败即停，场景目录不覆盖。只跑 TP4 可省略 W8A8 权重检查和对应场景；单项运行不算完整验收。

```bash
bash "$A3/run.sh" preflight
bash "$A3/run.sh" tp4-graph
bash "$A3/run.sh" w8a8-graph
python3 "$A3/summarize.py" "$OUT"
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

预检检查 CANN、可见设备、网卡、插件、直接下发、Push/Pull、图恢复入口、观测点、W4A8_DYNAMIC 权重和 910C Meta 测试。核对 vLLM `62d4bc3c`、Ascend `7dcdb690`，缺少源码提交号时另查基础镜像来源。W8A8 场景在自己的容器内另查 W8A8_DYNAMIC 权重及设备，运行 8 项 [W8A8 算子对照](../test_afd_async_layered_w8a8.py)，覆盖空分组、非空计算和 Eager/Replay 一致性。

每项从独立冷启动开始，流式请求期间替换 F1 一次。AsyncPush、`TASK_QUEUE_ENABLE=0`、A0 DP1 FULL_DECODE_ONLY、F TP1 FULL，关闭 DBO、SP、异步调度和投机解码。只验证以下两个独立配置，不重复此前已通过的矩阵，也不要求 DSpark 权重。

| 场景 | 权重 | A0 | F0 / F1 | 默认设备分配 |
| --- | --- | --- | --- | --- |
| `tp4-graph` | W4A8 | TP4 | 总 EP4，偏移 0 / 2 | 沿用 TP2_DIES：8–11 / 12–13 / 14–15 |
| `w8a8-graph` | W8A8 | TP2 | 总 EP8，偏移 0 / 4 | W8A8_DIES：6–7 / 8–11 / 12–15 |

## 观察与判定

终端实时显示配置、服务启动、特性命中、冷启动基线、注入、暂停、旧组释放、建连、probe、恢复耗时、推理比对和清理。原始服务日志在每项的 `check/<配置>/cold/*.log` 和 `check/<配置>/1-F1/*.log`，容器内的 `/results` 对应 `$OUT/<场景>`。临时观测只在一次性容器内插入，不修改宿主源码、镜像或上游。

- 两代 `proof.json` 的 CAM epoch 必须不同。每个 A rank 都要在真实业务请求上执行模型并返回 Target Replay；每个 F rank 都要完成 Replay 和设备同步，且已加载的执行器精度与场景一致。F 证据不区分业务和预热事务。
- 流式请求收到首个 token 后复查进程身份再注入，旧请求收到 abort 和 DONE。健康端进程身份不变，替代实例身份全新，全部服务 ready，清理无错误。
- 按变更 UUID 检查所有 rank 的图模式 probe 和恢复耗时。替代实例以各 Worker 的 store_connected 截止时间最小值为准，协商、前端和最终 probe 一致。
- 每项按 1、2、4 条请求收集 7 条冷启动基线和 7 条恢复后输出。算术答案以 42 开头，文本、token ID、结束原因与本场景基线一致。不跨精度比较，不推断权重字节、原生组对象身份或故障恰好命中某一算子。

`summary.json` 要求预检和上述两项均通过，W8A8 算子报告不得跳过或缺项。其他历史入口仅按需执行，执行后也会核对。失败时单独运行汇总和归档命令，保留 `console.log`、`exit-code`、`run.json`、原始日志、流式记录及身份快照。重试使用新 OUT。
