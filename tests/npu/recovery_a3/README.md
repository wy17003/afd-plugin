# A3 P10：MegaPull TP2 Eager 恢复

一次构建，按顺序在同一 OUT 内执行四个六 DIE 算子用例和一个八 DIE 服务用例。
沿用普通 ModelSlim W4A8 权重，不启用投机解码。先核对设备编号及空闲显存。
脚本检查同一版本、镜像及前置用例退出码。失败即停止，保留全部日志，不覆盖旧目录。

```bash
cd /home/cyz/afd-plugin-a3-step21/
git log -2 --oneline
export BASE=afd-a3:recovery-pinned IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp IFACE=eth0
export TP1_DIES=8,9,10,11,12,13 TP2_DIES=8,9,10,11,12,13,14,15
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-p10-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
npu-smi info
bash "$A3/build.sh" && bash "$A3/run.sh" \
  p10-reference p10-switch p10-partial p10-published p10-seq
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

算子沿用六卡变量 `TP1_DIES`，实际为 A0=(0,1)、A1=(2,3) 两个 TP2 域，
F=(4,5)。每个 A rank 用独立输入，第一层路由至两个 F，第二层 F1 空路由、
F0 多轮接收。合成负载只由域内首 rank 通知下一层或停止，真实 TP AllGather
由服务用例验证。每个 F 按域而非物理分片计数。

| 顺序 | 用例 | 必须取得的证据 |
| --- | --- | --- |
| 1 | p10-reference | 五项扩展 Meta 检查；禁用恢复插件、设备接收槽步长为零，保存四个 A rank 的原始 BF16 结果 |
| 2 | p10-switch | 双 A 带载换组，每个 rank 对照第一项两份结果，建组期间旧组有进展 |
| 3 | p10-partial | 仅 A1 首 rank 发布序号 4，原生 Combine 遇 STOP 返回 -10 和同形全零分片；杀掉两 rank，F 的 A1 完成序号保持 3，A0 继续推理并完成换组 |
| 4 | p10-published | 两 F 暂停接收，A1 两 rank 均发布并确认退出后放行；每个 F 恰好额外完成一笔，序号 4、计数 7，随后 A0 带载并完成替换 |
| 5 | p10-seq | 同一组服务依次健康换组、带载替换 A1（均 false）、替换 F1（显式 true） |

算子每项检查 `exit-code=0`、`summary.json` 的 `passed=true` 和最终六进程正常退出。
检查 `events.jsonl`、`times-*.json` 和 `rank-*.log`：两代域内分片数一致、F 计数
匹配、每笔有效输出严格 `torch.equal`，旧组释放、新 epoch 一致且仅故障槽位换 PID。
第三项检查 `partial`、`partial_to_exit`、`restart` 与 `prepare`，第四项不推断
退出时 A0 无停顿或已退出端收到正确结果。不覆盖发布中途、回写中途或地址复用竞态。

服务每端 FFN TP1、共 EP4，Attention TP2 mp。要求 `check/run.json` 中
`acceptance_passed=true`、三轮完成、退出码 0、外层清理无强杀或错误。逐轮查看
`check/p10-seq/` 下的 `metrics.json`、`stages.json`、`traffic.json`：
核对身份、权重、原生 TP 组及 Mega 工作区复用，通信重绑、每域 probe、输出隔离，
完整 token ID、文本、结束原因与冷启动和 P4/P7 固定样例相同。记录整轮、准入暂停、
客户端间隔、准备期有效短请求和 SSE、空闲显存差值（非峰值）。首轮等业务进展后才
下发 F1，整轮包含该等待。末轮另查 `skew.json`：同一 A0 decode，rank 0 的原始
AllGather 挂起，rank 1 已 Dispatch 但未 Combine；两 rank 均提交取消后 rank 1
返回同形零分片并执行原始匹配调用，双方完成设备同步。没有补发 collective。

## P10：仅补测原批次未启动的服务

`8c278f45` 首批前三项通过，`p10-published` 在 A1 两个 rank 完整发布并退出、
放行 F 后双 F 报 507015，尚未换组。故障指令未定位。普通 `p10-seq` 仍要求四项
全过。仅以下单独入口读取原 OUT，要求前三项退出码为 0、第四项退出码为 1 且
两份 F 日志均有相应错误。核对原输入、镜像 ID 和版本，仅允许启动脚本与本说明
有差异。直接运行镜像内原版 `p10-seq`，不重建、不挂载替换代码。

同步补测提交，确认上次容器已退出、原八张 DIE 已恢复可用且空闲后执行。
这里的 `OUT` 只用于读取原批次；外部中断后可以原样重跑，无需移动或删除任何目录。

```bash
(
cd /home/cyz/afd-plugin-a3-step21/ || exit 2
export IMAGE=sha256:125c4856c7faede3792d6b3eb117af539deee88341eb3ff75a2bbaccfdcbd6dc
export OUT="$PWD/afd-results/8c278f4-p10-20261228-130305"
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp IFACE=eth0
export TP1_DIES=8,9,10,11,12,13 TP2_DIES=8,9,10,11,12,13,14,15
unset DSPARK_MODEL W8A8_MODEL W8A8_DIES
bash tests/npu/recovery_a3/run.sh p10-seq-recheck
)
```

每次在原 OUT 同级新建带时间戳和随机后缀的目录，启动时打印路径。容器返回后
记录退出码并打包同名 `.tar.gz`，失败不自动重试。若启动器被外部终止，保留已写入
的现场，可能没有退出码或归档。`recheck.txt` 标注来源和原失败，`source-inputs.txt`
记录原输入。每次独立按上文三轮服务标准验收。
即使服务通过，`p10-published` 仍失败，不能据此认定完整发布后 A 退出安全。

## P9：Attention 图池修复补验

复用 `f399f6cf` 的 A3 镜像，无需重新编译。脚本核对镜像 ID、版本及修复提交
`7bc183f5` 以来的差异。只读挂载验证工具和修复后的 Runner，后者先复制到一次性
容器内再插桩，控制台输出其 SHA256。镜像内包版本仍为原提交，以 `inputs.txt`
第一行记录的验证提交为准。确认八张 DIE 空闲，使用以下命令；中断后可原样重跑。

```bash
(
cd /home/cyz/afd-plugin-a3-step21/ || exit 2
export IMAGE=sha256:96b3666b2161c8242bd489bb433361bcda1747f1a724f8aa34d07bd21f81e13c
export DSPARK_MODEL=/new_data/weight/DeepSeek-V4-Flash-DSpark-w4a8
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp IFACE=eth0
export TP1_DIES=8,9,10,11,12,13 TP2_DIES=8,9,10,11,12,13,14,15
mkdir -p afd-results || exit 2
OUT=$(mktemp -d "$PWD/afd-results/$(git rev-parse --short HEAD)-p9-pool-$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 2
export OUT
rc=0
bash tests/npu/recovery_a3/run.sh preflight-dspark p9-target p9-graphs p5-g3 || rc=$?
tar -czf "$OUT.tar.gz" -C "$OUT" . || exit 2
echo "$OUT.tar.gz"
exit "$rc"
)
```

按下文 P9 和 P5 的原标准验收，首个失败即停。依次覆盖 TP1 拒绝续服后换组、
TP2 双模型图连续替换 A1 和 F1、普通 W4A8 TP2 双端图替换 A1。不重复 Eager。
另查各轮 `stages.json` 的 Attention `old/new`：

- `graph_pools` 来自每个实际图的 `pool()`。同一存活 Worker 在计划拒绝后保持
  旧池，成功重捕必须换池；同代 Target 和图模式 Draft 共池。不同进程不比较池 ID。
- `new.pool_bytes` 按池汇总当前设备已分配、活跃和总字节数。对照 A0 连续两轮的
  旧 ID，检查是否有逐代滞留。`old_outputs_alive` 只记录尚存的旧 Python 输出对象
  下标（0 为主输出，后续为辅助输出）；空列表不证明底层存储已释放。若旧池持续
  累积，保留归档单独排查，不据短测宣称无泄漏。

## P9：DSpark 服务恢复

使用匹配固定版本的 DeepSeek-V4-Flash ModelSlim **三层 DSpark、五 token 块、
per-channel W4A8** 权重。普通单层 MTP 目录不能替代，不要补写 token ID。
先确认实际权重目录及空闲 DIE。使用当前测试提交构建，所有场景共用同一个新 OUT。

```bash
cd /home/cyz/afd-plugin-a3-step21/
git log -2 --oneline
export BASE=afd-a3:recovery-pinned IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
export DSPARK_MODEL=/new_data/weight/DeepSeek-V4-Flash-DSpark-w4a8
export IFACE=eth0 TP1_DIES=8,9,10,11,12,13 TP2_DIES=8,9,10,11,12,13,14,15
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-p9-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
npu-smi info
bash "$A3/build.sh" && bash "$A3/run.sh" preflight-dspark
```

预检核对原始配置、上游并行草拟 token ID、分词器、目标层、草稿头、两套专家投影、
量化、索引与分片头，以及 P9 插桩位置。未通过则停止，不注入故障。每项启动前重检
同一份权重清单；清单不是全量权重内容校验。预检通过后依次执行：

```bash
bash "$A3/run.sh" p9-push p9-pull
bash "$A3/run.sh" p9-target p9-graphs
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

每项独立容器、冷启动、2A2F、F TP1 总 EP4、同步调度。前三项六张 DIE，最后一项八张。
批内首个失败即停，保留目录；先检查上批通过再执行下一批。连续替换均先 A1
（`pause=false`），再 F1（Push Eager 显式 true，其余省略取默认值）。

| 场景 | 通信 | A TP / Target / Draft | F | 变更 |
| --- | --- | --- | --- | --- |
| p9-push | AsyncPush | 1 / Eager / Eager | Eager | 连续替换，生成同批对照 |
| p9-pull | MegaPull | 1 / Eager / Eager | Eager | 连续替换，F1 在 A0 草稿发布后故障 |
| p9-target | AsyncPush | 1 / FULL_DECODE_ONLY / Eager | Eager | 带载建组前拒绝、旧图续服、新 UUID 和 Store 换组 |
| p9-graphs | AsyncPush | 2 / FULL_DECODE_ONLY / 图 | FULL | 连续替换，重捕并验证三类 replay |

四项共七轮成功切换，另含一次预期拒绝。每项要求 `exit-code=0`、
`check/run.json` 内 `acceptance_passed=true` 和外层清理无异常。检查 `check/<场景>/`：

- `features.json`：冷启动及各新 epoch 每个 A rank 均有业务 proposal 和含草稿的
  Target 验证批次，排除 dummy、Profile 和跳过提议。每个 F 为 W4A8；Eager F
  从真实事务头读到三层非空草稿路由后停止采样。FULL F 以执行器层表、实际 replay
  和 A 业务证据联合判断，不声称逐层采集图内数据。
- `stages.json`、`metrics.json`：核对目标与草稿权重、执行器和原生组复用，旧流隔离、
  短请求和 SSE 进展。延迟暂停还要求每个健康 A rank 准备期间实际提议和验证草稿；
  图场景另查 `replays.json`。拒绝重试含人为推迟 F1 下发的时间。
- Pull 冷启动及两轮恢复的文本、token ID、结束原因均逐项对照同一 OUT 下 Push
  Eager 冷启动；每项还要完整复现自身基线。第二轮查看 `selected` 和
  `draft_cancel → draft_copy_done → draft_synced → drained`。在业务 Dispatch
  完成后暂缓进入 Combine，真实 STOP 发出后放行；不代表在原生 DMA 中途注入。
  固定请求与路由证据不等于全量精度或接受率评测。

## P8：MegaPull 本地接收槽与 A 退出

必须使用本轮测试提交完整重建原生算子和绑定，不复用 P7 镜像。沿用 P7 的输入、
权重和服务参数。先核对空闲 DIE。算子和服务分开设置
`OUT`；同批首个失败即停，保留失败目录，重跑使用新目录。

```bash
cd /home/cyz/afd-plugin-a3-step21/
git log -2 --oneline
export BASE=afd-a3:recovery-pinned IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp IFACE=eth0
export ONLINE_DIES=8,9,10,11 TP1_DIES=8,9,10,11,12,13
A3=tests/npu/recovery_a3
npu-smi info
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-p8-op-$(date +%Y%m%d-%H%M%S)"
bash "$A3/build.sh" && bash "$A3/run.sh" p7-pull-switch p7-pull-a1 p8-pull-published
```

四 DIE、两 A 两 F、合成 W4A8。只新增一项故障注入，其余沿用原入口：

1. `p7-pull-switch`：编译扩展 Meta 检查后，双 A 带载换组。
2. `p7-pull-a1`：复现 P7 的空闲 A1 退出，A0 横跨故障持续带载，检查确认退出至准备
   开始、建组期间及切换后均能推进。
3. `p8-pull-published`：两个 F 都停在预热后的融合调用之间。A1 向两个 F 发布并同步，
   不调用 Combine。确认 SIGKILL 退出后才放开 F，要求 `summary.json` 的 `orphan`
   中两个 F 的 `a1_sequence=4`、`completed=7`，无 active source。随后 A0 带载，
   替换 A1 并切换。旧组每个 F 的计数额外包含该笔事务。此项检验退出后取数、计算和
   回写能否返回，不证明失效窗口收到结果，也不声称注入期间 A0 无停顿。

三项均要求 `exit-code=0`、`summary.json` 中 `passed=true`、最终四进程退出码为 0。
查看 `rank-*.log` 的 `inbox_stride` 和 `events.jsonl` 的 `p7_bf16`。冷启动按
`2d175f60` 的 `p7-pull-switch/reference-{0,1}.pt` 各两份 BF16 原始存储逐字节校验
SHA-256；新旧组每笔仍用 `torch.equal`，检查每个 F 的计数和建组期进展。
算子换组先停 A 再停 F；真实并行取消在服务验证。

三项通过后，在同一终端运行六 DIE 服务验证（A0/A1 各 TP1、F0/F1 各 EP2，
同步 Eager、ModelSlim W4A8）：

```bash
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-p8-svc-$(date +%Y%m%d-%H%M%S)"
bash "$A3/run.sh" p7-seq
```

- `p7-rotate`：仅按需定位健康组计划拒绝与重试，默认不重复。
- `p7-seq`：同一组服务带载替换 A1（`pause=false`），再替换 F1（省略 `pause`）。
  `p7-a1`、`p7-f1` 仅供独立定位，后者显式立即暂停。若任一 A1 退出探针失败，
  停止 `p7-seq` 和 `p7-a1`，可在健康换组通过后单跑 `p7-f1` 回归 A 向 F 写入。

服务要求 `exit-code=0`、`check/run.json` 中 `acceptance_passed=true`、清理无异常。
核对各轮 `stages.json` 和 `metrics.json`：真实并行取消、排空、准入暂停、旧流隔离和
恢复输出；存活进程、权重、Mega 执行器及工作区复用，通信组和状态地址更新，probe 后
设备 epoch 一致、接收槽步长相同且为正、STOP 为 0、每个 F 已处理两端探测。
冷启动和各轮恢复后的文本、token ID、结束原因同时对照 P7 两项服务归档的共同基线。
带载注入不保证命中某条原生指令；留存完整日志，不将一次通过外推到全部 DMA 时序。

## P6：已有执行能力在线切换和 MegaPull 建连探针

使用当前测试提交完整构建，或按下方说明复用首轮 P6 镜像。沿用 P5 的固定版本基础镜像、网卡及服务器目录。
先核对空闲显存，按实际设备修改下方编号。服务用例每项独立容器，首个失败即停。
保留失败目录，重跑使用新的 OUT。W8A8 需十张 DIE 和独立权重。

```bash
cd /home/cyz/afd-plugin-a3-step21/
git log -3 --oneline
export BASE=afd-a3:recovery-pinned IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp IFACE=eth0
export W8A8_MODEL=/new_data/weight/DeepSeek-V4-Flash-w8a8-mtp
export TP1_DIES=8,9,10,11,12,13 TP2_DIES=8,9,10,11,12,13,14,15
export W8A8_DIES=6,7,8,9,10,11,12,13,14,15
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-p6-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
npu-smi info
bash "$A3/build.sh" && bash "$A3/run.sh" p6-tp4
bash "$A3/run.sh" preflight-w8a8 p6-w8a8
bash "$A3/run.sh" p6-dbo p6-sp p6-async p6-dbo-async
```

首轮 P6 补测：保留上方环境设置，使用新 OUT，将构建及运行命令替换为以下命令。
启动器核对首轮镜像 ID、完整 revision 和 Git 差异；仅验证目录变化时只读挂载该目录。
W8A8 沿用带 `-mtp` 后缀的权重目录，不启用投机解码。

```bash
export IMAGE=sha256:d4fad10ff9550789b210d0860a0673f8d5663844bd76897ce7248bc70b1a31c7
bash "$A3/run.sh" p6-sp p6-async p6-dbo-async
bash "$A3/run.sh" preflight-w8a8 p6-w8a8
```

## P6.1～P6.2 服务矩阵

全部使用 AsyncPush、`pause=false`。A 图为 `FULL_DECODE_ONLY`，F 图为 `FULL`。
除 W8A8 外使用 ModelSlim W4A8；F 均为 TP1。复用历史 Profile，不做全组合。

| 用例 | 拓扑和执行条件 | 操作 |
| --- | --- | --- |
| p6-tp4 | A TP4、F EP4，双图 | 单 A 带载换组 |
| p6-w8a8 | A TP2、F EP8，双图，先通过权重预检 | 单 A 带载换组 |
| p6-dbo | A TP1 Eager 双微批、F 图 | 替换 A1 |
| p6-sp | A0 本地 DP2 × TP2、FlashComm1，双图 | 单 A 带载换组 |
| p6-async | A TP2 异步调度，双图 | 替换 A1 |
| p6-dbo-async | A TP2 Eager 双微批和异步调度、F 图 | 替换 A1 |

单 A 场景沿用 T4 的进展判据：所有 A rank 开始准备后观察到有效 SSE 和新发成功短请求
才下发 F1。整轮包含该等待，不代表自然换组时间。A1 替换使用正常并发下发。
检查 `exit-code=0`、`check/run.json` 的 `acceptance_passed=true` 和清理记录。
沿用 P5 的时序、身份、旧流隔离、准入、图释放及基线输出比对。额外检查：

- 冷启动与切换后的 `features.json`、`replays.json`：FFN 实际执行精度与 replay，
  A 业务批次、图 replay、同批次两路 DBO hook 和 receive，或 SP 非空本地行数。
  SP 要求至少同一个 DP 副本的两个 TP rank 命中；候选确认、排空及安装仍覆盖全部 rank。
  SP 比对原生组对象、已有通信名、模型及权重地址摘要；不查询可能触发额外建连的 HCCL 句柄。
- 异步调度按 EngineCore PID 和本地代次匹配未完成 Future 涉及的多个请求，
  不要求多个 batch 同时在途。DBO 和异步调度还检查健康 A 在在线准备期间的命中。
  多长流场景以主流计时，额外长流也要在关闭准入后中止并收到 DONE。
- `metrics.json` 和 `stages.json` 保存逐轮暂停和内存快照。FFN FULL 关停仍沿用历史
  约束，外层清理通过不能证明每个 Worker 都优雅退出。

## P6.3 MegaPull 算子探针

同一镜像另开结果目录。四张 DIE 独立进程，顺序为 A0、A1、F0、F1。
使用原生 MegaPull 和合成 W4A8 专家，不加载模型目录。先空闲、再带载。

```bash
tar -czf "$OUT.tar.gz" -C "$OUT" .
export ONLINE_DIES=8,9,10,11
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-pull-$(date +%Y%m%d-%H%M%S)"
bash "$A3/run.sh" p6-pull-idle p6-pull-busy
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

Pull 的旧 F 启用生产空闲扫描预算，允许无事务返回；不能套用 Push 的常驻 DR 事件。
候选走原生 `afd_mega_pull_init`、设备同步、状态检查及 `pull-initialized`。
仅复用 P1 的建连探针，不投旧组退役票，不激活候选，不改正式恢复能力。

检查两项 `summary.json` 的 `passed=true`、四个退出码为 0。用 `events.jsonl`
和 `rank-*.log` 定位建组、通信名、`init_begin`、`pull_local_ready`、全员确认。
要求新旧窗口独立、设备 epoch 正确，仅候选 STOP 从 0 变为 1。空闲用例在准备前后
都要观测到新的空闲返回；带载用例两 A 在实际构造窗口内都有正确输出。
两项均在候选 STOP 后继续旧组推理，逐笔比对原输出，核对 F 完成计数、
active source 排空及正常 quiet/stopped 退出。通过只证明构造与隔离，
不证明故障后续服、切换或在线服务已通过。

## P5 图模式异步建连与切换

使用当前测试提交完整构建，不能复用 P4 镜像。沿用原 A3 服务器、固定基础镜像、
DeepSeek-V4-Flash ModelSlim W4A8 权重。先检查所选 DIE 的空闲显存。
G1、G2 使用六张 DIE，G3～G6 使用八张。F0、F1 各两张，TP1 + EP4。
各场景独立容器，批内首个失败即停。先验证两种独立模式，再运行 TP2 双图。

```bash
cd /home/cyz/afd-plugin-a3-step21/
git log -3 --oneline
export BASE=afd-a3:recovery-pinned IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp IFACE=eth0
export TP1_DIES=8,9,10,11,12,13 TP2_DIES=8,9,10,11,12,13,14,15
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-p5-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
npu-smi info
bash "$A3/build.sh" && bash "$A3/run.sh" p5-g1 p5-g2
```

前两项通过后，沿用同一环境和输出目录：

```bash
bash "$A3/run.sh" p5-g3 p5-g4 p5-g5 p5-g6
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

| 场景 | Attention | FFN | pause | 触发和预期 |
| --- | --- | --- | --- | --- |
| p5-g1 | TP1 Eager | FULL | false | 冷启动基线结束后不再发推理请求，旧 F 接收有待完成 replay 时换组，恢复后验证输出 |
| p5-g2 | TP1 FULL_DECODE_ONLY | Eager | false | 带载替换 A1，A0 旧图持续推理，只有存活图端释放旧图 |
| p5-g3 | TP2 FULL_DECODE_ONLY | FULL | false | 带载替换整个 A1，A0 两个 rank 保持旧图 replay，F 先捕图、A 后重捕 |
| p5-g4 | TP2 FULL_DECODE_ONLY | FULL | true | 在途替换 F1，立即暂停，排空后准备。只验证服务恢复，不注入 TP 延迟 |
| p5-g5 | TP2 FULL_DECODE_ONLY | FULL | false | F1 拒绝建组前计划，旧图继续 replay，沿用 T4 的进展判据放行新 UUID 和 Store 重试 |
| p5-g6 | TP2 FULL_DECODE_ONLY | FULL | false | 冷启动基线后换组，配对预热完成时在 F1 首个 rank 重捕入口抛错，四端隔离，不进入 probe |

检查每项 `exit-code=0`、`check/run.json` 中 `acceptance_passed=true`，清理记录无强杀或错误。
检查 `check/<场景>/` 内的证据：

- G1～G5 比较冷启动和切换后的双 A 完整输出（批量 1、2、4）。`replays.json` 校验
  各图端 rank 的真实 replay 和对应 epoch。A 只计业务批次，另有 `a_verified`
  记录恢复时的原生 decode 验证；F 计实际完成的 replay 批次，可能包含启动流量。
- `stages.json` 检查旧执行排空、候选确认、旧图释放、进入 quiescent、安装与重捕。
  替代实例没有旧图。G1 的 `idle_receiver` 是主机侧待完成状态，不是设备时间线。
  G2、G3、G5 还要求准备期间每个健康 A rank 有旧图业务 replay。
- G2～G5 沿用下方 P4、P3 的准入和流量判据。G1 没有在途请求，按 Manager 事件记录暂停。
  `metrics.json` 记录实测暂停和候选内存快照，不把约 20 秒作为通过门槛。
- G6 检查 `isolation/stages.json`。所有 rank 已排空并安装新组，只有指定 F rank 注入。
  60 秒内四端 failed、双 A 返回 503，旧 UUID 重放仍为 failed，新 UUID 被拒绝。
  不要求失败后继续推理。失败时保留原目录、各服务日志及 `stages.jsonl`，重跑使用新 OUT。

## P4 TP2 Eager 异步建连与切换

P4 需要当前测试提交的完整镜像，不复用 P3 镜像。沿用固定版本基础镜像、
DeepSeek-V4-Flash ModelSlim W4A8 和原服务器目录。先检查八张 DIE 均空闲。
TP2：A0、A1 各两张，本地 MP；F0、F1 各两张，UniProc、TP1 + EP4。
TP1 回归使用同一批次中的前六张，场景顺序执行。

```bash
cd /home/cyz/afd-plugin-a3-step21/
git log -3 --oneline
export BASE=afd-a3:recovery-pinned IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp IFACE=eth0
export TP1_DIES=8,9,10,11,12,13 TP2_DIES=8,9,10,11,12,13,14,15
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-p4-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
npu-smi info
bash "$A3/build.sh" && bash "$A3/run.sh" p3-s1 p4-seq p4-t4 p4-t5
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

| 场景 | 验收内容 |
| --- | --- |
| p3-s1 | TP1 回归。新 Channel 下双 A 带载在线换组 |
| p4-seq | 同一容器连续运行 T1～T3，检查每轮 epoch 接续。也可以用下面三个独立场景定位失败 |
| p4-t1 | 双 A 带载换组，`pause=false`，两个 A 都保持推理和准入 |
| p4-t2 | 带载替换整个 A1，`pause=false`，A0 保持推理和准入 |
| p4-t3 | A0 真实 AllGather 已有一端提交时替换 F1，`pause=true`。两个 TP rank 提交 Cancel 后，落后端沿原路径完成匹配 |
| p4-t4 | F1 首个 rank 拒绝计划，`pause=false`，旧组续服，同代新 UUID 和 Store 重试成功 |
| p4-t5 | A0 的 TP rank 1 在窗口初始化后、candidate 确认前抛错。60 秒内四端 failed、双 A 返回 503、重放保持 failed、拒绝新轮次，禁止安装新组 |

每项要求 `exit-code=0`、`check/run.json` 中 `acceptance_passed=true`，
另核对清理结果无异常及强杀。批内首个失败即停；保留结果，重跑用新 OUT。
T1～T4 沿用下方 P3 的流式、短请求及恢复后完整输出判据。每个存活 rank
都要提供准备、获取通信名及排空记录；八个 rank 的安装和验证 epoch 一致。
核对存活进程、模型参数地址、原生 TP 组对象、通信名和句柄；
`comm_ms_by_rank` 给出各 A rank 耗时，`comm_ms` 为其中最大值。
`candidate_delta_bytes` 为各存活 rank 从准备前到新旧窗口共存时的设备空闲内存差值，
包含业务波动，不代表显存峰值。
T3 的 `skew.json` 记录同一请求两端的实际调用与设备 Event 检查；
只延迟原始调用，不补发 collective。它不是设备时间线。
T4 首轮四端同时下发；重试先下发 A0、A1、F0。全部 A rank 进入本轮准备后，
两个 A 各自收到有效 SSE 且各有一笔此后新发的短请求成功，才下发 F1。
最多等待 45 秒，提前中止、拒绝或超时均判失败。整轮时间包含这段等待，
不作为自然换组耗时；准入暂停仍按本地关闭至重开计算。
T5 只做冷启动基线和隔离验收，检查 `check/p4-t5/isolation/`。

## P3 服务级异步建连与切换（历史复现）

在原服务器同步测试提交后运行。P3 需要六张空闲 A3 DIE 和 DeepSeek-V4-Flash
ModelSlim W4A8 权重。两端均为 TP1、Eager、UniProc，A0/A1 各一张、F0/F1 各两张（总 EP4）。
首轮补测只跑 S4～S6。使用当时的测试提交 `707e630`，保留原结果，使用新 OUT。
启动器核对首轮镜像 ID、完整 revision 和提交差异；仅验证目录有变化时才只读挂载该目录。

```bash
cd /home/cyz/afd-plugin-a3-step21/
git log -3 --oneline
export IMAGE=afd-a3:recovery-4bd930e5325a
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp TP1_DIES=8,9,10,11,12,13 IFACE=eth0
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-p3-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
npu-smi info
docker image inspect "$IMAGE" --format '{{.Id}} {{.Config.Labels}}'
```

仅缺少匹配镜像或验证目录以外有变更时，改用当前提交完整构建：

```bash
export BASE=afd-a3:recovery-pinned IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
bash "$A3/build.sh"
```

每个场景使用独立容器，批内首个失败即停。不要省略场景名。
重跑已存在的场景请改用新 OUT。归档失败结果后再继续。

```bash
# 完整验收时先执行：bash "$A3/run.sh" p3-s1 p3-s2 p3-s3
bash "$A3/run.sh" p3-s4 p3-s5 p3-s6
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

| 场景 | 触发与预期 |
| --- | --- |
| p3-s1 | 双 A 带载，不杀进程，延迟暂停并换组 |
| p3-s2 | 双 A 均收到首个 token 后替换 A1，A0 在准备期间持续输出并接受新请求 |
| p3-s3 | F1 首个 rank 在实际 DR/GMM 后、CS 前留存来源和层号，杀 F1，立即暂停并替换 |
| p3-s4 | 延迟暂停；F1 拒绝候选计划，原服务继续推理，新 UUID 和端口重试 |
| p3-s5 | 立即暂停；同一拒绝后维持 503，新一轮复用已完成的取消 |
| p3-s6 | 同一容器先替换 A1，再替换 F1（省略 pause），验证跨轮身份和默认策略 |

检查各场景 `exit-code=0` 和 `check/run.json` 的 `acceptance_passed=true`。控制端
复用原 E2E 的进程与输出检查，拒绝仅注入到测试容器里的候选计划副本。
每个成功轮次在 `check/<场景>/<轮次>-<故障槽位>/` 保存：

- `attempts.json`、`status.json` 和 `stages.json`：检查六个 rank 的候选、安装和 probe，
  每个存活 rank 只排空一次。比较 PID、原生组对象、模型及参数地址摘要，非权重内容校验。
- `traffic.json` 和 SSE 日志：健康入口长流允许自然达到长度后续发，最终切换需 abort 和 DONE；
  短请求逐笔比对首个 token，成功恢复后另核对完整确定性输出。拒绝轮需重放原 failed。
- `metrics.json`：单机单调时钟。round_ms 从注入前至编排器观察到全部 ready，含轮询；
  admission_ms 为本地关闭至重新准入，comm_ms 单列建组期通信名获取。client_gap_ms 为
  关闭前最后一次有效流事件到首次 503 后成功短请求的响应间隔，含采样开销，不是同一请求 ITL。
  preparation_events_s 统计 SSE 有效事件而非解码 token 数。S4/S5 的整轮包括拒绝及重试。

延迟暂停时，每个健康 A 在成功轮次的 Manager 受理至关闭期间须有新发且成功的短请求
（`admitted_shorts`），Worker 开始准备至关闭期间须同时有有效 SSE 事件和短请求成功完成
（`preparation_completed_shorts`）。短请求可跨过准备起点；完全落在准备窗口内的笔数
（`preparation_contained_shorts`）仅作诊断。关闭前不得拒绝或中止。S4 只用重试的受理与
准备时刻；S5 从首轮关闭计时。时序不合格时仍保存 `metrics.json` 的 `timing_errors` 并核对
恢复后的完整基线输出，场景仍判失败。

若中途失败，保留容器根结果的 `stages.jsonl`、`console.log`、各服务日志及清理记录。
设备空闲内存为快照，运行时插桩有开销。此实验不验证跨切换保留请求或专家重分片。

## 历史 P0～P2：算子实验

以下旧镜像复现说明对应测试提交 `9aa73e3`，不使用 P3 工作树。按 `A0,A1,F0,F1` 顺序分配四张空闲 A3 DIE，每个进程只有一个本地设备。
TP1 Eager，F 分两片，真实 Push 四段算子、动态量化和 Layered GMM，复用
[合成 W4A8 专家](../async_cam_runtime.py)，无需模型目录。不启动 Motor 或 vLLM 服务。

操作者将本地测试分支同步到原服务器后，在干净工作树中执行。可复用 debug18 镜像；
启动器检查完整 revision 及文件差异，只读挂载验证目录。P2 复用 debug18 时另只读挂载
`async_cam.py` 和 `async_cam_session.py`，两个文件的 SHA-256 见 `inputs.txt` 和容器控制台。
若没有匹配镜像，改用下方构建命令。

```bash
cd /home/cyz/afd-plugin-a3-step21/
git switch --detach 9aa73e3
git log -2 --oneline
export IMAGE=afd-a3:recovery-8ae89e69d727 ONLINE_DIES=8,9,10,11 IFACE=eth0
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-online-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
npu-smi info
docker image inspect "$IMAGE" --format '{{.Id}} {{.Config.Labels}}'
```

仅缺少匹配镜像时：

```bash
export BASE=afd-a3:recovery-pinned IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
bash "$A3/build.sh"
```

## Debug3：P2 实际会话切换

沿用上方环境，新建 OUT。仅执行以下四项，每项独立容器，第一项失败时先保留现场。
每行可单独执行，失败也归档；重跑同名场景换新 OUT。不要省略场景名。

```bash
bash "$A3/run.sh" p2-idle
bash "$A3/run.sh" p2-busy
bash "$A3/run.sh" p2-a1
bash "$A3/run.sh" p2-f1
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

| 场景 | 准备及暂停时机 |
| --- | --- |
| p2-idle | 两个 F 的旧 DR 在准备前后均未完成；候选确认后停止旧组 |
| p2-busy | 两个 A 持续收发，候选确认后在完整事务边界停发 |
| p2-a1 | SIGKILL 空闲 A1，确认退出后同 DIE 启动新进程；A0 在替代启动及候选构建期间均须有正确事务 |
| p2-f1 | 空闲时 SIGKILL F1，确认退出后先停止存活端再启动替代 F1，不覆盖在途 F 故障 |

P2 在 Worker 控制线程上运行 Connector 的在线准备，数据线程继续旧组收发。每轮共用 60 秒期限。
编排器先收齐 A 的完整事务，再通知 F 取消旧 DR 并同步设备；各 rank 通过新 Store 确认旧组
quiescent 后才退组、安装候选、重启接收和执行真实全 F probe。仅故障槽位换 PID。
新旧 epoch 须不同，每代 F 完成笔数与 A 对齐；新组还要逐笔匹配原基线，正常退出。
通过要求 `exit-code=0` 和 `summary.json` 的 `passed=true`。

- `round_ms` 为变更开始至允许新组发送；`pause_ms` 从暂停指令前起算，F1 场景从注入前起算。
  `cutover_gap_ms` 只对持续发送的 A 统计，取末笔旧组与首笔新组正确结果的完成时间差。
  `resume_to_first_ms` 包含重新调度发送线程的开销。这些都是算子实验时间，不能代表实际服务恢复时长。
- `candidate.*.phases` 和 `switched` 记录单调时钟 ns。带载 A 在获取通信名之前向数据流放置 Event，
  独立线程约 100 ms 后尝试查询一次；只在 `pg < host_sample ≤ query_done < comm` 时解释该样本。
  未采到不能判定 GIL 或设备阻塞；Event 只说明此前提交的工作是否完成。无需等待采样来开始切换。
- `comm_completions` 及 `max_gap_overlapping_comm_ms` 区分准备期间的通信器停顿与正式切换间隔。
  `construct` 统计本地 pg 返回至候选确认，排除仅在 Store 等待时有进展。
  本轮不启用 HTTP 服务恢复路径，也不验证双组同时执行业务。

## Debug2：候选取消字 H2D 验证

本轮只执行下列两项。沿用上述环境，新建 OUT，先跑空闲场景，再独立跑忙时场景。
沿用 debug1（`6351b3a`）的 `p1-idle` 超时和 `p1-busy` 时间线作为对照，不重跑 P0。

```bash
bash "$A3/run.sh" p1-idle-h2d
bash "$A3/run.sh" p1-busy-h2d
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

仅在测试候选会话中，将设备端清零换成独立流从锁页 CPU 内存异步拷贝 4 字节零值。
保留初始化流同步，记录拷贝前后 Event。原会话与原对照场景使用生产初始化。

- 空闲：两个 F 在建组前、建组完成后和取消候选后均需保持同一个旧 DR 未完成。
  之后启动两个 A，旧组必须继续正确收发。若超时，按各 rank 日志的
  `zero_begin → zero_enqueued → armed → pre_sync_events → zero_ready → session → confirmed`
  定位进度。`pre_sync_events` 是同步前快照，两个 Event 都完成后才记录 `zero_ready`。
- 忙时：沿用下方 `p1-busy` 重叠和正确性要求。比较 `comm_ms`、`local_phases.comm.count`
  和 `max_gap_overlapping_comm_ms`（与 pg → comm 相交的最长完整事务间隔）。
  H2D 发生在 comm 之后，不能据此预设通信器获取停顿消失。
- 两项均在建组计时之外读回旧组和候选取消字，再通过候选自身的取消流置位。
  `summary.json` 中四个 rank 的 `cancel_check` 均应为 `[0, 0] → [0, 1]`。
  `check_candidate_begin` 之后的超时属于附加校验阶段。候选不承载业务，不参与切换。
  验收仍要求 `passed=true`、`exit-code=0`，各存活进程正常退出；失败也归档整个 OUT。

## Debug1：旧组存活与候选建组对照

每行独立执行，每个场景起一个容器，行内失败即停。先跑对照；对照失败先查环境和基线。
P0 空闲退出和 P1 互相独立。两项空闲退出均成功后再执行最后一行在途注入。
不要省略场景名（无参数仍运行历史关停回归）。重跑同名场景需新 OUT。

```bash
bash "$A3/run.sh" p0-control
bash "$A3/run.sh" p0-a1 p0-a0
bash "$A3/run.sh" p1-busy p1-idle p1-fail
bash "$A3/run.sh" p0-published p0-before-cs
```

| 场景 | 触发条件及观测 |
| --- | --- |
| p0-control | A1 空闲但保持存活，A0 单独持续发送 |
| p0-a1 / p0-a0 | 健康 A 持续发送，SIGKILL 空闲 A1 / 旧 Store 所有者 A0 |
| p0-published | 两个 F 均在下次 DR 前停住；A1 的 DS 流同步后杀 A1，再放开 F |
| p0-before-cs | 两个 F 均验证 A1 来源、层号且 GMM 已完成，在 CS 前杀 A1，再放开 F |
| p1-busy | 两个 A 连续收发时，使用独立流创建候选组，逐段记录准备成本 |
| p1-idle | 两个 F 的 DR 后置 Event 在建组前后都未完成，再让两个 A 验证旧组 |
| p1-fail | F1 向候选协商注入指定的执行计划错误；四个 rank 必须收到该错误，旧组继续工作 |

P0 两个在途用例有意隔离一笔故障事务，确认旧 A1 退出、F 选中该事务后再启动 A0 压力；
它们只验证故障后能否继续推进，不测跨注入连续延迟。所有 P0 用例观测 120 秒。
各 rank 单独使用本地单成员 Gloo，跨进程只通过真实 CAM 和父进程管道协调，不使用 torchrun 联动退出。
P1 复用 Connector 建组路径，候选只做准备，使用独立协议标识，不发送旧组 quiescent，
不向候选提交业务。候选建组与旧组数据线程并发，未验证两个数据面同时计算。

**判读与归档。** 每个场景检查 `exit-code=0` 且 `summary.json` 的 `passed=true`。
按每个 A 的两组故障前输出做逐元素精确对照（两层、含 F1 空路由），核对 F 事务总数、
旧 epoch 和窗口、退出码及候选窗口隔离。基线非有限、全零、输出不一致、超时、无建连重叠证据、
连续完成间隔超过 5 秒或清理失败均不通过。5 秒为实验停滞判据，不是服务 SLO。

- `events.jsonl` 记录阶段和确认时刻，`rank-*.log` 记录建组卡点及故障上下文。时间戳为单机 monotonic ns。
- `times-*.json` 为健康 A 完成 CPU 比对的时间序列。摘要中 `rounds_s` 是每秒事务数，
  `p99_gap_ms`、`max_gap_ms` 是事务完成间隔，不是模型 token 时延。
  p1-busy 还要求两个 A 在最早完成 plan 至最晚完成 session 的 `construct` 区间均有完成记录，
  避免仅在 Store 等待期间有进展也算通过。`local_phases` 以阶段结束点命名，单段过短可能没有样本。
- `candidate` 的 `phases` 对应 rendezvous → store → plan → pg → comm → window → session → confirmed。
  `before/after` 是设备可用内存及分配器快照（字节），peak 是进程内分配器峰值，不能代表设备总峰值。
  对比建组前、期间和结束后的吞吐及尾延迟；短窗口只作诊断，不作性能达标结论。
- 失败时保留整个目录，包括不完整的记录。退出或超时不证明旧映射安全，也不能据此推断实际模型精度。

```bash
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

## 历史 Step 2.1 关停回归（本轮不执行）

本轮只跑以下两项，复用六张 DIE、W4A8 MTP 权重和完整 Push/Pull 构建。
生产代码已变化，不能复用旧镜像。由操作者同步候选提交后，在原服务器干净工作树执行：

```bash
cd /home/cyz/afd-plugin-a3-step21/
git fetch origin backup/service-level-fault-recovery && git switch --detach FETCH_HEAD
git log -2 --oneline
export BASE=afd-a3:recovery-pinned IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp TP1_DIES=8,9,10,11,12,13 IFACE=eth0
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-shutdown-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
npu-smi info
bash "$A3/build.sh" && bash "$A3/run.sh" shutdown-pull shutdown-push
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

- `shutdown-pull`：TP1 MegaPull Eager 替换 A1 一次。检查输出与进程身份，读取六个 rank 本轮 probe 期限，等到同一容器最晚期限后才关停。恢复预算 240 秒，仅测试端等到该边界。替代 A1 和存活端均须完成正常关停。
- `shutdown-push`：TP1 AsyncPush 双 Eager，冷启动推理后直接关停，不注入故障。四个 F Worker 均须命中活跃 DR，并依次记录 `active_dr → drained → released → ffn_returned`。未命中不能算通过。
- 每项均要求 `exit-code` 为 0、`check/run.json` 中 `acceptance_passed` 为 true，无强制清理。仅在这两项的容器中观测插件关停及父进程 waitpid；逐 PID 核对六个 UniProc Worker（即 EngineCore）的会话释放与实际退出码 0。缺少观测、进程管理器强杀或仅剩进程组已清空均不合格。检查 `console.log`、各服务日志中的 `AFD_EXIT`、`AFD_REAP` 及 Pull 的 `deadlines.json`。无需运行历史汇总脚本。

## 历史 DSpark 与 W8A8 分批补测（本轮不执行）

两批独立使用[原有服务恢复 E2E](../../e2e/README.md#async-cam-service-recovery-local-a3)，先验权重，再启动服务。**当前只跑 DSpark**，不需要 W8A8 文件或设备。W8A8 传输完成后换用新的结果目录。两批均不重跑已通过的 TP4，不自动清理权重或历史结果。

## 第一批：DSpark

在原服务器有 Docker 权限的 Bash 中执行。先由操作者推送本轮提交。下列命令使用 debug16 的完整 Push/Pull 镜像；脚本核验镜像版本和代码差异，仅将当前验证目录只读挂载到一次性容器。若当前工作树已检出本轮提交，可省略 fetch、switch。

```bash
cd /home/cyz/afd-plugin-a3-step21/
git fetch origin backup/service-level-fault-recovery && git switch --detach FETCH_HEAD
git log -2 --oneline
export IMAGE=afd-a3:recovery-aa93d3b7b98e
export DSPARK_MODEL=/new_data/weight/DeepSeek-V4-Flash-DSpark-w4a8
export TP1_DIES=8,9,10,11,12,13
export IFACE=eth0
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-dspark-$(date +%Y%m%d-%H%M%S)"
A3=tests/npu/recovery_a3
echo "$OUT"
docker image inspect "$IMAGE" --format '{{.Id}} {{.Config.Labels}}'
npu-smi info
```

若本机没有该镜像，改用下列命令从当前提交完整构建一次。第二批沿用同一镜像，无须重新构建。

```bash
export BASE=afd-a3:recovery-pinned
export IMAGE="afd-a3:recovery-$(git rev-parse --short=12 HEAD)"
bash "$A3/build.sh"
```

确认六张 DIE 空闲后先执行预检。仅退出码为 0 才继续。脚本不在交互 Shell 设置 `set -e`。

```bash
bash "$A3/run.sh" preflight-dspark
```

以下为历史 Step 2.1 入口。预检通过后使用同一会话和 OUT，每项独立冷启动，失败即停。

```bash
bash "$A3/run.sh" dspark-eager dspark-target push-dspark
python3 "$A3/summarize.py" "$OUT" dspark
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

| 场景 | A Target / Draft | F | 恢复后比对 |
| --- | --- | --- | ---: |
| `dspark-eager` | Eager / Eager | Eager | 2 条 |
| `dspark-target` | FULL_DECODE_ONLY / Eager | FULL | 14 条 |
| `push-dspark` | FULL_DECODE_ONLY / 图 | FULL | 14 条 |

A0、A1 各 TP1，使用前两张 DIE；F0、F1 各两张，TP1、总 EP4，偏移 0、2。两端使用同一套 W4A8 权重。验收要求三轮均成功，恢复后共 30 条输出与各自基线一致。保存整批结果后再安排空间清理。

## 第二批：W8A8 权重传输完成后

在同一源码版本、同一镜像上单独运行。以下示例复用 debug16 镜像；若第一批使用新构建镜像，将 IMAGE 改为该标签。只检查给定根目录，不进入同名子目录，不读取 DSpark 权重。先确认十张 DIE 可用。

```bash
cd /home/cyz/afd-plugin-a3-step21/
A3=tests/npu/recovery_a3
export IMAGE=afd-a3:recovery-aa93d3b7b98e
export W8A8_MODEL=/new_data/weight/DeepSeek-V4-Flash-w8a8-mtp
export W8A8_DIES=6,7,8,9,10,11,12,13,14,15
export IFACE=eth0
export OUT="$PWD/afd-results/$(git rev-parse --short HEAD)-w8a8-$(date +%Y%m%d-%H%M%S)"
echo "$OUT"
npu-smi info
bash "$A3/run.sh" preflight-w8a8 && bash "$A3/run.sh" w8a8-graph
python3 "$A3/summarize.py" "$OUT" w8a8
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

W8A8 不开启投机解码。A0 TP2 解码图使用前两张 DIE；F0、F1 各四张，TP1、总 EP8，偏移 0、4，使用 FULL。先运行 8 项 [W8A8 算子对照](../test_afd_async_layered_w8a8.py)，缺项、跳过或失败即停止。服务恢复一轮，恢复后比对 7 条输出。

## 验收与取证

- 预检只读检查量化描述、各层专家、索引和实际 safetensors 分片的文件范围及张量键，使用固定版本的 DeepSeek-V4 分词器做本地编解码。DSpark 另查三层 `mtp`、五 token 块、目标层、投影及预测头和并行草拟 token ID。W8A8 不把 `tokenizer_config_bak.json` 当成生效配置。打印分片数并保存 `weights.json`。各用例启动前重新检查，与同批预检的配置、索引、分词器、分片大小和修改时间比对。此检查不替代源端逐文件校验和或模型实测。
- 两批分别检查 CANN 9.3.0.P257、设备、网卡、Push/Pull、图恢复入口和 41 项 910C Meta 测试。固定 vLLM `62d4bc3c`、Ascend `7dcdb690`。实际运行 AsyncPush、`TASK_QUEUE_ENABLE=0`，关闭 DBO、SP 和异步调度。
- 每项在冷启动基线和特性证据通过后，流式请求收到首个 token，再检查进程身份并替换 F1。旧流收到 abort 和 DONE，健康端进程身份不变，替代实例身份全新。各 rank 的 probe 与执行模式、UUID、替代实例 deadline 匹配，所有服务 ready，清理无错误。算术输出以 42 开头，文本、token ID、结束原因与各自冷启动一致。
- 两代 `proof.json` 必须属于不同 CAM epoch。每个 A rank 均需真实模型执行；DSpark 需返回 proposal，Target 与 Draft 按场景分别提供业务 Replay。每个 F rank 核对实际执行器精度，FULL 另需已完成同步的 Replay。F 记录不区分预热与业务；不推断所有桶均命中、权重字节一致或原生组对象身份。
- 终端打印阶段、耗时、失败原因与路径；`inputs.txt` 记录测试提交、镜像 ID、镜像提交及输入。服务日志在 `$OUT/<场景>/check/<配置>/{cold,1-F1}/`。失败后仍执行汇总与归档，保留 `console.log`、`exit-code`、`run.json`、流式记录和进程身份。重测使用新 OUT。仅本批全部通过才算该批验收通过。
