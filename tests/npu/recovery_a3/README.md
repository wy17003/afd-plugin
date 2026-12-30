# A3：FFN MP 在线切换与固定拓扑回归（临时提交）

仅在单机 A3 的空闲 DIE 上运行。SP 采用 1A2F 无故障在线换组，其余场景采用
2A2F 并向指定的旧进程组注入故障。均为 DeepSeek-V4-Flash W4A8、FFN TP1 + EP4，关闭前缀缓存。每个 F 服务
各有本地 DP2。仅 DSpark 场景启用投机解码。实验不作为正式支持声明或 CI 门禁。

## 构建和安装

在临时提交的仓库根目录执行。宿主机需要 Bash 4.3+、Git、Docker、npu-smi 及原驱动映射；
容器沿用原 A3 的 privileged、bridge 和 16 GiB 共享内存配置。基础镜像是预装了固定上游
及构建依赖的 `afd-a3:recovery-pinned`，不要指定旧版实验的成品镜像。
镜像内 Python 3.12，vLLM `62d4bc3c`、vLLM-Ascend `7dcdb690`、
torch `2.10.0+cpu`、torch-npu `2.10.0.post7`、CANN `9.3.0.P257`。

```bash
export A3=tests/npu/recovery_a3
export BASE=afd-a3:recovery-pinned IFACE=eth0
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
export DSPARK_MODEL=/new_data/weight/DeepSeek-V4-Flash-DSpark-w4a8
export TP1_DIES=8,9,10,11,12,13
export TP2_DIES=8,9,10,11,12,13,14,15
npu-smi info
bash "$A3/run.sh" list
bash "$A3/run.sh" build
```

`build` 只打包已提交的 HEAD。Dockerfile 在新目录执行
`AFD_BUILD_ASCEND_OPS=1 AFD_SKIP_ACLNN_BUILD=0 SOC_VERSION=910c python setup.py build_ext --inplace`，
再用 `AFD_BUILD_ASCEND_OPS=0 python -m pip install --no-build-isolation --no-deps -e .`
安装入口；第二步复用刚编好的扩展。无需在主机安装插件或挂载补丁。
每次代码或工具提交后重新构建，默认镜像名随提交变化。启动前检查镜像标签、包版本、
扩展路径、原生库散列、插件入口、两个 A3 后端、图恢复 ABI、DIE 数量及模型量化。

仅 `mp-dspark-tp2` 使用 `DSPARK_MODEL`，额外检查三层草稿、权重分片、专家索引、
分词器和并行草拟 token；普通 MTP 权重不能代用。各资源列表必须严格递增，
容器内 `IFACE` 要有 IPv4 地址。不同场景按顺序使用资源，资源列表允许重叠。

## 默认七项与单项复测

`preview` 需要宿主机 Python 3.11–3.13 和 httpx，仅打印计划，不使用设备或 Docker。
`all` 按下表顺序每项一个新容器，失败即停。共 7 次冷启动、10 轮正向变更，
包括 5 轮在线替换 A1、1 轮 SP 在线换组和 4 轮先暂停再替换。每项都可独立重跑，也可传多个不同的单项名。

```bash
bash "$A3/run.sh" preview all
bash "$A3/run.sh" run all
# 按需分批或复测；每条命令创建独立结果目录
bash "$A3/run.sh" run mp-dbo-async mp-push-sp mp-dspark-tp2 mp-pull-tp2
bash "$A3/run.sh" run promotion pull-tp2 push-multi
bash "$A3/run.sh" run mp-push-sp
```

| 单项 | DIE | 执行与注入 |
| --- | ---: | --- |
| `mp-dbo-async` | 8 | Push，A TP2 Eager、DBO + 异步调度，F FULL；在线替换 A1 |
| `mp-push-sp` | 8 | Push，A0 本地 DP2 × TP2 FlashComm1，双端图；带载在线换组，不终止或替换实例 |
| `mp-dspark-tp2` | 8 | Push，A TP2、DSpark，双端图；在线替换 A1 |
| `mp-pull-tp2` | 8 | MegaPull，A TP2，同步 Eager；在线替换 A1 |
| `promotion` | 6 | Push，TP1 Eager；先验证在线请求 409、原 UUID 查询 404，再依次替换 F0、A1、F1 |
| `pull-tp2` | 8 | MegaPull，A TP2，同步 Eager；先在线替换 A1，再默认暂停带载替换 F1 |
| `push-multi` | 8 | Push，A TP2，同步 Eager；A0 带载，默认暂停，同轮替换 A1 和 F1 |

前四项在全部服务（含替代端）开启 `AFD_EXPERIMENTAL_FFN_MP_ONLINE=1`，仅 F0 使用
FFN MP，F1 始终 UniProc。后三项关闭开关：`promotion` 冷启 F0 为 MP，首轮默认先暂停、
无候选阶段，换为 UniProc 后在线替换 A1，最后默认暂停带载替换 F1；另两项的 F 均用
UniProc。所有 A 的 TP2 配置均使用 MP，TP1 使用 UniProc。

双端图指 A 为 `FULL_DECODE_ONLY`、F 为 `FULL`。SP 共用 `TP2_DIES`：
前 4 个 DIE 给 A0，后 4 个由 F0、F1 平分。A0 保留本地 DP2，拆成两套 DP1 不会激活 SP。
以新 UUID 和 Store 地址、原成员和 `pause=false` 先通知 A0 和 MP F0；
确认 A0 在 `pending` 期间完成新请求且旧流仍有进展后，再通知 F1 完成换组。
三端进程身份必须不变，8 个 rank 均须退役旧组并通过新组 probe。结果在
`check/tp2/1-rotate/`，整轮耗时包含续服检查，不计为实例故障恢复。

DBO 使用 4 条 A0 并发流，A 端将 `--max-num-seqs`
调为 8，为并行短请求留出容量。

## 验收口径与保留复测

复用[正式恢复驱动](../../e2e/recovery/recovery.py) 的进程管理、故障注入、HTTP 控制及输出校验。
在线轮均要求 A0 在变更前收到首个 token，通知后新发请求与冷启动输出一致、变更仍为
`pending`、旧流仍活跃。图或 DBO 只在 A0 核对准备期的 1、2、4 三批请求，
冷启和变更后核对全部在役 A。TP2 在线项的上下文上限为 32768，其余为 4096。
长流预留 128 个位置，忽略 EOS。每条流始终使用同一 completion ID，恰好一个
`abort`，其后只有 `[DONE]` 和正常 HTTP EOF。提前自然结束、重复终态、
后续 token 或连接截断均失败。

以下三项均为 6 DIE、Push TP1 同步 Eager，仅按需复测，不包含在 `all`：

```bash
# 开关开启，F0 MP 存活，在线替换 A1
bash "$A3/run.sh" run mp-survivor
# 开关开启，先默认暂停将 F0 从 UniProc 换为 MP，再在线替换 A1
bash "$A3/run.sh" run uni-to-mp
# 开关关闭，全部 UniProc，A0 带载，终止 A1 不启动替代端
bash "$A3/run.sh" run online-timeout
```

超时项的服务期限为 60 秒。先通知 A0，借上述新请求完成后再通知两个 F，使 A0 的期限
先开始。全部通知后要求旧流再有 token 且 A0 仍为 `pending`。观察侧额外保留 30 秒
收集响应，不延长服务期限。A0 要有本次 `stage=failed reason=deadline`，不能由提前
关准入的常规恢复路径代替。A0 还应有且仅有一次同一变更的 `AFD online expiry`
`stage=cancel_issued`，证明本地已提交旧 CAM 停止信号，不代表设备已排空。
各存活端要保持进程身份，查询及原 UUID 原载荷重放均为
`failed`，新推理返回 503，日志无成功候选、ready、probe 或旧组销毁、释放。
迟到成功不重开准入由 CPU 回归覆盖。仅此场景将 A0 的
`--shutdown-timeout` 设为 0；完成流、HTTP 和进程身份检查后才发送关停信号，
让 A0 在退出时取消仍在调度的请求，待其进程组退出再关 FFN。保留 Worker 退出预算，
不以关停触发的中止充当测试结果。

## 验收与归档

默认输出 `afd-results/<HEAD 前 12 位>/`，可用 `OUT` 指定其他可写目录。每次
`build` 或 `run` 创建独立目录并在退出时打包同名 `.tar.gz`，保留首次失败包和补测包。
外部中断时保留未打包的目录。批次及单项 `exit-code` 都应为 0，未执行项不计通过。
每项还要求 `check/run.json` 的 `acceptance_passed=true` 和 `check/audit.json`
的 `passed=true`；外层清理有强杀或错误均失败。

外层 `cleanup.forced` 为空也可能发生 vLLM 内部强杀。查看 `check/<tp1 或 tp2>/shutdown.json`：
按最后一代进程身份核对每个在役 EngineCore 退出主循环，检查 vLLM 进程管理器和
MP 执行器的强杀记录。故障注入杀掉的旧进程不参与关停检查；替代进程参与。
普通 SIGTERM 或连接挂断不算强杀，`MPClient: complete` 也不能证明正常退出。
仅将已退出主循环的 **UniProc FFN FULL** 被进程管理器整组回收的历史模式记入
`check/audit.json` 的 `full_ffn_forced`，须单独报告，不能称为正常关停；
Attention、FFN MP、Eager 和其他强杀不在该例外内。

- `commit.txt`、`selection.txt`、`inputs.txt`、`native.sha256`、`weights.json`、
  `plan.json` 和 `console.log` 记录环境与计划。
- `check/<tp1 或 tp2>/` 下查看 `control.jsonl`、启动命令、服务日志、进程身份、原始 HTTP/SSE、
  `pending/`、`status.json` 与 `order.json`。正向每轮要求全员就绪、存活进程身份不变、
  被替换进程换代、各 A 的 token ID、文本和结束原因与各自冷启动一致。逐 rank 核对
  CAM 启动 PID、probe 和旧 epoch 释放，替代端不应释放旧 epoch。
- `elapsed.json` 是正向整轮时长，不是准入暂停时长。超时项检查可观察的旧组退役日志，
  不能证明设备完全排空、实际 DBO 重叠、各图桶 replay 或长期无泄漏。MegaPull 不向被杀的
  A1 派发请求；不覆盖完整发布后该源退出的远端回写风险。
