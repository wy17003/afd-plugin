# A3：FFN MP 在线切换与准备超时隔离（临时提交）

仅在单机 A3 的 **6 个空闲 DIE** 上运行。脚本会启动多个真实服务并向指定的旧进程组注入故障。
三项均为 DeepSeek-V4-Flash W4A8、Compact AsyncPush、2A2F、TP1、同步 Eager、
FFN EP4，关闭前缀缓存和投机解码。前两项给全部服务（含替代端）设置
`AFD_EXPERIMENTAL_FFN_MP_ONLINE=1`，仅 F0 使用试验性 MP；超时项关闭开关，全员 UniProc。
此工具不属于正式支持声明或 CI 门禁。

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
export TP1_DIES=8,9,10,11,12,13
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

## 单项运行与补测

`preview` 需要宿主机 Python 3.11–3.13 和 httpx，仅打印计划，不使用设备或 Docker。
`TP1_DIES` 必须恰好包含六个递增的 DIE 编号。容器内 `IFACE` 要有 IPv4 地址。

```bash
bash "$A3/run.sh" preview all
bash "$A3/run.sh" run all
# 需要补测时仅执行对应一行，每次都创建独立目录
bash "$A3/run.sh" run mp-survivor
bash "$A3/run.sh" run uni-to-mp
bash "$A3/run.sh" run online-timeout
```

`all` 按下表顺序每项启一个新容器，失败即停；可传多个不同的单项名。共三次冷启动、
三轮正向恢复、一次预期隔离。每项独立执行环境和权重预检，复用
[正式恢复驱动](../../e2e/recovery/recovery.py) 的进程管理、故障注入、HTTP 控制及输出校验。

| 单项 | 故障与切换 | 关键证据 |
| --- | --- | --- |
| `mp-survivor` | F0 以 MP 冷启，在线替换 A1 | A0 续服；F0 的两个独立 Worker 跨轮保持，参与旧组释放和新组 probe |
| `uni-to-mp` | 全 UniProc 冷启，默认暂停替换 F0 为 MP；同一部署在线替换 A1 | 首轮先关准入再准备，下一轮先准备再关准入，退役 epoch 与首轮候选一致 |
| `online-timeout` | A0 带载，终止 A1 且不启动替代端，三端均 `pause=false` | A0 明确命中期限，旧流正常中止，三端失败隔离，不能误恢复或释放旧组 |

在线轮均要求 A0 在注入前收到首个 token，通知后新发请求与冷启动输出一致、变更仍为
`pending`、旧流仍活跃。长流保留正式 TP1 的 4096 上下文，最多生成 3968 个 token，
忽略 EOS。每条流始终使用同一 completion ID，恰好一个 `abort`，其后只有
`[DONE]` 和正常 HTTP EOF。提前自然结束、重复终态、后续 token 或连接截断均失败。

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

仅复测超时隔离时，同步最新临时提交，按上面的环境变量重新执行 `build`，然后运行
`bash "$A3/run.sh" run online-timeout`。该项独立冷启，无需先跑两项 MP 用例。

## 验收与归档

默认输出 `afd-results/<HEAD 前 12 位>/`，可用 `OUT` 指定其他可写目录。每次
`build` 或 `run` 创建独立目录并在退出时打包同名 `.tar.gz`，保留首次失败包和补测包。
外部中断时保留未打包的目录。批次及单项 `exit-code` 都应为 0，未执行项不计通过。
每项还要求 `check/run.json` 的 `acceptance_passed=true` 和 `check/audit.json`
的 `passed=true`；进程清理有强杀或错误均失败。

外层 `cleanup.forced` 为空也可能发生 vLLM 内部强杀。查看 `check/tp1/shutdown.json`：
按最后一代进程身份核对每个在役 EngineCore 退出主循环，检查 vLLM 进程管理器和
MP 执行器的强杀记录。故障注入杀掉的旧进程不参与关停检查；替代进程参与。
普通 SIGTERM 或连接挂断不算强杀，`MPClient: complete` 也不能证明正常退出。

- `commit.txt`、`selection.txt`、`inputs.txt`、`native.sha256`、`weights.json`、
  `plan.json` 和 `console.log` 记录环境与计划。
- `check/tp1/` 下查看 `control.jsonl`、启动命令、服务日志、进程身份、原始 HTTP/SSE、
  `pending/`、`status.json` 与 `order.json`。正向每轮要求四端就绪、存活进程身份不变、
  被替换进程换代、两个 A 的 token ID、文本和结束原因与各自冷启动一致。逐 rank 核对
  CAM 启动 PID、probe 和旧 epoch 释放，替代端不应释放旧 epoch。
- `elapsed.json` 是正向整轮时长，不是准入暂停时长。超时项检查可观察的旧组退役日志，
  不能证明设备完全排空、长期无泄漏、部署访问隔离或其他执行组合安全。
