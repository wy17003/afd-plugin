# A3：FULL_AFD 集成后的服务恢复回归（临时提交）

在原单机 A3 实验主机执行。使用集成分支上紧跟正式终点 `a979c026` 的临时提交和空闲 DIE。
脚本在 Docker 中安装本次提交、启动真实 V4 Flash 服务，并终止指定的服务进程组。
不覆盖 A5、V4.1、CAM V2、Persistent MegaFFN、PA/DA 共享 F 或动态扩缩容。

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
DSpark 还核对权重索引、分片头和分词器；普通 MTP 权重不能代替 DSpark。

## 分批与单项执行

`preview` 需要宿主机 Python 3.11–3.13 和 httpx，仅打印计划，不访问设备。
`run` 可依次接受多个批名或单项名；按列出的顺序、每项一个新容器，失败即停。
基础权重跑 core 和 features。DSpark 使用独立权重，不参与前两批。

```bash
bash "$A3/run.sh" preview all
bash "$A3/run.sh" run core
bash "$A3/run.sh" run features
bash "$A3/run.sh" run dspark-tp2
# 示例：仅复测多实例故障，输出到新目录
bash "$A3/run.sh" run push-multi
```

也可一次运行 `bash "$A3/run.sh" run all`。一次 Meta 预检和 8 项服务场景，
共 9 次冷启动、12 轮正向变更、1 轮预期隔离。沿用正式
[恢复 E2E](../../e2e/recovery/cases.py) 的命令、HTTP、进程身份、输出校验和清理。
不对生产源码插桩。每项都执行运行时预检；独立 `preflight` 另跑 910C 的
Push/Pull 注册、通信和取消 Meta 检查，跳过不计通过。

| 批次 | 单项 | 主要覆盖与资源 |
| --- | --- | --- |
| core | preflight、cold-start | 6 DIE；全局 DP 对照独立编号，均开启 EP 权重过滤，恢复插件关闭 |
| core | promotion | 6 DIE；复用 906c205b，冷启 F0 MP 拒绝在线，换 UniProc 后在线 A1、默认暂停 F1 |
| core | push-multi | 8 DIE；TP2 AsyncPush 同一次部署，双 A、双 F、跨角色双故障 |
| core | missing-ffn | 8 DIE；TP2 双图，不启动替代 F1，确认三端 failed、幂等重放及 A 持续 503 |
| features | pull-tp2 | 8 DIE；MegaPull TP2 同步 Eager，在线 A1、带载 F1 连续恢复 |
| features | dbo-async | 8 DIE；TP2 DBO + 异步调度、F FULL，带载替换 A1 |
| features | push-sp | 8 DIE；本地 DP2 × TP2 FlashComm1，双图带载替换 F1 |
| 单独 | dspark-tp2 | 8 DIE；DSpark TP2 双图在线 A1，再带载替换 F1 |

`push-multi` 采用 2A2F，同一次冷启动后依次替换 `A0+A1`、`F0+F1`、
`A1+F1`。前两轮空载，第三轮由健康的 A0 保持活跃流。每轮先向两个旧进程组
发信号，确认两组均退出，再使用同一个变更 UUID 和同一个新 Store 通知两个存活端、
拉起两个替代端。逐轮核对四端 ready、存活进程身份、故障进程换代、输出与冷启动
一致，以及本轮退役的旧 epoch 对应上一轮候选 epoch。同轮不要求两个进程同时退出。

`TP1_DIES`、`TP2_DIES` 是 6/8 DIE 资源池的名字。
列表必须严格递增，容器中的 `IFACE` 应有 IPv4 地址。只使用每次挂载的那份权重，
不自动修改配置。未配置 DSpark 的 MTP 目录不启用投机解码。

仅 `dspark-tp2` 和 `pull-tp2` 将上下文上限调到 32768，长流最多生成 32640 个
token，给提示词和草稿留出 128 个位置。P9 的 TP2 图模式中，首条 2048-token 流约
53 秒就到达长度上限，替代实例约 95 秒后才切换。这里要求从注入前首个 token 到
`abort` 和 `[DONE]` 始终是同一条 HTTP 请求、同一个 completion ID；提前结束即失败，
不续发替代流。其余场景沿用正式 E2E 的请求和上下文长度。

## 验收与归档

默认输出 `afd-results/<HEAD 前 12 位>/`，可用环境变量 `OUT` 改到其他可写目录。
每条 build/run 命令创建唯一子目录，并在正常返回或检查失败时打包为同名
`.tar.gz`。保留构建和各测试批次的压缩包，包括首个失败，外部中断时保留未打包的目录。
同一批次看 `selection.txt` 和批次、单项两级 `exit-code`；没有执行的项目不计入通过。
服务驱动直接接收容器信号，完成进程组清理后才执行日志审计。默认 `docker stop`
为清理预留 360 秒，避免在正式 E2E 的退出和回收期限内强杀驱动。

- 服务项同时要求退出码 0、`check/run.json` 的 `acceptance_passed=true` 和
  `check/audit.json` 的 `passed=true`。缺失 F1 的成功指按预期隔离，不能计为恢复成功。
- 查看 `inputs.txt`、`native.sha256`、`weights.json`、`plan.json`、`console.log`，
  以及 `check/<profile>/` 中的实际命令、进程身份、原始日志、HTTP/SSE 和逐轮状态。
  正向轮看 `order.json`：所有健康服务的暂停顺序和候选 epoch、每个 rank 的新组 probe、
  健康 rank 的旧组释放。在线轮同时要求 pending 时新请求有进展、旧流仍活跃，
  切换时中止并收到 `[DONE]`，恢复后 token ID、文本及结束原因与冷启动一致。
- `elapsed.json` 是整轮时长，不能作准入暂停时长。外层强杀或残留按失败记录；
  FFN FULL 内部强制回收仍是已知限制。历史 TP2 MegaPull 完整发布后 A 退出的
  `507015` 风险未覆盖。该矩阵验证服务行为和日志中可见的执行路径，不证明实际 DBO
  重叠、每个图桶 replay、权重地址不变、卡间远端写安全或长期无泄漏。
