# 在 A3 上验证 DeepSeek-V4-Flash 的 AFD 独立恢复

**每轮只停一个服务。** 在一个 Docker 容器里启动 A0、A1、F0、F1。先替换 F1，推理恢复后再替换 A1。每轮都要求另外三个服务的 API 和 Worker 进程保持不变，只接收新拓扑、重建 CAMWorld、继续推理。

这是待执行的 A3 验证方案。[已有四服务记录](../../docs/support.md#tested-runtime-matrix)只覆盖冷启动。先跑 AsyncPush，再用独立容器跑 MegaPull。每次 `run` 都会建立自己的基线，结束后退出容器，保留宿主机上的结果。

## 0. 先采集 A3 宿主机环境

首次拉取时，在 A3 宿主机的工作目录执行以下命令。已有该分支的最新代码可直接进入仓库根目录。

```bash
git clone --single-branch -b codex/afd-recovery-and-scaling \
    https://github.com/wy17003/afd-plugin.git afd-plugin-recovery
cd afd-plugin-recovery
```

把 `MODEL` 改成宿主机上包含 `config.json` 的实际目录。只做环境采集时，执行完这一组命令即可。

```bash
MODEL=/data/models/DeepSeek-V4-Flash-W4A8
mkdir -p afd-results
python3 -u tests/npu/afd_a3_collect.py --model "$MODEL" \
    2>&1 | tee afd-results/afd_a3_env.txt
```

[采集脚本](afd_a3_collect.py)只依赖 Python 标准库，不拉取镜像、不启动容器、不加载权重。模型还没准备好时可去掉 `--model "$MODEL"`。要核对已有基础镜像，在同一行追加 `--image 镜像名或ID`。

查看 `afd-results/afd_a3_env.txt`，确认可用 DIE、驱动挂载路径、Docker 和本地镜像。权重索引中的 `missing/empty/unreadable` 和 `outside-model` 应为 0。指向模型目录外的分片可能在挂载后无法访问。只有使用 `--network host` 时才需要检查宿主机端口冲突。分享报告前请检查路径、进程和镜像名称中是否有敏感信息。

## 1. 首次执行

在独占的 A3 Linux 主机上准备 Docker、Python 3.9+、Git、可用的 `npu-smi` 和本地 **DeepSeek-V4-Flash W4A8** 权重。建议首轮使用两种传输都能加载的 **per-channel W4A8**。脚本启用 `--trust-remote-code`，只挂载可信模型目录。下列命令在该分支的仓库根目录执行，先改 `MODEL`。

```bash
MODEL=/data/models/DeepSeek-V4-Flash-W4A8
A3=tests/npu/afd_recovery_a3.py
npu-smi info
test -f "$MODEL/config.json"
python3 "$A3" build
python3 "$A3" run --model "$MODEL" --mode push --cases F1 A1
```

默认用逻辑设备 `0,1,2,3,4,5`。运行前核对设备空闲、驱动与[镜像版本](../../docs/installation.md#ascend-npu-installation)匹配。脚本会自动触发 `SIGKILL`，仅作用于本次启动的目标服务进程组。无需登录容器、查 PID 或手工发请求。

**先看终端的 `Results` 目录和 `summary.json`。** 首轮预期 `status` 为 `passed`，`passed` 依次包含 `B2`、`B1`、`F1`、`A1`。任一步失败就停止。先处理失败项，避免把后续报错误当成根因。

| 阶段 | 脚本做什么 | 通过条件 |
| --- | --- | --- |
| 预检 | 检查版本、设备可见性、取消接口、直发模式和算子加载 | `devices.log` 与 `preflight.log` 正常 |
| B2 · 仅 Push | 先用两个 DIE 运行[无权重收发测试](README.md#push-receive-cancellation)，再省略发送、取消接收 | `cancel.json` 中两侧分别取消 `dispatch_recv` 和 `combine_recv`，数值检查与资源清理通过 |
| B1 · 冷启动 | 同时启动四个服务，检查 `/health` 和恢复接口，向 A0、A1 各发两次固定请求 | 四端可用。每个 A 都有非空响应，重复请求的 token ID、文本和结束原因一致 |
| R1 · 空载 F1 故障 | 只停 F1，向 A0、A1、F0 下发拓扑，原槽位拉起 F1 | F0 能退出旧接收。三个存活服务保留原进程，四端同轮就绪，两个 A 的输出各自匹配基线 |
| R2 · 空载 A1 故障 | 在 R1 恢复后的同一容器内只停 A1，向 A0、F0、F1 下发下一轮拓扑 | 上轮新 F1 此时必须存活。只有 A1 换进程，四端同轮就绪，两个 A 的输出再次匹配基线 |

B1 用 `17 + 25 =`、`temperature=0`、`seed=7`、最多 32 个 token。人工看一下两端是否确实答出 42。脚本核对输出是否稳定，单题不能证明整模型精度。

## 2. 用多少卡

**首选 6 个 DIE，按 A3 每卡两个 DIE 计约 3 张物理卡。** 这是按 W4A8 估算的最小尝试，尚无本布局的实机恢复数据。四个服务各有自己的 API。A0、A1 各用一个 DP Rank，F0、F1 各用两个，四个 FFN Rank 合起来分片全部专家。

| 服务 | 实例 ID | DIE | 本地 DP | 角色内偏移 | CAM Rank | HTTP / DP RPC |
| --- | ---: | --- | ---: | --- | --- | --- |
| A0 | 10 | 0 | 1 | `dp_rank_offset=0` | 0 | 7100 / 17100 |
| A1 | 11 | 1 | 1 | `dp_rank_offset=1` | 1 | 7102 / 17102 |
| F0 | 16 | 2,3 | 2 | `ep_rank_offset=0` | 2,3 | 7101 / 17101 |
| F1 | 17 | 4,5 | 2 | `ep_rank_offset=2` | 4,5 | 7103 / 17103 |

按[模型结构](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)，只算 43 层、256 个路由专家的三块 4 bit 矩阵，`43 × 256 × 3 × 4096 × 2048 × 0.5 B = 129 GiB`。分两份每 DIE 约 64.5 GiB，64 GiB 级设备连原始专家权重都放不下。分四份约 32.25 GiB，还要留出量化参数、工作区和新旧 HCCL 窗口。实际占用取决于现场权重格式。设备编号和卡的对应关系以 [A3 设备映射](https://docs.vllm.ai/projects/ascend/en/main/getting_started/installation.html)及现场拓扑为准。

如需沿用原来的 8 DIE 配置，在 `run` 后指定 `--devices 0,1,2,3,4,5,6,7`。脚本改为四个服务各 DP2，A1 偏移改为 2。增加的两个 DIE 分给 Attention，FFN 仍是 EP4。模拟服务进程退出时，物理卡和驱动仍在工作。

## 3. 每轮如何恢复

[脚本](afd_recovery_a3.py)在容器内代行 Motor 的编排职责。四个服务都用 `CAMAsyncAFDConnector`、`async_dp=true`、TP1、eager、单 API、`uni` 执行器和 `TASK_QUEUE_ENABLE=0`。首轮关闭异步调度、DBO、投机解码和 vLLM 原生容错。AsyncPush 与 MegaPull 的选择由四端一致的 `ffn_mega_moe` 决定。

脚本通过 `afd_recovery` 插件加载 [`AFDTopologyEndpoints`](../../afd_plugin/entrypoints/serve/fault_tolerance/api_router.py)。每个服务的 [`AFDTopologyManager`](../../afd_plugin/v1/fault_tolerance/manager.py) 只向本地 EngineCore 下发指令。升级旧镜像时先执行上面的 `build`，让安装包里的入口指向新类。

1. 冷启动不传 `change_id`。A0 的 CAM Rank 0 建立初始 Store，端口为 `12499`。
2. 记录服务组长和每个 EngineCore 的 PID、Linux 启动时刻。`uni` 下 Worker 与 EngineCore 同进程。核对目标属于本次启动的独立会话后，终止该服务整个进程组。
3. 并行向三个存活端提交 `POST /afd/topology`。每端都要返回 `202 pending`。存活 A 此时应拒绝新推理并返回 `503 AFD service paused`。框架无需向对端查询成员或转发通知。
4. 旧进程组退出后，只重启目标服务，复用原设备、端口、角色和偏移，启动参数携带本轮 UUID 和新 Store。替换端不接收本轮 POST。存活端在新组等待它加入，不能先等三端 `ready` 才拉起替换端。
5. 轮询四端 `GET /afd/changes/{change_id}`。存活端完成 `prepare → rebuild`，替换端完成 `startup`。四端都要返回同一 UUID 的 `ready`。检查进程身份和两端推理输出，再进入下一轮。

首轮发给 A0 的请求示例如下。F1 的实例 ID 是 17，`afd` 描述接收方 A0。发给 A1 和 F0 时，只改 `afd`。第二轮替换 A1 时，`replacement` 改成 11，`previous_change_id` 填上轮成功的 UUID，生成新的 `change_id`，Store 端口改为 `12501`。

```json
{
  "change_id": "4ff3de0f-c22f-495e-9470-432cf18bf696",
  "previous_change_id": null,
  "replacement": 17,
  "attention": [{"instance_id": 10, "ranks": 1}, {"instance_id": 11, "ranks": 1}],
  "ffn": [{"instance_id": 16, "ranks": 2}, {"instance_id": 17, "ranks": 2}],
  "store_endpoint": {"host": "192.0.2.1", "port": 12500},
  "afd": {"role": "attention", "dp_rank_offset": 0}
}
```

示例 IP 仅用于说明。脚本会读取容器网卡的 IPv4 地址。默认使用 Docker bridge 和 `eth0`，HTTP 仅监听 `127.0.0.1`。如现场通信必须用宿主机网卡，可指定 `--network host --interface 实际网卡名`。先确认各端口空闲，限制管理接口的访问范围。`/afd/*` 没有独立鉴权。

## 4. 扩大覆盖范围

每条命令启动一个新容器。**同一条命令里的多个用例按顺序执行，一次只故障一个服务。** 先跑完 Push 的空载与生成中故障，再切换 Pull。Pull 需要 per-channel W4A8 和 `dynamicQuant=1`。它使用 A3 的 `CAMAsyncAFDConnector` 加 `ffn_mega_moe=true`，跳过 Push 专用的 B2。

```bash
# 生成中先替换 F1，推理恢复后再替换 A1
python3 "$A3" run --model "$MODEL" --mode push --skip-b2 --cases stream-F1 stream-A1

# 在同一批服务上连续验证四个槽位，覆盖旧 Store 所在的 A0
python3 "$A3" run --model "$MODEL" --mode push --skip-b2 --cases F1 A1 A0 F0 F1

# MegaPull 独立冷启动，再按相同顺序验证
python3 "$A3" run --model "$MODEL" --mode pull --cases F1 A1 stream-F1 stream-A1
```

| 用例 | 注入时机 | 额外检查 |
| --- | --- | --- |
| `stream-F1` | 两个 A 都已返回首个 token，且仍在生成 | 两条旧流都以 `finish_reason=abort` 结束。超时、异常断流或自然结束均需排查 |
| `stream-A1` | 同上 | 旧 A1 客户端断连，存活 A0 明确返回 `abort`。新 A1 能完成推理 |
| `A0` | 空载 | 旧 Store 随 A0 消失。新 A0 在本轮新端口创建 Store，其余三个服务存活 |
| `F0` 或重复 `F1` | 空载 | 检查不同专家分片、连续换组和前一轮替换端再次作为存活端参加恢复 |

流式用例证明故障发生在请求期间。若要分别命中 `dispatch_send` 或 `combine_send` 的实际写入，还需采集设备事件与 DMA 时间线。B2、HTTP 就绪和固定问答都不能单独证明旧域没有迟到写入。

## 5. 快速迭代和定位失败

```bash
# 只打印构建、Docker、四端启动和每轮拓扑参数，不访问设备
python3 "$A3" build --dry-run
python3 "$A3" run --model "$MODEL" --dry-run

# 修改代码后重新构建，只重跑一个用例
python3 "$A3" build
python3 "$A3" run --model "$MODEL" --cases A1 --timeout 1800

# 仅检查冷启动和两端基线，不注入故障
python3 "$A3" run --model "$MODEL" --skip-b2 --cases cold
```

[Dockerfile](../../docker/Dockerfile.a3-recovery)默认采用安装指南锁定的基础镜像，可用 `build --base-image` 指定本地同版本镜像。首次构建需要可用的 CANN 编译环境和 Python 构建依赖。普通 Python 运行时和测试脚本修改可复用原生层缓存。修改 `csrc/npu` 后重新构建绑定和 CANN 算子，并重跑 B2。`--skip-b2` 只建议在同一套算子已通过后用于加速迭代。

默认每次启动和每轮恢复的外部等待预算各为 1200 秒。存活端从接受拓扑起计时，包含替换端加载权重的时间。`--timeout` 同时传给四端 `control_timeout_s`。超时后本轮失败，不会通过重启健康服务补救。容器退出时的统一清理不计入恢复。

结果默认写到 `afd-results/<时间>-<模式>/`，也可用 `--out` 指定一个新目录。先看 `summary.json` 最后一个通过项。日志保存在各服务**最近一次启动**的目录里，例如第二轮存活的 F1 仍向 `01-F1/F1.log` 写日志。

| 现象 | 先看哪些证据 |
| --- | --- |
| 容器或算子起不来 | `docker.txt`、`image.txt`、`devices.log`、`preflight.log`、`cancel.log`。核对驱动挂载、CANN、算子版本与设备编号 |
| B1 未通过 | `00-cold/*.launch.json`、`*.log`、`status.json`。通用 `404 Not Found` 表示路由未加载，已注册的接口对未知 UUID 返回 `404 Unknown AFD change` |
| POST 返回 409 | 本轮 `*.topology.json` 和 `*.accepted.json`。核对前驱 UUID、接收方偏移、实例顺序和新端口 |
| 停在 `prepare` | 本轮 `status.json` 和存活端日志。查取消字、旧接收退出、StreamAbort、设备同步和 Worker 的异常栈 |
| 停在 `rebuild` 或 `startup` | 本轮替换端日志和 `target.json`。核对新 Store、各端 UUID、窗口显存、旧组销毁、收发探测 |
| 进程或结果不符 | 对照 `before.json`、`processes.json`、`*.sse`、`00-cold/*.first.json` 和 `*.after.json`。核对专家分片和旧请求终止情况 |

协议详见[恢复配置](../../docs/configuration.md#fixed-slot-recovery)、[Worker 取消顺序](../../docs/design/module/execution_platforms.md#npu-worker-recovery)和[通信组切换](../../docs/design/module/connector_contracts.md#cam-session-recovery)。
