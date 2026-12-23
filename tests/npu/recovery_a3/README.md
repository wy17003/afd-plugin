# A3 正常冷启动计时

临时 test(npu)；基线 734ef4c，沿用 650fec3 的 CANN 构建兼容和 9820f08 的独立编号。
仅启动四个独立服务，使用 DeepSeek-V4-Flash ModelSlim W4A8、AsyncPush、EP 权重过滤、
`VLLM_PLUGINS=ascend,afd`、`TASK_QUEUE_ENABLE=1`，不注入故障。

| 场景 | A0、A1 各自配置 | F0、F1 各自配置 | DIE | 轮数 |
| --- | --- | --- | --- | --- |
| S1 | TP1 Eager | DP2 TP1 + EP，Eager | 6 | 3 |
| S2 | TP1 FULL_DECODE_ONLY | DP2 TP1 + EP，FULL | 6 | 3 |
| S3 | TP2 FULL_DECODE_ONLY | DP2 TP1 + EP，FULL | 8 | 3 |

## 原服务器执行

先将本地计时分支推送至 origin。在原服务器独占设备，确保原工作树干净，
不与恢复实验并行。容器使用 bridge 网络，IFACE 为容器内网卡。沿用原验证目录和基础镜像。

```bash
set -euo pipefail
cd /home/cyz/afd-plugin-a3-step21/
git fetch origin codex/afd-cold-start-timing
git switch --detach FETCH_HEAD
git log -4 --oneline
git merge-base --is-ancestor 9820f08 HEAD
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
bash "$A3/run.sh" preflight
bash "$A3/run.sh" S1 S2 S3
python3 "$A3/summarize.py" "$OUT"
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

构建使用提交快照，完整编译 Push/Pull，核对 CANN 9.3.0.P257、运行时版本和计时锚点。
源码提交号缺失时需另查基础镜像来源。无参数 run.sh 等同预检加九轮。
每轮新建容器、并行启动服务，不清主机页缓存，不挂载额外编译缓存。
保留首轮与后两轮；缓存目录和主机内存快照只能辅助判断，不能证明缓存命中。
S3 相对 S2 还改变了设备布局和并行规模，差值不能直接归为 TP 建组成本。

每轮要求四端 /health 返回 200，两个 A 各一次并发流式算术请求返回 42 开头及 DONE，
所有适用计时齐全、拓扑及捕图符合配置，清理通过。F 接收线程允许沿用原验证程序的
超时强制清理例外，见 cleanup.json。失败停止，先查看该轮 console.log、各服务日志和 events。
重测使用新 OUT；不覆盖旧轮次。失败后也可独立执行以下命令保留部分结果：

```bash
python3 "$A3/summarize.py" "$OUT" || echo "结果不完整，见 summary.json"
tar -czf "$OUT.tar.gz" -C "$OUT" .
```

## 计时口径

仅在被测进程的 Python 导入阶段对指定模块内存插桩，不改源码或原生算子，不添加屏障或设备同步。
每个进程独立记录 JSONL：同机单调时钟纳秒、实例、PID、事件、附加值。
以下均为主机墙钟间隔，包含既有同步、调度、插桩及等待；不表示纯设备工作时间。
一级阶段用于归类，存在并行、嵌套和未归类间隙，不能相加代替端到端时间。

| 阶段 | 二级计时项及边界 |
| --- | --- |
| 1 进程 | 1.1 启动命令至对应 Engine spawn；1.2 spawn 至创建 Executor（另列 Engine DP 初始化）；1.3 Executor 至 Worker 进入 init_device |
| 2 设备 | 2.1 init_device 至进入原生分布式初始化；2.2 原生分布式初始化（另列 World、TP、DP、EP、Ascend 组）；2.3 ModelRunner 构造 |
| 3 模型 | 3.1 create_model；3.2 load_weights（含读取、分片及装载）；3.3 权重加载返回至 eval 前，含 GC、缓存清理和权重转换；3.4 F 执行器构造及签名 |
| 4 CAM | 4.1 rendezvous 至取得 Store；4.2 Store 回调协商及校验；4.3 创建通信组至取得 HCCL 通信名；4.4 Session 初始化 |
| 5 执行 | 5.1 A/F 配对预热至原有设备事件完成；5.2 F 捕图；5.3 F 启动接收至首次循环准备完成（图模式至发布服务）；5.4 A 内存 Profile；5.5 A KV 初始化；5.6 A 预热总段，另列 JIT、Target 捕图及其余开销 |
| 6 就绪 | 6.1 Engine 主体构造返回至发出 READY；6.2 实例最后一个 READY 至首次观察 HTTP 健康，含 100 ms 轮询间隔及请求延迟 |

S1 的 F 通过常规接收循环处理 A 的预热，没有独立配对预热区间。图模式另列 warmup、
captured 协同等待及 A 等待 F 发布服务。F 的 Engine READY 可能早于 CAM 初始化；
不能以单个 F 的 HTTP 或 READY 代替全局就绪。未启用 Draft，不采集 Draft 图。
捕图计时反映实际调用完成，不证明具体业务桶 Replay。

## 结果

- `ranks.csv`：按轮次和 CAM rank 记录秒数、实例、PID、设备以及相对首次启动的 Store 到达和 Session 完成时间。
  共享的 Engine/HTTP 区间在所属 rank 行重复，空白表示不适用。
- `roles.csv`：每轮按 A/F 统计适用项的最小、平均、最大秒数和最慢 rank。
- `critical.csv`：首次启动至四端 HTTP 健康、最慢实例、各端就绪时间、Store 到达偏差、
  最晚到达至最后 Session 完成。Store 包含重试及等待客户端，后者也包含协商等待，均非纯网络时延。
  首次非空文本和完整推理另计，不计入冷启动；首文本不等于设备首 token 生成时刻。
- `summary.json`：预检及九轮缺失或失败则 errors 非空、汇总退出非零。原始 launch.json、
  服务日志、SSE、events、缓存快照及 timing.json 按轮保留，宿主机可仅用 Python 3.9+ 离线重算。
