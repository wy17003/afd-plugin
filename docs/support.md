# Supported configurations

AFD is experimental. Registration and accepted configuration do not establish
hardware qualification; evidence below is scoped to its model, topology and
source revision. See [installation](installation.md) for the pinned runtime stack.

## Models

| Model family | Execution scope |
| --- | --- |
| DeepSeek V2 / V3 / V3.2 | CUDA P2P and synchronous Ascend paths; DeepEP M2N admits V2 only. Each role loads its required components. CUDA rejects speculative decoding and LoRA. |
| DeepSeek V4 Flash | CUDA P2P or Ascend CAMP2P / Async CAM / Async Mega (A5); backend-specific limits are in the matrix below. CUDA rejects LoRA. |
| DeepSeek V4.1 | Ascend NPU text-only with `--language-model-only`, PP=1, and synchronous CAMP2P with gate on FFN; Engram rejects native DBO/ubatching and Async CAM layered extraction is rejected at admission. Synchronous CAMP2P evidence covers the [PR #693](https://github.com/vllm-project/afd-plugin/pull/693#issuecomment-7436626161) A5 4A4F eager/graph smoke at `f79caf8` (identical content, with Engram and ACL graph on Attention only; earlier full GSM8K/performance runs were on `6c9adc2`) without claiming native numerical parity. Historical Async non-layered A1/F12 W8A8 evidence is in PR #534; Async CAM layered execution is not hardware-qualified. |
| Qwen3 MoE | CUDA; P2P gates on FFN, DeepEP M2N gates on Attention. Rejects sequence-parallel MoE, EPLB, PP, speculative decoding, LoRA and NPU. |
| Qwen3.5 / Qwen3.6 MoE | CUDA text-only with `--language-model-only`; evidence covers Qwen3.6-35B-A3B native DP4/TP1/EP4, synchronous AFD 2A1F eager/graph, and DeepEP M2N 2A2F eager/graph/Attention TP2 on the FFN Worker and the standalone FFN service. DeepEP M2N gates on Attention, which also runs the gated shared expert. GDN DBO, PP, async and multi-node execution are unsupported; NPU/multimodal are unsupported or unverified, quantization is unverified, and no performance claim is made. |

Architecture aliases and wrapper ownership are recorded in
[model integration](design/module/model_integration.md#model-registration).
For deployment commands, use the [recipe index](../recipe/README.md).

## Tested runtime matrix

This table separates accepted runtime configurations from validation evidence.
Both backends require ModelRunnerV2. A test case or a historical result does not
qualify every model/topology combination on the current target.

| Platform/path | Execution | Ubatching | Routing/quantization limits | Evidence |
| --- | --- | --- | --- | --- |
| CUDA V2 + `P2pNcclAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph | Exactly two native microbatches; Attention DP1 or DP > 1 | Model-specific gate placement; PP/CP, elastic EP, EPLB, SP MoE, and compile SP rejected; role ranks equal DP x TP | Source-specific GPU validation is linked below; coverage is limited to the recorded model/topology combinations. DeepSeek-V2-Lite has known DBO shutdown failures. Qwen3.5/3.6 GDN DBO is unsupported. |
| CUDA V2 + `DeepEPM2NAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph; SM90 or newer | Exactly two native microbatches, enabled on both roles; Attention DP1 or DP > 1, TP1 or TP2 | Qwen3 MoE (all layers MoE, no shared expert), DeepSeek-V2, or text-only Qwen3.5/3.6 MoE without DBO; `compute_gate_on_attention=true`; FFN TP1 with EP over all FFN ranks, linear placement, `allgather_reducescatter` all2all and the Triton MoE weight layout; BF16 or block-128 FP8 payload; EPLB, PP/CP and SP MoE rejected | Historical vLLM 0.30 Qwen3-30B-A3B 2A2F GSM8K E2E for eager, graph, graph + DBO, and Attention TP2 eager/graph on H100 and H200, and for eager, graph and graph + DBO on GB200; two-node 2A2F eager, graph and graph + DBO with Attention and FFN on separate nodes. DeepSeek-V2-Lite: [E2E definitions](../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py). Qwen3.6-35B-A3B: [E2E definitions](../tests/e2e/models/qwen3_6/test_qwen3_6.py). [GPU connector device tests](../tests/gpu/README.md) |
| Ascend V2 + `CAMP2pAFDConnector` | Eager, `FULL`, or `FULL_DECODE_ONLY` native V2 ACL Graph | Eager or graph native DBO with two ubatches and Attention DP > 1; plain MLA graph DBO requires `FULL_DECODE_ONLY` | `compute_gate_on_attention` may be `false`, or `true` for DeepSeek-V4 at TP=1 (DBO needs Attention DP > 1 with two ubatches); `connector_extra_config.quant_mode` may be `0`, or `4` for the MXFP8 transport (equal Attention/FFN rank counts, at least three AIV cores, `a2e` build that takes `x_scale` and `quant_mode`); PP/CP, elastic EP and EPLB rejected; model-specific SP policy; role ranks equal DP x TP | The [0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651) covers V2-Lite Graph + DBO in 2A1F and 2A2F. Earlier Lite evidence is linked below. `quant_mode=4` has no device run in this repository yet. |
| Ascend V2 + `CAMAsyncAFDConnector` | Eager or native decode graph on Attention; layered FFN eager or FULL | Two native DBO microbatches on Attention, including DP1 and with FFN FULL; FFN stays outside the native DBO schedule | Experimental DeepSeek-V4 W4A8/W8A8 on A3/910C; `async_dp=true`, `compute_gate_on_attention=true`, and `dynamicQuant=1`; PP/CP unsupported; plugin-owned async CAM ops required | The [0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651) covers DeepSeek-V4-Flash W4A8 cross-pod and interleaved Async CAM layouts and a DSpark PD Graph run. |
| Ascend V2 + `CAMAsyncMegaAFDConnector` | Eager on both roles | Native DBO on Attention sharing one window per rank | Experimental DeepSeek-V4-Flash MXFP4 on Ascend A5; `async_dp=true`, `compute_gate_on_attention=true`, `enable_fused_mc2=0`, static EP, BF16 activations; bundled 950 Mega ops required | Host unit tests only on vLLM 0.34.0; A5 build, accuracy and E2E qualification remain pending. See [CAM async Mega guide](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md). |

Async CAM supports DeepSeek-V4 with static EP, PP=PCP=DCP=1, Attention-local
SP, and Attention `enable_shared_expert_dp=true` with EP and TP > 1.
DeepSeek-V2/V2-Lite and standard DeepSeek-V3.2 are unsupported by Async CAM;
finegrained TP and native MTP/draft paths other than DeepSeek-V4 DSpark are
excluded. DSpark supports eager or native decode graphs on Attention and
layered FFN FULL, without DBO; see
[MRV2 deployment](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#modelrunnerv2-deployment).

Independent Async CAM service numbering for DeepSeek-V4 is experimental.
Four-service A3 qualification on a CANN 9.3.0.P257 host with the W4A8 MTP
checkpoint, TP1, eager execution, no speculative decoding: token-identical
output versus native global DP numbering from both Attention entries,
byte-identical expert shard weights (every slot of every layer, full
tensor digests) with the EP weight filter on and off, and negative launch
checks. That independent-numbering run did not cover DSpark, Attention TP2
or FULL.

The experimental [fixed-slot recovery protocol](configuration.md#fixed-slot-recovery)
preserves healthy workers, native groups and weights. On A3 DeepSeek-V4-Flash
ModelSlim W4A8, AsyncPush targets Attention TP1/TP2 eager or decode graphs;
FFN independently targets eager or FULL at TP1 with EP. MegaPull recovery
targets synchronous eager Attention TP1 or plain TP2 with FFN TP1.
Separate experimental AsyncPush graph profiles
admit TP4 W4A8 and TP1/TP2 W8A8 without advanced Attention features.
The launcher can defer the pause while the old group can serve. The final
switch can abort requests. Resizing and expert redistribution are unsupported.

**Fixed-slot recovery on A3.** These HTTP-driven tests used individual
test builds. They do not establish Motor integration, a production success
rate or coverage of every combination admitted by the configuration:

- AsyncPush W4A8 eager: TP1 passed six service scenarios (`9013288`,
  probes `4bd930e` and `707e630`). The shared Worker channel on `dd3cedb`
  passed a TP1 regression, four TP2 switches including plan rejection
  and retry, and one expected isolation (probes through `a002b6c`).
  Online preparation can still briefly stall inference during communicator
  acquisition. Admission pause excludes that time.
- AsyncPush graphs: `17947cfc` with `4237420a` probes passed five W4A8
  switches with independent or dual graphs and one expected recapture
  isolation. This does not qualify graceful FULL FFN shutdown.
- On `92548986` (probes through `be38dedc`), online rotations covered
  TP4 W4A8, TP2 W8A8 and local DP2/TP2 FlashComm1/SP. A1 replacements
  covered TP1 DBO, TP2 async scheduling and TP2 DBO with async scheduling.
  All six used FULL FFN. Online W8A8 graph recovery requires TP2.
- MegaPull W4A8 TP1 eager: `cb459891` passed rotation and immediate F1
  replacement but both FFNs reported 507015 on idle A1 loss (`2d175f60`).
  With FFN-local inputs (`54521692`, probes `d031bfb1`), healthy rotation,
  idle A1 loss and A1 loss after publication before FFN selection passed
  synthetic checks with exact BF16 results. A service run replaced A1
  online and then F1 with immediate pause. A0 completed 206 short requests
  during preparation and paused admission for 8.225 s on A1 replacement.
  Neither this run nor the operator checks establish safe result writeback
  to a lost peer or exclude address reuse races.
- DSpark W4A8: four synchronous profiles passed seven changes. With the
  three-layer draft checkpoint, TP1 eager AsyncPush and MegaPull each
  replaced A1 then F1 (`f399f6cf`). The original AsyncPush TP1 target-only
  graph run served after plan rejection but failed on recapture: both
  workers reused a retired pool ID.
- With the fresh-pool fix (`7bc183f5`, probes `4ad3728b` on the same image),
  TP1 target graphs with eager draft and FFN survived rejection and rotated.
  TP2 target and draft graphs with FULL FFN replaced A1 then F1. All 42
  post-switch completions matched the original TP1 graph baseline. Each
  surviving A0 worker shared one pool across target and draft and changed
  pools twice. The two snapshots showed no accumulation, not a long-term
  leak test. A separate non-DSpark TP2 dual-graph A1 replacement matched
  all 14 baseline completions.
- MegaPull W4A8 TP2 eager without speculation (`c937171e`, image
  `8c278f45`): a separate service run launched by `f399f6cf` passed
  healthy rotation, online A1 replacement and immediate F1 replacement
  with skewed TP cancellation. All three preserved surviving native groups
  and matched the baseline. This does not cover MegaPull TP2 with DSpark.

**Known MegaPull loss boundary.** The TP2 operator baseline, loaded rotation
and partial publication passed. When both A1 shards committed and the
entire service exited before FFN selection resumed, both FFNs reported
507015 before a new group was built. The service run did not reproduce
or resolve this failure. Both TP widths still write results and completion
flags to the Attention window. Remote writeback is a suspected cause;
the failing instruction was not identified. Do not assume arbitrary
in-flight Attention loss is safe.

Historical A3 evidence covers TP1 eager Push (`8fb1914`, `bfdcf55`), Pull
(`7514a33`), experimental pairs (`0afed8b`), and TP2 eager Push (`a3e1a69`,
`1d5f32b`). Graph tests at `c5ec4be` included two unexplained TP2 A0
replacement failures (507011 and 507899). Isolation checks at `489900b`
and subsequent successful replacements on that build with `746fa9b` scripts
do not establish a fix. The reorganized build `484ede8` passed six positive
changes and one missing-FFN isolation check with matching role modes.
Build `cc7e730` passed seven replacements with independent execution modes
and shared replacement deadlines (74 matching completions).

Build `e09756b` passed 14 A3 replacements (158 matching completions),
including eager DBO, Attention-local FlashComm1/SP, async scheduling and
DBO with async scheduling. The async runs showed multiple requests in
one outstanding batch, not multiple concurrent batches. The DSpark run
on that build stopped early: the single-layer MTP checkpoint lacked the required
draft weights and configuration, so no fault was injected.

Separate AsyncPush graph runs passed streaming F1 replacement with
W4A8 TP4/EP4 (`aa93d3b`) and W8A8 TP2/EP8 (`b2898ca`), each with seven
matching completions. These runs did not cover W8A8 TP1 or TP4 with W8A8.
The
[service tests](../tests/e2e/README.md#async-cam-service-recovery-local-a3)
compare model outputs; they do not establish remote-write completion on peer loss.

Current `vLLM 0.34.0` validation records (see [installation](installation.md)
for exact stack pins):

- **CUDA**: single-node H20-3e 300-sample GSM8K runs covering V4 Flash AFD
  eager/graph DBO and five DeepEP M2N scenarios each for DeepSeek-V2-Lite and
  Qwen3-30B-A3B, plus carried-forward V2-Lite, Qwen3, Qwen3.6, and V4 Flash
  gates ([0.34 GPU upgrade record](https://github.com/vllm-project/afd-plugin/pull/617)).
- **Ascend A3**: V2-Lite Graph + DBO (2A1F/2A2F), DeepSeek-V4-Flash W4A8
  cross-pod and interleaved Async CAM layouts, and a DSpark PD Graph run
  ([0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651);
  full NPU E2E/accuracy qualification tracked in
  [RFC #613](https://github.com/vllm-project/afd-plugin/issues/613)).

## Validation limits

- GPU accuracy evidence covers selected first-300 GSM8K comparisons, not
  full-dataset accuracy, numerical equivalence, or performance improvement.
- DeepSeek-V2-Lite TP2 Graph + DBO and DP2 eager DBO can require force
  killing during shutdown; inference success does not imply graceful exit.
- On H20, native V4 DBO controls on vLLM 0.34 failed during warmup due to an
  unaligned positions tensor in the CUDA CuTeDSL compressor; passing native V4
  controls use eager and Graph without DBO.
- Synchronous DSV4 profiles remain smoke-only, with known incorrect A5
  concurrent answers; see their
  [E2E limits](../tests/e2e/README.md#dsv4-flash-sync-camp2p-concurrent-requests-local-4-8-or-16-npus).
- GPU/NPU rank topology and connector resource rules are owned by
  [connector contracts](design/module/connector_contracts.md). No canonical
  CUDA container image is recorded.
