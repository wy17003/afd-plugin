---
title: Execution platforms
kind: module
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
  - "@francisleely"
  - "@ronenkat"
primary_code_paths:
  - "afd_plugin/compat/profiler.py"
  - "afd_plugin/compat/npu/forward_context.py"
  - "afd_plugin/compat/npu/ops.py"
  - "afd_plugin/compat/npu/profiler.py"
  - "afd_plugin/execution_plan.py"
  - "afd_plugin/v1/worker/cuda_graph.py"
  - "afd_plugin/v1/worker/dbo.py"
  - "afd_plugin/v1/worker/npu/mla_graph.py"
  - "afd_plugin/v1/worker/npu/recovery.py"
  - "afd_plugin/v1/worker/npu/recovery_streams.py"
  - "afd_plugin/v1/worker/npu/ubatch_runner.py"
  - "csrc/**"
  - "setup.py"
  - "MANIFEST.in"
related_code_paths:
  - "afd_plugin/v1/worker/{attention_metadata,attention_model_runner_v2,ffn_model_runner}.py"
  - "afd_plugin/v1/worker/npu/{attention_model_runner_v2,ffn_model_runner,async_ffn_model_runner}.py"
  - "afd_plugin/connectors/{gpu,npu}/**"
depends_on:
  - "plugin_boundary.md"
validation_paths:
  - "tests/npu/check_pull_layout.cpp"
  - "tests/unit/compat/test_profiler.py"
  - "tests/unit/compat/test_ascend_ops.py"
  - "tests/unit/compat/npu/test_profiler.py"
  - "tests/unit/package/test_ascend_build_files.py"
  - "tests/unit/package/test_afd_async_build.py"
  - "tests/unit/package/test_ascend_op_host_build.py"
  - "tests/unit/package/test_mega_activation_patch.py"
  - "tests/unit/package/test_mega_build_files.py"
  - "tests/unit/v1/worker/test_cuda_graph.py"
  - "tests/unit/v1/worker/test_dbo.py"
  - "tests/unit/v1/worker/test_model_runner_v2.py"
  - "tests/unit/v1/worker/test_npu_mla_graph.py"
  - "tests/unit/v1/worker/npu/test_recovery.py"
  - "tests/unit/v1/worker/npu/test_recovery_streams.py"
  - "tests/unit/v1/worker/test_npu_runtime.py"
  - "tests/unit/v1/worker/test_npu_model_runner_v2.py"
  - "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py"
  - "tests/npu/**"
  - "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py"
  - "tests/e2e/models/deepseek_v4_flash/test_gpu.py"
  - "tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py"
upstream_refs:
  - "GPU: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "NPU target: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "vLLM vllm.compilation and vllm.v1.worker.gpu V2 graph/ubatching APIs"
  - "vLLM-Ascend ACL graph, forward-context, and ModelRunnerV2 APIs in the tested environment"
  - "PyTorch CUDA, torch_npu, CMake, and Ascend CANN build interfaces used by the repository"
verified_platform_refs:
  - "CUDA eager, graph, DBO, and ModelRunnerV2 E2E paths; see runtime matrix for tested scope"
  - "Ascend E2E environment recorded in the installation and NPU guides"
related_issues:
  - "#86"
  - "#129"
last_reviewed: 2026-11-09
---

# Execution platforms

## Purpose and boundary

This document is the primary design for CUDA and NPU mechanisms: runtime
class strategy, device graphs, native DBO/ubatching, streams, forward-context
adaptation, profilers, native operators, and packaging. User-facing execution
limits and validation evidence live in the [support reference](../../support.md).
[Attention](attention_runtime.md) and [FFN](ffn_runtime.md) retain role
lifecycle orchestration; [connector contracts](connector_contracts.md) retain
transport and topology semantics.

## NPU worker recovery

The [worker control channel](plugin_boundary.md#engine-recovery-control)
binds a separate [recovery state](../../../afd_plugin/v1/worker/npu/recovery.py)
to each explicitly enabled Async CAM worker before serving. Binding checks the
local DP rank, session and connector capabilities, and direct device launch.
The [Async CAM connector](connector_contracts.md#cam-session-recovery) implements
the host contract. The [native Push receivers](../npu/cam_async_routed_ops.md#push-receive-cancellation)
check cancellation after an unsuccessful scan. All vector cores reach the
same barrier even when some skip their rows. The
[stream adapter](../../../afd_plugin/v1/worker/npu/recovery_streams.py)
requires `torch_npu.npu.get_task_queue_enable()` to return zero. An enabled
host queue could post old operations after a stream abort. Recovery leaves
this setting unchanged.

The worker calls `session.stop_submitting()` before
acknowledging acceptance. It rechecks the deadline before cancellation. A delayed control thread
cannot issue a late copy or report preparation after expiry.
The session's `issue_cancel_copy()` starts an
asynchronous write and returns its dedicated stream.

On plain synchronous eager TP1, Prepare also fences model execution, aborts each distinct busy or
unconfirmed execution stream except the cancellation stream and finishes
inline. Attention using graphs, TP, DBO, asynchronous scheduling or DSpark
uses ordered finish. Prepare leaves already broadcast
model work runnable, even when cancellation fails locally. It never aborts
execution or HCCL streams. Only the ordered `finish_afd_execution` RPC
fences the Worker. DBO threads join in the native forward; a pending receive
after this fence fails preparation. No control thread issues a compensating collective.

Graph workers never abort streams. FFN fences each replay, drains the admitted
prefix of its batch and joins the receiver before reporting preparation.
A graph-capable Attention step follows the ordered path even on native eager
fallback. The worker supplies a local graph release callback inside rebuild;
the connector invokes it after window validation and before candidate publication.
When either role uses graphs, a new-session watcher on both roles can
cancel blocked CAM waits on shared failure or timeout;
it never releases resources. It exits before successful admission.
Replacement Attention reports profile, KV allocation and compilation failures
to the joined session even before the Sentinel binds. At final graph admission
the Worker rechecks the session, command, generation, receiver and deadline
under the same local lock used to record receiver failures. Only then can the
connector admit normal close or another rebuild and the Worker return success.
This is a local commit, not an atomic cluster-wide transition.

Both paths wait for producers to leave, require
`session.wait_submissions_stopped(deadline)` to return true and recheck
direct launch. After [Attention output waits](attention_runtime.md#failure-and-cleanup-behavior)
or the [FFN receiver](ffn_runtime.md#failure-propagation-and-shutdown) exit,
the worker synchronizes its device once. Preparation remains invalid until
the original deadline, command, generation and session have been checked
again. Blocking operations run outside the per-worker condition.

On eligible eager Push (Attention TP1 uni or TP2 mp, FFN TP1 uni),
the Worker owns one candidate Future separate
from the execution fence. Preparation can precede or follow cancellation.
Only after local execution and device synchronization may the worker discard
unpaired cancelled eager records. Ordered paths still reject unpaired receives.
A rebuild consumes preparation before calling `activate_online_session`
for a matching candidate or `rebuild_session` on ineligible paths. Success requires
a distinct session and explicit confirmation of old-group retirement.
After rebinding the runner, `verify_session(change_id, deadline)` confirms
traffic on the new group. A replacement performs only verification. A
failed round keeps its command and failure stage, preventing another
attempt to retire the same resources. The
[worker tests](../../../tests/unit/v1/worker/npu/test_recovery.py) and
[stream tests](../../../tests/unit/v1/worker/npu/test_recovery_streams.py)
cover host ordering, races and error handling. Stream cancellation,
transport safety and device reuse still need hardware validation.

## Ownership and dependency direction

Platform mechanisms consume the common plugin boundary and upstream device
runtimes. They may be used by role, connector, and model modules but must not
introduce a CUDA-to-Ascend or Ascend-to-CUDA inheritance dependency.

## Runtime class strategy

CUDA and Ascend workers/Attention runners extend their matching native
runtime. FFN runners independently own connector-driven execution:

| Role | CUDA | Ascend |
| --- | --- | --- |
| Attention worker | `AFDAttentionWorker(Worker)` | `AFDNPUAttentionWorker(NPUWorker)` |
| Attention runner V2 | `AFDAttentionModelRunnerV2(GPUModelRunnerV2)` | `AFDNPUAttentionModelRunnerV2(NPUModelRunnerV2)` |
| FFN worker | `AFDFFNWorker(Worker)` | `AFDNPUFFNWorker(NPUWorker)` |
| FFN runner | Independent `GPUFFNModelRunner` or `GPUFFNRoutedExpertsModelRunner` | Independent `AFDNPUFFNModelRunner` (CAMP2P), `AsyncNPUFFNModelRunner` (Async CAM), or `MegaNPUFFNModelRunner` (A5 Async Mega) |

The NPU classes do not inherit CUDA AFD classes. Shared behavior is carried
by configuration, connector payloads, forward-context metadata, graph-policy
helpers, and small role helpers. This keeps CUDA Graph assumptions out of ACL
Graph classes and keeps vLLM-Ascend lifecycle behavior visible through its own
upstream types.

Runtime modules import their real device dependencies. CPU safety applies to
the top-level package, common configuration/validation, version checks, and
the graph policy helper; importing a CUDA or Ascend runtime module requires
the corresponding runtime stack.

## Backend execution session

Worker admission and validation placement follow
[plugin boundary](plugin_boundary.md#adding-or-moving-a-check); CUDA FFN
receives its resolved `AFDCUDAGraphPolicy` from the Worker factory instead of
recomputing it.

Connectors expose `attention_step()` and a backend-owned `FFNExecutionSession`.
The Async FFN runner and worker use its service predicate, first-step hook,
completion hook, drain callback, receiver completion and pre-release validation;
they do not inspect Pull state. Push uses the no-op default session. Pull owns
idle enablement, sticky status checks and the `quiet â†’ drain â†’ stopped` handshake
in `connectors/npu/async_cam_runtime/async_cam_session.py`. Shutdown validates the
session before releasing graph, profiler, model or communication resources;
failures retain those resources. Attention batches the same device-status fence
at step exit.
Generic graph startup negotiation remains backend-owned and is imported without
loading torch, vLLM or NPU modules through the connector package namespaces.

## Platform mechanism map

| Mechanism | CUDA owner | NPU owner |
| --- | --- | --- |
| Worker/device lifecycle | vLLM `Worker` plus AFD role worker | vLLM-Ascend `NPUWorker` plus AFD role worker |
| Attention execution | native V2 `GPUModelRunner` extension | native V2 `NPUModelRunner` extension |
| FFN execution | independent connector-driven runner | independent synchronous/Async connector-driven runners |
| Graph policy/keying | `v1/worker/cuda_graph.py` | shared policy/keying plus ACL/NPUGraph integration |
| Native ubatching | native `UBatchRunner` with scoped AFD metadata preparation | `NPUUBatchRunner` adapting native child inputs, contexts and streams |
| Profiling | `compat/profiler.py` | `compat/npu/profiler.py` |
| Native operators | PyTorch/vLLM CUDA runtime (NCCL P2P), `afdEP-comm` + bundled DeepGEMM (DeepEP M2N), and opt-in `_C_gpu_async` NVSHMEM transport | plugin CANN A2E/E2A, 910C routed-only async CAM and layered GMM, and A5 async Mega ops |
| Build/packaging | opt-in `_C_gpu_async` CUDA extension (`csrc/gpu/**`, off by default; see `csrc/gpu/README.md`) | `setup.py`, `csrc/npu/**`, packaged `_cann_ops_custom` vendor tree |

```mermaid
flowchart TB
    COMMON["Shared plugin boundary and contracts"]
    COMMON --> CUDA["CUDA role workers"]
    COMMON --> NPU["Ascend role workers"]
    CUDA --> GPU_RUNNERS["GPUModelRunner extension / minimal FFN runner"]
    CUDA --> CUDA_GRAPH["CUDA Graph and native UBatchRunner"]
    CUDA --> NCCL["NCCL P2P transport"]
    NPU --> NPU_RUNNERS["Native Attention V2 / independent FFN runners"]
    NPU --> ACL["ACL/NPUGraph and native UBatchRunner"]
    NPU --> CANN["Plugin CANN A2E/E2A and async CAM operators"]
    CUDA_GRAPH --> DEVICE["Device execution"]
    GPU_RUNNERS --> DEVICE
    NCCL --> DEVICE
    ACL --> DEVICE
    NPU_RUNNERS --> DEVICE
    CANN --> DEVICE
```

## CUDA mechanisms

### Worker and device setup

Both CUDA workers validate the AFD configuration and select the role's model
before delegating device and distributed setup to native `Worker.init_device()`.
Their `_make_model_runner()` overrides construct `AFDAttentionModelRunnerV2`
or the connector-driven FFN runner (`GPUFFNModelRunner` for P2P,
`GPUFFNRoutedExpertsModelRunner` for DeepEP M2N). Both roles require
ModelRunnerV2. Attention retains upstream request, KV-cache, sampling, and
output ownership.

### CUDA Graph policy

`validate_cuda_graph_mode()` resolves the shared AFD policy without importing
torch or vLLM at module import time. Current behavior is:

- `enforce_eager=true` disables graph execution;
- when graph execution is enabled, only vLLM `FULL_DECODE_ONLY` is accepted;
- Attention may use the upstream full-decode graph path;
- FFN owns a graph cache keyed by stage-indexed token-count metadata;
- native ubatching with graphs is accepted only for exactly two ubatches;
- other graph modes fail before runtime execution.

Attention treats DP metadata transfer as a control-plane side effect. For a
single-stage capture it sends the padded capture shape before entering formal
CUDA Graph capture. For an ubatched capture, the native `UBatchRunner`
preparation hook attaches AFD metadata to the exact stage slices and sends
their layout before the graph body.

CUDA ModelRunnerV2 supports exactly two native microbatches at Attention
DP1 or DP > 1 and reuses the native full-graph manager. Its Attention wrapper observes
each capture descriptor at input preparation and publishes warmup/capture
control outside the graph. Two-stage preparation installs metadata on both
children and sends the complete layout before eager execution or graph replay.
Single-stage full replay bypasses context creation, so an instance-scoped
`run_fullgraph` hook publishes its padded shape; two-stage replay reuses the
already-published layout. Temporary symbols and state are restored in `finally`.

FFN uses the Attention payload's warmup/capture flags. It creates a shared
CUDA graph memory pool, uses `connector.control_plane` to update the owning
connector state before `torch.cuda.graph(...)`, captures only
model/data-plane work, and stores the graph by `make_ffn_graph_key()`. A
future payload replays only when `is_graph_replaying=true` and its key matches;
otherwise FFN executes eagerly.

### CUDA native ubatching

Native `UBatchRunner` owns input slicing, stage contexts, execution threads,
streams, capture/replay, and output merge. AFD attaches stage-local metadata
and publishes the complete stage layout before native execution. Padded token
sizes drive graph coordination while unpadded lengths retain transfer semantics.
Scoped factory and dispatch adapters enable the native path at Attention DP1
as well as DP > 1. AFD accepts exactly two native ubatches.

Qwen3.5/3.6 GDN DBO is unsupported; native hybrid/multimodal DBO validation
applies. Qwen3 MoE DBO remains supported. See the [runtime matrix](../../support.md#tested-runtime-matrix)
for tested configurations and known DeepSeek-V2-Lite DBO shutdown failures.

### CUDA profiling

Attention and FFN runners create separate optional `torch.profiler` instances.
They are controlled by `AFD_GPU_ATTENTION_PROFILER_*` and
`AFD_GPU_FFN_PROFILER_*` environment prefixes. Each runner advances its
profiler on execution and stops it during shutdown. `VLLM_TORCH_PROFILER_DIR`
is a fallback trace directory.

## NPU mechanisms

### NPU worker and runtime setup

NPU workers apply AFD-scoped vLLM-Ascend compatibility patches before
upstream construction. During device initialization they:

1. validate the selected Worker/role wiring and, on Attention, normalize
   Async CAM DBO;
2. apply the non-sequence-parallel all2all backend correction when needed;
3. admit the common MRV2/topology/execution contract, then additional features;
4. select the target AFD model config and configure DSpark draft/transport
   dimensions, updating both Worker and `VllmConfig` model references;
5. call `NPUWorker._init_device()` and complete device-dependent FLA registration;
6. for Async CAM, admit transport operators on both roles and A3/910C on FFN;
7. initialize workspace and construct the Attention or connector-driven FFN Runner.

Config-based errors precede native device initialization; capability failures
precede workspace and weight loading. Later compute-operator/workspace failures
are still published through the existing FFN startup plan. Connector
initialization does not repeat the transport-op loader before Store publication.

The all-to-all correction selects `flashinfer_all2allv` when sequence
parallelism is disabled. Automatic worker selection receives the matching
upstream default-worker rewrite during config normalization; the worker-side
correction remains as a fallback for legacy explicit-worker launches.

### NPU forward context

Attention extends the upstream vLLM-Ascend forward flow and installs AFD data
in `ForwardContext.additional_kwargs`. FFN uses
`ascend_forward_context()` to create the minimal upstream context needed for
connector-driven MoE compute, including token counts and ACL graph runtime
mode when applicable.

`ascend_forward_context()` uses native
`set_forward_context()` plus vLLM-Ascend's MRV2 profile override. This places
Ascend-specific state, `model_instance`, and AFD metadata in
`additional_kwargs`, matching the proxy layout read by the V2 runtime.

For native ubatching, `create_ascend_forward_context()` creates one context per
stage with stage attention/DP metadata, batch descriptor, and graph mode.
Sequence-parallel intermediate tensors and DP token counts are sliced or
reassembled to match the upstream Ascend layout.

### NPU native ubatching and DBO

`NPUUBatchRunner` extends native MRV2 `UBatchRunner`. Native code owns child
slicing, threads, handoff, capture/replay and output merge. AFD supplies Ascend
child metadata builders, NPU stream/context scopes, model-specific transport
coordinates, and stage-local graph metadata. Native vLLM merges nested
auxiliary outputs.

`v1/worker/dbo.py` registers the model-side yield operation and dispatches to
the platform DBO implementation. Eager Async Attention uses native DBO at every
DP size, including DP1:
MRV2 reuses `NPUUBatchRunner` child preparation and output merge. Async children
are created with `dp_metadata=None` and establish local DP coordination scopes in their
threads. Before the next dispatch, a peer raw receive reclaims CAM's single
physical window; layout restoration, collectives and shared output stay with
the owner. DP1 has scoped factory/threshold adapters for upstream's DP1 early
returns. Native slicing owns request/token boundaries and distinguishes real
tokens from padding. FlashComm1
is Attention-local; without it, the CAM boundary shards replicated Attention
tokens and restores the FFN result with TP all-gather.

`NPUUBatchRunner` creates independent Ascend metadata builders per child and
keeps stable stage-owned block tables and RoPE buffers for graph capture and
replay. Stage block tables match the native KV cache group capacities.
Its scoped input adapter applies native request truncation to
Ascend's exact CPU sequence lengths as well as the native upper bounds. Native
NPU contexts update both the NPU stream and vLLM's thread-local stream cache.
A failed child aborts the bounded startup barrier and wakes its peer; a failed
CAM transfer still requires restarting the A/F group. These host-side wakeups
cannot cancel a kernel already polling a device communication window.

Synchronous MRV2 CAMP2P applies group-wise token padding before eager input
preparation, including graph fallback. Padding follows strided FFN receiver
groups and also keeps Attention TP peers aligned.

### ACL Graph and NPU Graph

NPU Attention follows the upstream ACL graph dispatcher while adding AFD
metadata and, for synchronous CAMP2P, control-plane coordination. Native MRV2
owns single/two-stage graph descriptors, warmup/capture, persistent outputs and
replay. Synchronous CAMP2P publishes one matching FFN control
payload before each warmup, capture or live replay; Async CAM stages local
AFD metadata without sending DP control messages.

For MLA DBO full graphs, AFD passes the active Ascend `UpdatableGraph` to
both capture threads and tags each native task provider with its stage ID.
On replay the provider resolves the current metadata for its own stage.
Ascend owns the task events, workspace and update order.

With synchronous CAMP2P, the NPU V2 runner supports eager, `FULL`, and
`FULL_DECODE_ONLY`; Async CAM additionally admits DSV4 target native
`FULL` or `FULL_DECODE_ONLY`, with native mode resolution and no DBO. DSpark
draft may be eager or native Graph. Attention-local FlashComm1/SP and native PD
can remain enabled. Device qualification uses compilation mode 0.
Synchronous CAMP2P publishes descriptor-matched warmup/capture control outside
formal graph capture. Async CAM has no control plane and only stages local
AFD metadata. Both install an instance-scoped pre-replay hook because native
full replay creates no `ForwardContext`. Native `NPUUBatchRunner` owns
preparation, execution and merge for eager and graph DBO. Plain MLA graph DBO
requires `FULL_DECODE_ONLY`; SFA/DSA
accepted modes still require model-specific qualification.
Each child carries its actual stage ID for the opaque CAMP2P HCCL
group lookup. Async CAM enables eager native DBO at DP1; it has no separate
MoE stage pipeline. Async FFN FULL accepts eager Attention DBO; FFN stays
outside Attention's native DBO thread schedule.

The synchronous FFN runner owns a separate ACL graph cache keyed by stage token
counts and A/F topology. Warmup runs the eager FFN path. Formal capture updates
connector state through `connector.control_plane` before entering `torch.npu.graph(...)`,
so replay contains only model and data-plane operations. Replay additionally requires the control payload's
`is_graph_replaying=true`; an unknown key or eager payload executes eagerly.
Async CAM has no control plane and uses the separate complete-transaction
graph described in the [Async FFN runtime guide](../npu/async_ffn_runtime.md).

### Ascend native operators and packaging

`CAMP2pAFDConnector` uses plugin-owned A2E/E2A CANN operators. `setup.py`
builds the Ascend extension by default when `torch_npu`, Ascend environment
variables, or the default toolkit path identifies an Ascend environment.
`AFD_BUILD_ASCEND_OPS` explicitly enables or disables that selection, and
`AFD_SKIP_ACLNN_BUILD=1` skips the preceding ACLNN vendor build when the
artifacts already exist.

The build performs the CANN vendor build under `csrc/npu`, builds the PyTorch
CMake extension, and packages `_cann_ops_custom`. Loading remains lazy:
`ensure_cam_p2p_ops_available()` updates the vendor/library environment, imports
`afd_plugin._C_ascend`, and verifies `torch.ops.afd_ascend.a2e/e2a` only when
the connector initializes. The package can therefore be imported without the
NPU extension, but the CAMP2P data path cannot run without it.

On 910C, `CAMAsyncAFDConnector` uses the compact routed-only AFD dispatcher.
On 950, the connector uses the four AFD_ASYNC registered-buffer operators bundled
in the plugin and a paired DeepEP transaction scheduler. Attention owns shared
experts and FFN owns routed experts. [910C protocol](../npu/cam_async_routed_ops.md) Â·
[950 integration](../npu/ascend950_afd_async_registered.md).

For Async CAM `HCCL_BUFFSIZE` and `hccl_buffer_size` window alignment, see
[communication window configuration](../npu/cam_async_routed_ops.md#communication-window-configuration).

### Device-selected grouped matmul on Ascend 950

The optional layered MX kernels reuse the layered Torch names from 910C.
For 950, set `AFD_CANN_MX_SRC` to the ops-transformer AscendC source root from
CANN 9.2 when building both the vendor and the wheel. The supported compiler
and runtime for this combination are CANN 9.3. Both grouped matmul device
trees and the common headers are pinned by relative name and SHA-256 in
`afd_adapt_cann_layered_mx.py`. Review the tiling ABI and requalify the
numerical and graph tests before accepting a new source revision.

For a prebuilt OPP (`AFD_SKIP_ACLNN_BUILD=1`), CMake checks the packaged
operator library for both layered launch and workspace symbol pairs. An
ordinary 950 build leaves `AFD_CANN_MX_SRC` unset and uses an ordinary
vendor. A partial pair or a mismatch stops configuration before linking.
The 910C build path is unchanged.

### NPU profiling

Attention and FFN use independent optional `torch_npu.profiler` instances,
controlled by `AFD_NPU_ATTENTION_PROFILER_*` and
`AFD_NPU_FFN_PROFILER_*`. The helper configures CPU/NPU activities, Level 2
experimental output, role-specific defaults, optional stacks/modules, and a
TensorBoard trace handler. Runners step the profiler on execution and stop it
during shutdown.

## Failure and cleanup boundaries

Unsupported graph, ubatch, async, gate, or quantization combinations fail in
configuration/worker/runner initialization. Missing native operators fail at
connector initialization rather than package import. Device graph caches and
profilers are runner-owned; process groups and communication handles are
connector-owned; workspace/device teardown remains upstream-owned after the
AFD role releases its resources.

## Candidate invariants

The following RFC candidate is non-normative while this document is draft:

- `PLAT-INV-001`: CUDA and Ascend AFD classes do not inherit from each other;
  platform extensions use matching upstream classes, while
  `GPUFFNModelRunner` remains a plugin-owned minimal runner.

No cross-connector graph invariant is recorded until evidence is verified on
both platforms.

## Upstream relationship and validation requirements

CUDA behavior is developed against the pinned vLLM release. The recorded
Ascend source snapshot and environment are compatibility evidence, not a
released package/tag pin. Build,
graph, profiler, and native-op changes require the matching unit and hardware
E2E paths listed above.

## Limitations and open issues

The canonical CUDA/Ascend versus GPU/NPU terminology remains unresolved.
This document uses CUDA/Ascend for backend
mechanisms and preserves GPU/NPU where it appears in public names, environment
variables, or test markers. See
[#129](https://github.com/vllm-project/afd-plugin/issues/129).
