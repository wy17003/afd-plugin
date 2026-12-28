# AFD configuration

Pass settings through vLLM `--additional-config` under the `afd` key. Omit
`afd` to disable the plugin. When `--worker-cls` is omitted, AFD selects the
Attention or FFN worker for CUDA or standard Ascend NPU. Explicit worker paths
are accepted for compatibility, but are not stable launch interfaces.

Both roles require `VLLM_USE_V2_MODEL_RUNNER=1`. Attention uses native
ModelRunnerV2; FFN is connector-driven. Send requests only to the Attention API.

## Common fields

```json
{
  "afd": {
    "role": "attention",
    "connector": "P2pNcclAFDConnector",
    "async_dp": false,
    "host": "127.0.0.1",
    "port": 1239,
    "afd_process_group_timeout_s": 120,
    "num_attention_ranks": 2,
    "num_ffn_ranks": 1,
    "compute_gate_on_attention": false,
    "connector_extra_config": {}
  }
}
```

| Field | Default | Meaning and constraint |
| --- | --- | --- |
| `role` | `attention` | `attention` or `ffn`. |
| `connector` | `P2pNcclAFDConnector` | One of the five connectors linked below. |
| `ffn_compute_backend` | `native` | `native` includes compact AsyncPush and MegaPull. `mega_ffn` selects the separate [registered CAM service](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#cam-version-and-split-pada-persistent-service). |
| `mega_ffn_execution_mode` | `persistent` | The only accepted MegaFFN execution mode. |
| `async_dp` | `false` | Must be `true` for CAM async and CAM async Mega, and `false` for synchronous connectors. |
| `host` | `127.0.0.1` | Shared, reachable rendezvous host; placement depends on the connector. |
| `port` | `1239` | Rendezvous port in `1..65535`, separate from the HTTP service ports. |
| `afd_process_group_timeout_s` | `120` | Positive rendezvous timeout in seconds; also bounds the NPU native DBO startup barrier, not device-kernel execution. |
| `num_attention_ranks` | `1` | Positive total Attention worker count, including DP/TP ranks. |
| `num_ffn_ranks` | `1` | Positive total FFN worker count, including DP/TP ranks. |
| `dp_rank_offset` | omitted | Async CAM Attention only. Nonnegative integer, measured in DP replicas. |
| `ep_rank_offset` | omitted | Async CAM FFN only. Nonnegative integer, measured in EP shards. |
| `change_id` | omitted | UUID string supplied at replacement startup only. Requires an independently numbered Async CAM service and the [recovery endpoint](#fixed-slot-recovery). |
| `control_timeout_s` | `30` | Positive integer seconds for one local recovery round, including command delivery, preparation, rebuild and verification. Retries do not reset it. |
| `compute_gate_on_attention` | `false` | Gate placement; allowed values depend on the connector and model. |
| `connector_extra_config` | `{}` | Connector-specific mapping; unknown keys fail in the selected connector parser. |

The example describes Attention in a 2A1F deployment. Set `role` to `ffn` on
FFN; all ranks must agree on rendezvous and topology. Role rank is derived at
runtime and is not a configuration field. Increase the rendezvous timeout when
model loading or rank placement delays group initialization.

Independent numbering is specific to DeepSeek-V4 on A3 with compact Async
CAM and the native FFN compute backend. Registered buffers, CAM V2 PA/DA
placement and Persistent MegaFFN retain their own global numbering.
For independent Async CAM services, an explicit offset (including zero) selects
native DP ranks starting at zero and requires resolved local DP size to equal
DP size. The launcher partitions each global role across services exactly
once. The routed expert count must divide by `num_ffn_ranks`; workers reject
indivisible counts at admission. For PCP=1, Attention uses
`(dp_rank_offset + dp_rank) * tp_size + tp_rank` and FFN uses
`ep_rank_offset + native_ep_rank`. Each service checks that its whole interval
fits. On compact CAM, omitting offsets uses native global DP numbering and requires the role
count to equal DP × TP. See the
[four-service example](../recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash/README.md#independently-numbered-services).

## Fixed-slot recovery

The control API is experimental and off by default. When enabled,
`AFDTopologyManager` probes every local EngineCore at startup. An
unsupported Worker or failed probe stops the launch.
The [native receive path](design/npu/cam_async_routed_ops.md#push-receive-cancellation)
requires matching rebuilt bindings and kernels. See the
[tested scope](support.md#tested-runtime-matrix) for A3 evidence.
Keep `change_id` unset for normal cold starts.

vLLM loads the endpoints only when its plugin allowlist explicitly includes
`afd_recovery` (for example, `VLLM_PLUGINS=ascend,afd,afd_recovery`). They use the
existing service HTTP port. The intended deployment uses `--api-server-count 1`,
one or two Attention and two FFN services, with native vLLM fault
tolerance disabled. TP1 supports local `uni` or
`mp` executors. FFN remains TP1 with EP.

For experimental multi-TP Attention use AsyncPush, a complete local TP
domain per EngineCore and `--distributed-executor-backend mp`.
Disable PP, CP and KV transfer.
Set `connector_extra_config.attn_ranks_per_dp` to the Attention TP width on
both roles. The Attention offset counts DP replicas, not devices:
`CAM rank = (dp_rank_offset + local DP rank) × TP + TP rank`.
Keep offsets, widths and global role totals fixed on restart.
The launcher owns membership, validates full rank coverage and serializes rounds.

For experimental A3 DeepSeek-V4-Flash ModelSlim W4A8 advanced or graph recovery,
use AsyncPush with `dynamicQuant=1`, A TP1 or TP2 and F TP1 with EP.
Two additional experimental graph profiles use synchronous Attention without
DBO, SP or draft decoding: TP4 with W4A8, or TP1/TP2 with W8A8. All loaded
FFN ranks must agree on the expert precision. Keep the checkpoint unchanged
on replacement.
Choose execution independently per role. Use `--enforce-eager` or compilation
mode 0 with `FULL` on FFN and `FULL_DECODE_ONLY` on Attention (DSV4 also
resolves a request for `FULL` to this mode). All services of a role use the
same mode and Attention features across replacements. Disable prefix caching,
LoRA and EPLB. Reserve time for all graph buckets. Use identical rebuilt
extension and vendor packages on all participants.

- For Attention DBO use `--enable-dbo` with eager execution, two native
  microbatches and no speculative decoding. FFN may still use FULL.
- For Attention-local FlashComm1 enable `enable_flashcomm1` in the Ascend
  additional config, TP2, local DP greater than one, EP and
  `--all2all-backend allgather_reducescatter`. Separate DP1 services do not
  activate model SP. Leave FFN at TP1.
- Select `--async-scheduling` on Attention for pipelined output. Use
  `--no-async-scheduling` for the synchronous baseline and MegaPull.
- For DSpark use the same `--speculative-config` method, checkpoint and
  speculative token count on both roles. Draft TP matches local target TP.
  Set draft `enforce_eager` on FFN and on eager Attention. A graph target
  may use eager or graph draft; include a full speculative decode bucket.

For a replacement, `control_timeout_s` starts when its first local Worker
enters CAM rendezvous. Connection, warmup, capture, the frontend startup
probe and verification share the remaining time. Earlier model loading and
ordinary cold starts keep their existing startup timeouts. The single frontend
and its Workers need the same local temporary directory and user. A deadline
closes admission; it cannot preempt a blocked driver call.

Restrict access to `/afd/topology` and `/afd/changes/` to Motor at the
network or proxy boundary. The plugin does not authenticate these routes
and vLLM's inference API key does not protect them.

On independently numbered Async CAM services, opting in also selects the
[connector recovery protocol](design/module/connector_contracts.md#cam-session-recovery).
Set `ffn_mega_moe=false` for AsyncPush or `true` for MegaPull in
`connector_extra_config` on all four services. Eager Push synchronizes receives
before consuming metadata. Graph Push uses a device-side empty transaction.
Pull uses the STOP field in the session state. Use direct NPU launch (`TASK_QUEUE_ENABLE=0`) for recovery.
Each survivor needs memory for two independent HCCL windows. Use the same
recovery protocol revision on all services: every rank, including replacements,
must validate its new window before any survivor retires the old group. Before resuming
traffic, each Attention rank must complete a round trip through every FFN
rank with finite results within the recovery deadline. See the
[local E2E suite](../tests/e2e/README.md#async-cam-service-recovery-local-a3).

Identify all failed slots before submitting a round. By default stop dispatch
to the affected group immediately. If the old group can still serve, the
launcher may instead keep routing to healthy Attention services during preparation.
For one failed service or an experimental pair, confirm **all** failed process
trees have exited before reusing any slot. Allocate one fresh Store address
and one UUID for the whole round. Send `POST /afd/topology` concurrently to
each survivor with **only its own assignment**, for example:

```json
{
  "change_id": "4ff3de0f-c22f-495e-9470-432cf18bf696",
  "pause": true,
  "target": {
    "host": "a0",
    "port": 12502,
    "num_attention_ranks": 2,
    "num_ffn_ranks": 4,
    "dp_rank_offset": 0
  }
}
```

The optional top-level `pause` is a strict JSON boolean. Omission and `true`
are identical, including on retries. Use one value for all survivors:

- `true`: stop admission and cancel old work before preparing the new group.
  Use this when required experts are unavailable.
- `false`: continue serving while the new group is prepared. Only basic
  eager AsyncPush supports this option: Attention TP1 (uni) or local TP2
  (mp), with FFN TP1 (uni). No DBO, SP, async scheduling or speculation.
  Unsupported groups
  return 409. The final switch can abort requests. No commit POST is needed.

During `pending`, inference may still be available. Neither policy preserves
requests across cutover. Changing `pause` under the same UUID returns 409.
Use the same plugin revision throughout the group.

Counts are global worker totals. Include exactly one offset, even at zero:
Attention uses `dp_rank_offset` (DP replicas), FFN uses `ep_rank_offset`
(EP shards). The counts and offset must match startup. A missing or malformed
target or malformed UUID returns 400 via vLLM's request validation handler.
A valid but unknown GET UUID returns 404. Explicit `null` means removal and returns 409, as do
changes to the assignment. These rejections do not pause inference.

Start all replacements in their original slots with the same new `host`,
`port` and `change_id` in `afd`. Do not POST to them or wait for one to
become ready before starting the others. For example, if A1 and F1 fail
together, only A0 and F0 receive POST. Both new processes participate in
the same six-rank handshake in the A3 six-DIE layout. If A0 fails, its
replacement provides the new Store. With no survivor, use a cold start
without a change ID. Do not add a new failure to a pending round.
Poll all services via
`GET /afd/changes/{change_id}` as their HTTP endpoints become available.
Both routes return only `change_id` and `status` on success. POST returns
202 while pending, 200 on a terminal replay. Retry uncertain delivery with
the identical body. A conflicting UUID assignment, reused Store or competing
round returns 409. Unknown GET IDs return 404; retry transient unavailability
within the deadline. UUIDs have no ordering.

Route to the new topology only after every submission is confirmed and
every target reports `ready` for this UUID. An explicit FFN plan rejection
before group creation leaves the old group serving only for `pause=false`.
For `true` it remains fenced. In either case the launcher can submit a fresh
UUID and Store after reconciling all survivors; an already fenced group
requires `true`. Replaying the rejected UUID still returns `failed`.
Other failures, timeouts or unresolved submissions require isolation and
reconciliation. Do not infer availability from `failed` or retry automatically.
Reconcile before retrying interrupted requests:
already streamed tokens cannot be withdrawn.

## Compatibility aliases

`afd_connector`, `afd_role`, `afd_host`, `afd_port`, and `async` map to
`connector`, `role`, `host`, `port`, and `async_dp`. Supplying an alias and its
canonical key together is rejected. Unknown top-level AFD keys are rejected;
put connector-specific settings under `connector_extra_config`.

## Connector-specific settings

Each guide owns its extra fields, topology rules and launch examples:

- [NCCL P2P](gpu/NCCL_P2P_CONNECTOR_USER_GUIDE.md#configuration): synchronous CUDA;
  extra config must be empty.
- [DeepEP M2N](gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#configuration): synchronous CUDA;
  Attention-side routing and FFN TP1.
- [CAMP2P](npu/CAM_P2P_CONNECTOR_USER_GUIDE.md#afd-configuration): synchronous NPU;
  `compute_gate_on_attention` may be `false`, or `true` for DeepSeek-V4 at TP=1
  (omit the legacy connector-local `compute_gate_on_attention` key).
- [CAM async](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#afd-configuration): NPU;
  requires `async_dp=true`, `compute_gate_on_attention=true`, and `dynamicQuant=1`.
- [CAM async Mega (A5)](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md#configuration-contract): experimental
  Ascend A5; requires `async_dp=true`, `compute_gate_on_attention=true`, and
  `enable_fused_mc2=0` with optional `attn_ranks_per_dp`.

See [supported configurations](support.md) before combining graph, DBO,
parallelism, or quantization settings.
