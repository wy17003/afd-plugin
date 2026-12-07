# Independent Async CAM cold start on Ascend A3

This experiment compares four independent `vllm serve` instances with an
omitted-offset run at the same global topology. Use the same DeepSeek-V4-Flash
checkpoint, sampling parameters, quantization and devices for each comparison.
Start with W4A8, TP1, two native DP workers per instance and eight distinct DIEs.
The launcher assigns the complete role intervals before starting any process.

| Instance | Native DP | Offset and unit | CAM ranks | Experts with 256 routed experts |
| --- | --- | --- | --- | --- |
| A0 | 0, 1 | DP 0 | 0, 1 | Gate spans all 256 |
| A1 | 0, 1 | DP 2 | 2, 3 | Gate spans all 256 |
| F0 | 0, 1 | EP 0 | 4, 5 | 0–63 and 64–127 |
| F1 | 0, 1 | EP 2 | 6, 7 | 128–191 and 192–255 |

## Launch

Use the repository root and the Bash environment, checkpoint, CANN setup,
`COMMON_ARGS` and eager execution arrays from the
[base recipe](README.md#af-configuration). The example uses one eight-DIE
host, distinct HTTP and native DP ports, and a common CAM Store on A0's host.
The evidence hook uses the vLLM development RPC on loopback. Set a new evidence
directory for each run. Keep the same shell for the commands below.

```bash
export VLLM_PLUGINS=ascend,afd VLLM_SERVER_DEV_MODE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
EXT=tests.e2e.models.deepseek_v4_flash.cold_start_evidence.ColdStartEvidence
A_TP=1
NUM_A=4
NUM_F=4
FILTER=--enable-ep-weight-filter
SPEC_ARGS=()
PIDS=()

launch() {
  local role=$1 devices=$2 port=$3 dp=$4 offset=$5 tp backend extra
  local -a exec_args
  if [[ $role == attention ]]; then
    tp=$A_TP
    backend=allgather_reducescatter
    extra=dp_rank_offset
    exec_args=("${A_EXEC_ARGS[@]}")
  else
    tp=1
    backend=flashinfer_all2allv
    extra=ep_rank_offset
    exec_args=("${FFN_EXEC_ARGS[@]}")
  fi
  local config
  config=$(jq -nc --arg role "$role" --arg host "$LOCAL_IP" \
    --arg key "$extra" --argjson offset "$offset" --argjson a "$NUM_A" \
    --argjson f "$NUM_F" --argjson tp "$A_TP" \
    '{enable_cpu_binding:false,enable_force_eplb:false,multistream_dsv4_dsa_overlap:false,
      afd:({role:$role,connector:"CAMAsyncAFDConnector",async_dp:true,
            compute_gate_on_attention:true,host:$host,port:12499,
            num_attention_ranks:$a,num_ffn_ranks:$f,
            connector_extra_config:{dynamicQuant:1,attn_ranks_per_dp:$tp}}
           + (if $offset == null then {} else {($key):$offset} end))}')
  ASCEND_RT_VISIBLE_DEVICES="$devices" vllm serve "$MODEL" "${COMMON_ARGS[@]}" \
    --host 127.0.0.1 --port "$port" --data-parallel-rpc-port "$((port+10000))" \
    --data-parallel-size "$dp" --data-parallel-size-local "$dp" \
    --tensor-parallel-size "$tp" --all2all-backend "$backend" "$FILTER" \
    "${exec_args[@]}" "${SPEC_ARGS[@]}" --worker-extension-cls "$EXT" \
    --additional-config "$config" >"$AFD_COLD_START_RESULTS/$port.log" 2>&1 &
  PIDS+=("$!")
}
```

First collect the native global-DP baseline. In the shell, set an absolute
`RESULTS` path for the experiment. Use a new directory so partial earlier runs
cannot supply missing evidence.

```bash
RESULTS=$(mktemp -d)
export AFD_COLD_START_RESULTS="$RESULTS/baseline"
mkdir "$AFD_COLD_START_RESULTS"
launch attention 0,1,2,3 7100 4 null
launch ffn       4,5,6,7 7101 4 null
A_PORTS=(7100)
F_PORTS=(7101)
```

## Exercise and record

Run this block after each launch. It waits for every local frontend, records
post-startup eager routing, sends the same deterministic completion to each A
and saves each worker's evidence on disk. A failed command invalidates the run.
F saves its weight fingerprints after loading, before the receive loop can block
the device stream. The F RPC returns the path to that snapshot.

```bash
set -e -o pipefail
rpc() {
  curl -fsS --max-time 600 "http://127.0.0.1:$1/collective_rpc" \
    --json "$(jq -nc --arg m "$2" '{method:$m,timeout:590}')"
}
collect() {
  local port
  for port in "${A_PORTS[@]}" "${F_PORTS[@]}"; do
    curl -fsS --retry-all-errors --retry 180 --retry-delay 5 --max-time 5 \
      "http://127.0.0.1:$port/health"
  done
  for port in "${A_PORTS[@]}"; do
    rpc "$port" afd_observe_routes
    curl -fsS --max-time 300 "http://127.0.0.1:$port/v1/completions" \
      --json '{"model":"dsv4","prompt":"Explain why leaves change color in autumn.","temperature":0,
               "seed":1024,"max_tokens":32,"ignore_eos":true,"return_token_ids":true}' \
      | jq -ce '.choices[0].token_ids | select(length == 32)' \
      >"$AFD_COLD_START_RESULTS/tokens-$port.json"
  done
  for port in "${A_PORTS[@]}" "${F_PORTS[@]}"; do
    rpc "$port" afd_cold_start_snapshot
  done
}
collect
```

Stop these service processes between runs. Confirm all of their workers have
exited and devices and ports are free before reusing the layout. For example,
send `kill -TERM "${PIDS[@]}"`, then `wait` and inspect `npu-smi info`.
Run the independent layout twice, once per filter setting.

```bash
FILTER=--enable-ep-weight-filter  # repeat with --no-enable-ep-weight-filter
export AFD_COLD_START_RESULTS="$RESULTS/$FILTER"
mkdir "$AFD_COLD_START_RESULTS"
PIDS=()
launch attention 0,1 7100 2 0
launch attention 2,3 7102 2 2
launch ffn       4,5 7101 2 0
launch ffn       6,7 7103 2 2
A_PORTS=(7100 7102)
F_PORTS=(7101 7103)
collect
```

## Pass criteria

Run this check for each independent layout. Each F snapshot checks the full
global-ID to local-slot map on every layer and fingerprints slots 0 and 63 for
the finalized weights, scales and W4A8 bias. Every A snapshot checks gate
width and fingerprints gates, attention sinks and shared expert parameters.
The two A requests must both dispatch to the second F service.
If the prompt misses F1, use a longer fixed prompt and repeat the baseline
and both independent runs.

```bash
python - "$RESULTS/baseline" "$AFD_COLD_START_RESULTS" "$NUM_A" "$A_TP" <<'PY'
import json, sys
from pathlib import Path
base, run = map(Path, sys.argv[1:3])
a, tp = map(int, sys.argv[3:])
def read(root, name):
    return json.loads((root / name).read_text())
for port in (7100, 7102):
    assert read(run, f"tokens-{port}.json") == read(base, "tokens-7100.json")
hits = [set(), set()]
for rank in range(a + 4):
    name = f"rank-{rank}.json"
    old, new = read(base, name), read(run, name)
    role_rank = rank if rank < a else rank - a
    assert new["role_rank"] == role_rank and new["cam_rank"] == rank
    assert new["native_dp"] == (rank // tp if rank < a else role_rank) % 2
    key = "weights" if rank < a else "layers"
    assert new[key] and new[key] == old[key], name
    if rank < a:
        hits[rank // (a // 2)].update(new["routed_to"])
assert all(group & {2, 3} for group in hits), hits
PY
```

Repeat with `SPEC_ARGS=(--speculative-config "$DSPARK_CONFIG")` on both
roles. Require the same comparisons for all target and draft layers
(43 target plus 3 draft for the base recipe). For A TP2, use 12 distinct DIEs
and `A_TP=2 NUM_A=8`. Give each A four devices, each F two, and the baseline
A all eight A devices. Compare against a new TP2 baseline.

For FULL, use the base recipe's graph settings and repeat the launches,
health checks and token comparisons without the eager route observer or
snapshots. Verify F capture and receiver readiness in each service log and
successful completions from both A ports. Save the checkpoint revision, AFD
commit, runtime versions and logs with each result directory.

As a negative launch test, set local DP size to 1 with DP2 and an explicit
zero offset, or set A1's DP offset to 3 in the TP1 example. Each must fail
before CAM rendezvous. Also rerun the existing omitted-offset single-service
recipe and any multi-host deployment using native global DP numbering.
