#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -eo pipefail
# shellcheck source=/dev/null
source /opt/afd-plugin/tests/npu/recovery_a3/cann.sh
set -u
cd /opt/afd-plugin
if [[ -f /tmp/p9-runner.py ]]; then
    # Instrumentation edits the container copy, never the read-only host file.
    cp /tmp/p9-runner.py afd_plugin/v1/worker/npu/attention_model_runner_v2.py
    sha256sum afd_plugin/v1/worker/npu/attention_model_runner_v2.py
fi
vendor=$PWD/afd_plugin/_cann_ops_custom/vendors/afd-plugin
export ASCEND_CUSTOM_OPP_PATH="$vendor:${ASCEND_CUSTOM_OPP_PATH:-}"
export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
export AFD_CUST_OPAPI_LIB_PATH="$vendor/op_api/lib/libcust_opapi.so"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
export SOC_VERSION=910c AFD_E2E_BACKEND=npu AFD_NPU_E2E_MODEL=/model
HCCL_IF_IP="$(python -c 'import os,socket,fcntl,struct; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);print(socket.inet_ntoa(fcntl.ioctl(s,0x8915,struct.pack("256s",os.environ["HCCL_SOCKET_IFNAME"].encode()))[20:24]))')"
export HCCL_IF_IP
test -n "$HCCL_IF_IP"
export GLOO_SOCKET_IFNAME="$HCCL_SOCKET_IFNAME" TP_SOCKET_IFNAME="$HCCL_SOCKET_IFNAME"
export VLLM_HOST_IP="$HCCL_IF_IP" TASK_QUEUE_ENABLE=0
export AFD_E2E_API_PORT_BASE=7100 AFD_E2E_AFD_PORT=12499
export ASCEND_RT_VISIBLE_DEVICES="$AFD_E2E_DEVICES"
case "$1" in
    preflight-dspark|dspark-eager|dspark-target|push-dspark|p9-*) family=dspark ;;
    preflight-w8a8|w8a8-graph|p6-w8a8) family=w8a8 ;;
    *) family="" ;;
esac
if [[ -n "$family" ]]; then
    echo "检查 $family 权重、专家覆盖与分片完整性"
    python tests/npu/recovery_a3/weights.py "$family"
fi
if [[ "$1" == w8a8-graph ]]; then
    AFD_RUN_ASCEND_OP_RUNTIME=1 python -m pytest -q tests/npu/test_afd_async_layered_w8a8.py \
        --junitxml=/results/w8a8.xml --basetemp=/results/gmm
    python - <<'PY'
from xml.etree import ElementTree
cases = ElementTree.parse("/results/w8a8.xml").findall(".//testcase")
if len(cases) != 8 or any(case.find("skipped") is not None for case in cases):
    raise SystemExit("W8A8 算子检查缺项或跳过，停止注入")
PY
fi
case "$1" in
  p3-s[1-6]|p4-t[1-5]|p4-seq|p5-g[1-6]|p6-tp4|p6-w8a8|p6-dbo|p6-sp|p6-async|p6-dbo-async|p7-rotate|p7-seq|p7-a1|p7-f1|p9-*|p10-seq)
    python tests/npu/recovery_a3/preflight.py "$family"
    probes=--p3
    if [[ "$1" == p5-* ]]; then probes=--p5; fi
    if [[ "$1" == p6-* ]]; then probes=--p6; fi
    if [[ "$1" == p9-* ]]; then probes=--p9; fi
    python tests/npu/recovery_a3/instrument.py --container "$probes"
    export AFD_SWITCH_CASE="$1"
    exec python -m tests.npu.recovery_a3.service_switch --scenario "$1" --model /model \
      --device-backend npu --devices "$AFD_E2E_DEVICES" --afd-host "$HCCL_IF_IP" \
      --startup-timeout 1800 --output-path /results/check
    ;;
  p[012]-*|p[678]-pull-*|p10-*)
    if [[ "$1" == p2-* ]]; then
        sha256sum afd_plugin/connectors/npu/async_cam.py afd_plugin/connectors/npu/async_cam_runtime/async_cam_session.py
    fi
    export HCCL_BUFFSIZE=256 BATCH_SIZE_FACTOR=0.00006103515625 OMP_NUM_THREADS=4
    export VLLM_PLUGINS=ascend,afd,afd_recovery VLLM_USE_V2_MODEL_RUNNER=1
    if [[ "$1" == p10-reference ]]; then
        export VLLM_PLUGINS=ascend,afd
        python tests/npu/recovery_a3/instrument.py --check --p3
    fi
    export TORCHELASTIC_USE_AGENT_STORE=False
    python tests/npu/recovery_a3/preflight.py online
    if [[ "$1" == p7-pull-switch || "$1" == p10-reference ]]; then
        python -m pytest -q tests/npu/test_afd_async_ops.py \
            -k 'mega_dispatch_meta_publishes_completion or pull_init_rejects_overlapping_inbox_slots or pull_inboxes_validate_physical_shards' \
            --junitxml=/results/inbox.xml
        python - <<'PY'
from xml.etree import ElementTree
cases = ElementTree.parse("/results/inbox.xml").findall(".//testcase")
if len(cases) != 5 or any(case.find("skipped") is not None for case in cases):
    raise SystemExit("MegaPull inbox Meta 检查缺项或跳过")
PY
    fi
    exec timeout --kill-after=30s 480s python -m tests.npu.recovery_a3.online "$1"
    ;;
  shutdown-pull|shutdown-push)
    python tests/npu/recovery_a3/instrument.py --container --shutdown
    export PYTHONPATH="$PWD/tests/npu/recovery_a3/exit_probe:$PYTHONPATH"
    exec python -m tests.npu.recovery_a3.shutdown --scenario "$1" --model /model \
      --device-backend npu --devices "$AFD_E2E_DEVICES" --afd-host "$HCCL_IF_IP" \
      --startup-timeout 1800 --output-path /results/check
    ;;
  preflight|preflight-dspark|preflight-w8a8)
    npu-smi info
    if [[ "$1" == preflight-dspark ]]; then
        python tests/npu/recovery_a3/instrument.py --check --p9
    fi
    python tests/npu/recovery_a3/instrument.py --check
    python -m pip freeze > /results/pip-freeze.txt
    python tests/npu/recovery_a3/preflight.py "$family"
    python -m pytest --collect-only -q tests/e2e/recovery
    python -m pytest -q tests/npu/test_afd_async_ops.py -k 'not test_950' --junitxml=/results/meta.xml
    ;;
  cancel-eager|cancel-graph)
    mode=--cancel-receives
    if [[ "$1" == cancel-graph ]]; then mode=--cancel-graph; fi
    exec timeout --kill-after=30s 300s torchrun --standalone --nproc-per-node=2 \
      tests/npu/afd_async_precision.py --attn-ranks 1 --moe-ranks 1 --tp-size 1 \
      --dtype bf16 --dynamic-quant 1 --lengths 4 --capacity 16 "$mode" \
      --output /results/operator.json
    ;;
  tp4-graph|w8a8-graph|push-dbo|dbo-tp2|sp-eager|push-sp|push-async|async-graph|dspark-eager|dspark-target|push-dspark|dbo-async)
    python tests/npu/recovery_a3/instrument.py --container
    exec python -m tests.npu.recovery_a3.observe --scenario "$1" --model /model \
      --device-backend npu --devices "$AFD_E2E_DEVICES" --afd-host "$HCCL_IF_IP" \
      --startup-timeout 1800 --output-path /results/check
    ;;
  global-compat|roles-tp1|roles-tp2|missing-ffn)
    module=tests.npu.recovery_a3.scenarios
    if [[ "$1" == missing-ffn ]]; then module=tests.npu.afd_missing_ffn; fi
    exec python -m "$module" --scenario "$1" --model /model \
      --device-backend npu --devices "$AFD_E2E_DEVICES" --afd-host "$HCCL_IF_IP" \
      --startup-timeout 1800 --output-path /results/check
    ;;
  cold-start|push-eager|pull-eager|push-graph)
    exec python -m pytest -q -s --basetemp=/results/pytest \
      "tests/e2e/recovery/test_async_cam_recovery_npu.py::test_async_cam_recovery[$1]"
    ;;
  *) exit 2 ;;
esac
