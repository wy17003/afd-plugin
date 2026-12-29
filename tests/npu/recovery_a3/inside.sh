#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -eo pipefail
# shellcheck source=/dev/null
source /opt/afd-full-a3/tests/npu/recovery_a3/cann.sh
set -u
cd /opt/afd-full-a3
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

case_id=$1
family=$2
cp native.sha256 /results/native.sha256
sha256sum --check native.sha256
python -m tests.npu.recovery_a3.preflight "$family"
if [[ "$case_id" == preflight ]]; then
    python -m pip freeze > /results/pip-freeze.txt
    npu-smi info
    python -m pytest -q tests/npu/test_afd_async_ops.py -k 'not test_950 and not test_native_mega_meta' \
        --junitxml=/results/meta.xml
    python - <<'PY'
from xml.etree import ElementTree
cases = ElementTree.parse("/results/meta.xml").findall(".//testcase")
if not cases or any(c.find("skipped") is not None for c in cases):
    raise SystemExit("Incomplete or skipped A3 Meta checks")
PY
    exit 0
fi
args=(--scenario "$case_id" --model /model --device-backend npu
    --devices "$AFD_E2E_DEVICES" --afd-host "$HCCL_IF_IP"
    --startup-timeout 1800 --output-path /results/check)
python -m tests.npu.recovery_a3.matrix "${args[@]}" --describe > /results/plan.json
# Docker init must signal the process that owns cancellable_run and its cleanup.
exec python -m tests.npu.recovery_a3.matrix "${args[@]}"
