#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -eo pipefail
# shellcheck source=/dev/null
source /opt/afd-plugin/tests/npu/recovery_a3/cann.sh
set -u
cd /opt/afd-plugin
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
export VLLM_HOST_IP="$HCCL_IF_IP" TASK_QUEUE_ENABLE=1
export AFD_E2E_API_PORT_BASE=7100 AFD_E2E_AFD_PORT=12499
export ASCEND_RT_VISIBLE_DEVICES="$AFD_E2E_DEVICES"
export VLLM_PLUGINS=ascend,afd
if [[ "$1" == preflight ]]; then
    npu-smi info
    python -m pip freeze > /results/pip-freeze.txt
    python tests/npu/recovery_a3/preflight.py
else
    npu-smi info > /results/devices-before.txt
    exec python -m tests.npu.recovery_a3.launch "$1"
fi
