#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Temporary launcher for the original A3 host. No rebuild or source edits on the host.
if [[ "$1" == --inside ]]; then
    [[ -f /.dockerenv ]] || exit 2
    cd /opt/afd-plugin || exit 2
    # shellcheck source=/dev/null
    source tests/npu/recovery_a3/cann.sh || exit 2
    tar -xf /results/source.tar || exit 2
    vendor=$PWD/afd_plugin/_cann_ops_custom/vendors/afd-plugin
    export ASCEND_CUSTOM_OPP_PATH="$vendor:${ASCEND_CUSTOM_OPP_PATH:-}"
    export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
    export AFD_CUST_OPAPI_LIB_PATH="$vendor/op_api/lib/libcust_opapi.so"
    export PYTHONPATH="$PWD:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
    export SOC_VERSION=910c TASK_QUEUE_ENABLE=0 ASCEND_RT_VISIBLE_DEVICES="$AFD_E2E_DEVICES"
    HCCL_IF_IP=$(python -c 'import fcntl,os,socket,struct
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
print(socket.inet_ntoa(fcntl.ioctl(s,0x8915,struct.pack("256s",os.environ["HCCL_SOCKET_IFNAME"].encode()))[20:24]))') || exit 2
    export HCCL_IF_IP GLOO_SOCKET_IFNAME="$HCCL_SOCKET_IFNAME" TP_SOCKET_IFNAME="$HCCL_SOCKET_IFNAME"
    export VLLM_HOST_IP="$HCCL_IF_IP"
    python tests/npu/recovery_a3/preflight.py || exit 2
    exec python -m tests.npu.step22_review --scenario "$2" --device-backend npu \
        --model /model --devices "$AFD_E2E_DEVICES" --afd-host "$HCCL_IF_IP" \
        --api-port-base 7100 --afd-port 12499 --startup-timeout 1800 --output-path /results/check
fi

root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel) || exit 2
cd "$root" || exit 2
rev=$(git rev-parse --verify HEAD) || exit 2
image=sha256:96b3666b2161c8242bd489bb433361bcda1747f1a724f8aa34d07bd21f81e13c
base=f399f6cff5c952a91bebb8a73d2f8fc1dad3d24c
label=$(docker image inspect "$image" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') || exit 2
# Check trees directly: the host need not have a checkout of the test branch.
if [[ "$label" != "$base" ||
      $(git rev-parse HEAD:csrc) != a87a777c28d6e1751deb7cd97ecfe54f54f99f21 ||
      $(git rev-parse HEAD:afd_plugin) != d04d5f833c7cd88b674f77b54b7c1dba58038fc2 ||
      $(git rev-parse HEAD:tests/e2e/recovery) != 95679c9ce6d7fc8ac335f45f7dc49c89f2a2d35e ]] ||
    ! git diff --quiet "$rev" --; then
    echo "Expected the original P9 image and clean reviewed sources (3ad63611)." >&2
    exit 2
fi
selection=${1:-all}
case "$selection" in
    tp1) dies=${TP1_DIES:-8,9,10,11,12,13}; count=6 ;;
    all|tp2) dies=${TP2_DIES:-8,9,10,11,12,13,14,15}; count=8 ;;
    *) echo "Usage: bash $0 [all|tp1|tp2]" >&2; exit 2 ;;
esac
model=${MODEL:-/home/cyz/DeepSeek-V4-Flash-w4a8-mtp}
iface=${IFACE:-eth0}
[[ -s "$model/config.json" && -s "$model/quant_model_description.json" ]] || {
    echo "Missing W4A8 configuration: $model" >&2
    exit 2
}
smi=$(command -v npu-smi) || exit 2
IFS=, read -ra ids <<< "$dies"
[[ ${#ids[@]} == "$count" && "$dies" =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
devices=()
previous=-1
for id in "${ids[@]}"; do
    if [[ ! -c /dev/davinci$id ]] || (( 10#$id <= previous )); then
        echo "Expected $count available DIEs in ascending order: $dies" >&2
        exit 2
    fi
    devices+=(--device "/dev/davinci$id")
    previous=$((10#$id))
done
mkdir -p afd-results || exit 2
out=$(mktemp -d "$root/afd-results/${rev:0:8}-review-$selection-$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 2
echo "Results: $out"
printf '%s\n' "$rev" "$image" "$base" "$selection" "$dies" "$model" "$iface" > "$out/inputs.txt" || exit 2
git archive --format=tar -o "$out/source.tar" "$rev" -- afd_plugin tests/e2e/recovery tests/npu/step22_review.py || exit 2
docker run --rm --init --privileged --network bridge --shm-size=16g \
    "${devices[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$smi:/usr/local/bin/npu-smi:ro" \
    -v "$model:/model:ro" -v "$out:/results" -v "$root/tests/npu/run_step22_review.sh:/review.sh:ro" \
    -e CANN=9.3.0.P257 -e "HCCL_SOCKET_IFNAME=$iface" -e "AFD_E2E_DEVICES=$dies" \
    --entrypoint /bin/bash "$image" /review.sh --inside "$selection" 2>&1 | tee "$out/console.log"
statuses=("${PIPESTATUS[@]}")
rc=${statuses[0]}
if (( rc == 0 )); then rc=${statuses[1]}; fi
echo "$rc" > "$out/exit-code" || exit 2
tar -czf "$out.tar.gz" --exclude=./source.tar -C "$out" . || exit 2
echo "Exit $rc; archive: $out.tar.gz"
exit "$rc"
