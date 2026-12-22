#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
# shellcheck source=/dev/null
source tests/npu/recovery_a3/candidate.env
mkdir -p "$OUT"
[[ -f "$MODEL/config.json" && -f "$MODEL/quant_model_description.json" ]]
image_id=$(docker image inspect "$IMAGE" --format '{{.Id}}')
if [[ "$(docker image inspect "$image_id" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')" != "$REV" ]]; then
    echo "镜像与当前提交不匹配，请先运行 build.sh。" >&2
    exit 2
fi
[[ "$TP1_DIES" =~ ^[0-9]+(,[0-9]+){5}$ && "$TP2_DIES" =~ ^[0-9]+(,[0-9]+){7}$ ]]
[[ "$TP2_DIES" == "$TP1_DIES,"* ]] || { echo "TP2 前六张卡须与 TP1 一致"; exit 2; }
IFS=, read -ra all <<< "$TP2_DIES"
[[ $(printf '%s\n' "${all[@]}" | sort -nu | wc -l) -eq 8 ]]
smi=$(command -v npu-smi)
out=$(realpath "$OUT")
echo "结果目录：$out"
inputs=$(printf '%s\n' "$REV" "$image_id" "$TP1_DIES" "$TP2_DIES" "$MODEL" "$IFACE" "$CANN")
if [[ -e "$out/inputs.txt" ]]; then
    [[ $(< "$out/inputs.txt") == "$inputs" ]] || { echo "验证输入已变更，请设置新 OUT"; exit 2; }
else
    printf '%s\n' "$inputs" > "$out/inputs.txt"
fi
run_case() {
    local name=$1 dies id status folder="$out/$1"
    local -a args=() ids=()
    case "$name" in
        cold-start|global-compat|roles-tp1|pull-eager|push-dbo|push-async|dspark-*) dies=$TP1_DIES ;;
        cancel-*) dies="${all[0]},${all[1]}" ;;
        *) dies=$TP2_DIES ;;
    esac
    mkdir "$folder"
    IFS=, read -ra ids <<< "$dies"
    for id in "${ids[@]}"; do
        [[ "$id" =~ ^[0-9]+$ && -c /dev/davinci$id ]] || return 2
        args+=(--device "/dev/davinci$id")
    done
    echo "开始 $name，设备 $dies"
    if docker run --rm --init --privileged --network bridge --shm-size=16g \
        "${args[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
        -v "$smi:/usr/local/bin/npu-smi:ro" -v "$MODEL:/model:ro" -v "$folder:/results" \
        -e "CANN=$CANN" -e "HCCL_SOCKET_IFNAME=$IFACE" -e "AFD_E2E_DEVICES=$dies" \
        "$image_id" "$name" 2>&1 | tee "$folder/console.log"; then
        status=0
    else
        status=$?
    fi
    echo "$status" > "$folder/exit-code"
    echo "结束 $name，退出码 $status，日志 $folder/console.log"
    return "$status"
}
if [[ $# == 0 ]]; then
    set -- preflight push-dbo dbo-tp2 sp-eager push-sp push-async async-graph \
        dspark-eager dspark-target push-dspark dbo-async
fi
for case_id in "$@"; do
    case "$case_id" in
        preflight|cold-start|global-compat|roles-tp1|roles-tp2|pull-eager|push-eager|push-graph|cancel-eager|cancel-graph|missing-ffn) ;;
        push-dbo|dbo-tp2|sp-eager|push-sp|push-async|async-graph|dspark-eager|dspark-target|push-dspark|dbo-async) ;;
        *) echo "未知用例 $case_id"; exit 2 ;;
    esac
    run_case "$case_id"
done
