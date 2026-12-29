#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -euo pipefail

core=(preflight cold-start promotion push-multi missing-ffn)
features=(pull-tp2 dbo-async push-sp)
all=("${core[@]}" "${features[@]}" dspark-tp2)
usage() {
    echo "Usage: bash $0 {list|build|preview GROUP/CASE ...|run GROUP/CASE ...}"
    echo "core: ${core[*]}"
    echo "features: ${features[*]}"
    echo "all: core features dspark-tp2"
}

action=${1:-list}
case "$action" in
    list) usage; exit 0 ;;
    build) [[ $# == 1 ]] || { usage; exit 2; } ;;
    preview|run) [[ $# -ge 2 ]] || { usage; exit 2; } ;;
    *) usage >&2; exit 2 ;;
esac
shift
selected=()
for key in "$@"; do
    case "$key" in
        core|features|all)
            declare -n group="$key"
            selected+=("${group[@]}")
            unset -n group ;;
        *)
            [[ " ${all[*]} " == *" $key "* && "$key" =~ ^[a-z0-9-]+$ ]] || {
                echo "Unknown case: $key" >&2; exit 2
            }
            selected+=("$key") ;;
    esac
done

root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
rev=$(git rev-parse --verify HEAD)
image=${IMAGE:-afd-a3:full-recovery-${rev:0:12}}
base=${BASE:-afd-a3:recovery-pinned}
out=${OUT:-"$root/afd-results/${rev:0:12}"}
iface=${IFACE:-eth0}
if [[ "$action" != preview ]]; then
    git diff --quiet "$rev" -- || { echo "Use a clean checkout of the temporary commit" >&2; exit 2; }
    mkdir -p "$out"
    out=$(cd "$out" && pwd -P)
    batch=$(mktemp -d "$out/$action-$(date +%Y%m%d-%H%M%S)-XXXXXX")
    echo "Results: $batch"
    archive() {
        local rc=$?
        trap - EXIT
        echo "$rc" > "$batch/exit-code"
        tar -czf "$batch.tar.gz" -C "$batch" .
        echo "Exit $rc; archive: $batch.tar.gz"
        exit "$rc"
    }
    trap archive EXIT
    git log -1 --format=fuller "$rev" > "$batch/commit.txt"
fi
if [[ "$action" == build ]]; then
    docker image inspect "$base" --format '{{.Id}}' | tee "$batch/base-image.txt"
    git archive --format=tar "$rev" -- . ':(exclude)tools/datasets' | docker build --pull=false \
        -f tests/npu/recovery_a3/Dockerfile --build-arg BASE="$base" \
        --build-arg REV="$rev" -t "$image" - 2>&1 | tee "$batch/build.log"
    docker image inspect "$image" --format '{{.Id}} {{.Config.Labels}}' | tee "$batch/image.txt"
    exit 0
fi
if [[ "$action" == run ]]; then
    image_id=$(docker image inspect "$image" --format '{{.Id}}')
    label=$(docker image inspect "$image_id" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')
    [[ "$label" == "$rev" ]] || { echo "Image revision differs from HEAD; rebuild first" >&2; exit 2; }
    smi=$(command -v npu-smi)
    "$smi" info | tee "$batch/npu-smi.txt"
    printf '%s\n' "${selected[@]}" > "$batch/selection.txt"
fi

seen=" "
for name in "${selected[@]}"; do
    [[ "$seen" != *" $name "* ]] || { echo "Duplicate case: $name" >&2; exit 2; }
    seen+="$name "
    family=w4a8
    model=${MODEL:-/home/cyz/DeepSeek-V4-Flash-w4a8-mtp}
    case "$name" in
        dspark-tp2) family=dspark; model=${DSPARK_MODEL:-/new_data/weight/DeepSeek-V4-Flash-DSpark-w4a8} ;;
    esac
    case "$name" in
        preflight|cold-start|promotion)
            dies=${TP1_DIES:-8,9,10,11,12,13}; count=6 ;;
        *) dies=${TP2_DIES:-8,9,10,11,12,13,14,15}; count=8 ;;
    esac
    IFS=, read -ra ids <<< "$dies"
    [[ ${#ids[@]} == "$count" && "$dies" =~ ^[0-9]+(,[0-9]+)*$ ]] || {
        echo "$name needs $count comma-separated DIEs, got $dies" >&2; exit 2
    }
    previous=-1
    devices=()
    for id in "${ids[@]}"; do
        [[ "$id" =~ ^(0|[1-9][0-9]*)$ && "$id" -gt "$previous" ]] || {
            echo "Expected distinct ascending DIEs: $dies" >&2; exit 2
        }
        previous=$id
        if [[ "$action" == run ]]; then
            [[ -c /dev/davinci$id ]] || { echo "Missing /dev/davinci$id" >&2; exit 2; }
        fi
        devices+=(--device "/dev/davinci$id")
    done
    echo "$name: $family $model $dies"
    if [[ "$action" == preview ]]; then
        if [[ "$name" != preflight ]]; then
            python -B -m tests.npu.recovery_a3.matrix --scenario "$name" --model "$model" \
                --device-backend npu --devices "$dies" --api-port-base 7100 --afd-port 12499 \
                --startup-timeout 1800 --output-path /results/check --describe
        fi
        continue
    fi
    [[ "$model" == /* && -s "$model/config.json" && -s "$model/quant_model_description.json" ]] || {
        echo "Missing $family checkpoint: $model" >&2; exit 2
    }
    folder="$batch/$name"
    mkdir "$folder"
    printf '%s\n' "$rev" "$image_id" "$name" "$dies" "$model" "$iface" > "$folder/inputs.txt"
    set +e
    docker run --rm --init --stop-timeout 360 --privileged --network bridge --shm-size=16g \
        "${devices[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$smi:/usr/local/bin/npu-smi:ro" \
        -v "$model:/model:ro" -v "$folder:/results" \
        -e CANN=9.3.0.P257 -e "AFD_REV=$rev" -e "HCCL_SOCKET_IFNAME=$iface" -e "AFD_E2E_DEVICES=$dies" \
        "$image_id" "$name" "$family" 2>&1 | tee "$folder/console.log"
    rc=$?
    set -e
    echo "$rc" > "$folder/exit-code"
    if (( rc != 0 )); then exit "$rc"; fi
done
