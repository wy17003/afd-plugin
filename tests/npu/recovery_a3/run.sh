#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel) || exit 2
cd "$root" || exit 2
# shellcheck source=/dev/null
source tests/npu/recovery_a3/candidate.env || exit 2
[[ -n "$REV" ]] || exit 2
recheck=false
for case_id in "$@"; do
    if [[ "$case_id" == p10-seq-recheck ]]; then
        [[ $# == 1 ]] || { echo "p10-seq-recheck 只能单独执行" >&2; exit 2; }
        recheck=true
        set -- p10-seq
    fi
done
if ! "$recheck"; then mkdir -p "$OUT" || exit 2; fi
image_id=$(docker image inspect "$IMAGE" --format '{{.Id}}') || exit 2
image_rev=$(docker image inspect "$image_id" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') || exit 2
overlay=()
online_code=(afd_plugin/connectors/npu/async_cam.py afd_plugin/connectors/npu/async_cam_runtime/async_cam_session.py)
input_rev=$REV
if "$recheck"; then
    # Run the original service checks inside the image, without an overlay.
    if [[ "$image_rev" != 8c278f45124f2c95d62e25ea5dbc2c13f42c97f8 ||
          "$image_id" != sha256:125c4856c7faede3792d6b3eb117af539deee88341eb3ff75a2bbaccfdcbd6dc ]] ||
        ! git diff --quiet "$image_rev" "$REV" -- . ':!tests/npu/recovery_a3/run.sh' ':!tests/npu/recovery_a3/README.md'; then
        echo "补测仅限原 P10 镜像，提交差异仅允许启动脚本和说明" >&2
        exit 2
    fi
    input_rev=$image_rev
elif [[ "$image_rev" != "$REV" ]]; then
    exclusions=(':!tests/npu/recovery_a3' ':!tests/npu/README.md')
    if [[ "$image_rev" == f399f6cff5c952a91bebb8a73d2f8fc1dad3d24c ]]; then
        runner=afd_plugin/v1/worker/npu/attention_model_runner_v2.py
        if [[ "$image_id" != sha256:96b3666b2161c8242bd489bb433361bcda1747f1a724f8aa34d07bd21f81e13c ]] ||
            ! git diff --quiet 7bc183f5cf56206bf2d84eefde001a26880ad861 "$REV" -- . ':!tests/npu/recovery_a3'; then
            echo "需要原 P9 镜像及对应图池修复版本" >&2
            exit 2
        fi
        for case_id in "${@:-}"; do
            case "$case_id" in
                preflight-dspark|p9-target|p9-graphs|p5-g3) ;;
                *) echo "原 P9 镜像仅用于图池补验" >&2; exit 2 ;;
            esac
        done
        exclusions=(':!tests/npu/recovery_a3' ':!docs' ':!recipe' ":!$runner")
        overlay+=(-v "$root/$runner:/tmp/p9-runner.py:ro")
    elif [[ "$image_rev" == d133178eb53495cdd3dd57c614885905c8a9840c ]]; then
        [[ "$image_id" == sha256:d4fad10ff9550789b210d0860a0673f8d5663844bd76897ce7248bc70b1a31c7 ]] || {
            echo "不是首轮 P6 镜像，请使用当前提交重新构建。" >&2
            exit 2
        }
        for case_id in "${@:-}"; do
            [[ "$case_id" == p6-* || "$case_id" == preflight-w8a8 ]] || {
                echo "首轮 P6 镜像仅用于 P6 场景及 W8A8 预检" >&2
                exit 2
            }
        done
        exclusions=(':!tests/npu/recovery_a3')
    elif [[ "$image_rev" == 4bd930e5325a9b2a6429e76c411e136b8717c5af ]]; then
        [[ "$image_id" == sha256:15453f04a1af0af7f4c4af26e09a93123376642053e4237d9ee3a46fa81eb9cb ]] || {
            echo "不是首轮 P3 镜像，请使用当前提交重新构建。" >&2
            exit 2
        }
        for case_id in "${@:-}"; do
            [[ "$case_id" == p3-s[1-6] ]] || { echo "首轮 P3 镜像仅用于 P3 场景" >&2; exit 2; }
        done
        exclusions=(':!tests/npu/recovery_a3')
    elif [[ "$image_rev" == 8ae89e69d72786b7c74d3d45cf57517e835ba91a && "${1:-}" == p2-* ]]; then
        exclusions+=(':!docs/design/module/connector_contracts.md' ':!tests/unit/fakes/async_cam.py' ':!tests/unit/connectors/npu/test_async_cam.py')
        for file in "${online_code[@]}"; do
            exclusions+=(":!$file")
            overlay+=(-v "$root/$file:/opt/afd-plugin/$file:ro")
        done
    elif [[ "$image_rev" != aa93d3b7b98e6260627cb3dda9f4f97996cc4642 &&
            "$image_rev" != 8ae89e69d72786b7c74d3d45cf57517e835ba91a ]]; then
        echo "未知镜像版本，请先运行 build.sh。" >&2
        exit 2
    fi
    if ! git diff --quiet "$image_rev" "$REV" -- . "${exclusions[@]}"; then
        echo "镜像与当前提交不匹配，请先运行 build.sh。" >&2
        exit 2
    fi
    echo "复用镜像 $image_id，只读挂载验证目录，提交 $REV"
    overlay+=(-v "$root/tests/npu/recovery_a3:/opt/afd-plugin/tests/npu/recovery_a3:ro")
fi
[[ "$TP1_DIES" =~ ^[0-9]+(,[0-9]+){5}$ && "$TP2_DIES" =~ ^[0-9]+(,[0-9]+){7}$ ]] || exit 2
IFS=, read -ra all <<< "$TP2_DIES"
smi=$(command -v npu-smi) || exit 2
out=$(realpath "$OUT") || exit 2
echo "批次目录：$out"
echo "验证提交 $REV，镜像提交 $image_rev，镜像 ID $image_id"
inputs=$(printf '%s\n' "$input_rev" "$image_id" "$image_rev" "$TP1_DIES" "$TP2_DIES" "$MODEL" "$DSPARK_MODEL" "$W8A8_MODEL" "$W8A8_DIES" "$IFACE" "$CANN")
if [[ "${1:-}" == p[012]-* || "${1:-}" == p[678]-pull-* ]]; then
    ONLINE_DIES=${ONLINE_DIES:-8,9,10,11}
    [[ "$ONLINE_DIES" =~ ^[0-9]+(,[0-9]+){3}$ ]] || { echo "在线实验需要四张 DIE"; exit 2; }
    inputs+=$'\n'"ONLINE_DIES=$ONLINE_DIES"
    if [[ "$1" == p2-* ]]; then
        inputs+=$'\n'"$(sha256sum "${online_code[@]}")" || exit 2
    fi
fi
if "$recheck" && [[ ! -f "$out/inputs.txt" ]]; then
    echo "补测需要原 P10 OUT" >&2
    exit 2
elif [[ -e "$out/inputs.txt" ]]; then
    [[ $(< "$out/inputs.txt") == "$inputs" ]] || { echo "验证输入已变更，请设置新 OUT"; exit 2; }
else
    printf '%s\n' "$inputs" > "$out/inputs.txt" || exit 2
fi
run_case() {
    local name=$1 dies id status gate="" checkpoint=$MODEL folder="$out/$1"
    local -a args=() ids=() statuses
    case "$name" in
        p10-*)
            local prerequisite
            for prerequisite in p10-reference p10-switch p10-partial p10-published; do
                if [[ "$name" == "$prerequisite" ]]; then break; fi
                if "$recheck" && [[ "$prerequisite" == p10-published ]]; then
                    local failed="$out/$prerequisite"
                    if [[ ! -f "$failed/exit-code" || $(< "$failed/exit-code") != 1 ]] ||
                        ! grep -Fq 'error code is 507015' "$failed/rank-4.log" ||
                        ! grep -Fq 'error code is 507015' "$failed/rank-5.log"; then
                        echo "未找到原 p10-published 双 F 507015 失败记录" >&2
                        return 2
                    fi
                    echo "仅补测 p10-seq，p10-published 仍失败，不计为整批通过。" >&2
                    break
                fi
                if [[ ! -f "$out/$prerequisite/exit-code" || $(< "$out/$prerequisite/exit-code") != 0 ]]; then
                    echo "请在同一 OUT 先通过 $prerequisite" >&2
                    return 2
                fi
            done
            if [[ "$name" == p10-seq ]]; then
                dies=$TP2_DIES
            else
                dies=$TP1_DIES
                checkpoint=""
                if [[ "$name" != p10-reference ]]; then
                    args+=(-v "$out/p10-reference:/reference:ro")
                fi
            fi
            ;;
        p3-s[1-6]|p5-g[12]|p6-dbo|p7-rotate|p7-seq|p7-a1|p7-f1) dies=$TP1_DIES ;;
        p[012]-*|p[678]-pull-*)
            dies=${ONLINE_DIES:?请单独运行在线实验}
            checkpoint=""
            ;;
        preflight-dspark|dspark-eager|dspark-target|push-dspark|p9-*)
            dies=$TP1_DIES
            if [[ "$name" == p9-graphs ]]; then dies=$TP2_DIES; fi
            checkpoint=$DSPARK_MODEL
            gate=preflight-dspark
            if [[ "$name" == p9-pull ]]; then
                local ref="$out/p9-push"
                if [[ ! -f "$ref/exit-code" || $(< "$ref/exit-code") != 0 ]]; then
                    echo "请先在同一 OUT 通过 p9-push，供 MegaPull 精确比对" >&2
                    return 2
                fi
                args+=(-v "$ref/check/p9-push/cold:/push-cold:ro")
            fi
            ;;
        preflight-w8a8|w8a8-graph|p6-w8a8)
            gate=preflight-w8a8
            dies=$W8A8_DIES
            checkpoint=$W8A8_MODEL
            [[ "$dies" =~ ^[0-9]+(,[0-9]+){9}$ ]] || { echo "W8A8 需要十张 DIE"; return 2; }
            ;;
        cold-start|global-compat|roles-tp1|pull-eager|push-dbo|push-async|shutdown-pull|shutdown-push) dies=$TP1_DIES ;;
        cancel-*) dies="${all[0]},${all[1]}" ;;
        *) dies=$TP2_DIES ;;
    esac
    if [[ -n "$checkpoint" ]]; then
        [[ -f "$checkpoint/config.json" && -f "$checkpoint/quant_model_description.json" ]] || {
            echo "缺少模型配置或量化描述：$checkpoint" >&2
            return 2
        }
        args+=(-v "$checkpoint:/model:ro")
    fi
    if [[ -n "$gate" && "$name" != "$gate" ]]; then
        if [[ ! -s "$out/$gate/weights.json" || ! -f "$out/$gate/exit-code" || $(< "$out/$gate/exit-code") != 0 ]]; then
            echo "未通过权重预检，请先运行 bash tests/npu/recovery_a3/run.sh $gate" >&2
            return 2
        fi
        args+=(-v "$out/$gate/weights.json:/expected.json:ro")
    fi
    IFS=, read -ra ids <<< "$dies"
    [[ $(printf '%s\n' "${ids[@]}" | sort -nu | wc -l) -eq ${#ids[@]} ]] || {
        echo "设备 ID 重复：$dies" >&2
        return 2
    }
    for id in "${ids[@]}"; do
        [[ "$id" =~ ^[0-9]+$ && -c /dev/davinci$id ]] || {
            echo "设备不可用：/dev/davinci$id" >&2
            return 2
        }
        args+=(--device "/dev/davinci$id")
    done
    if "$recheck"; then
        folder=$(mktemp -d "${out}-p10-seq-recheck-$(date +%Y%m%d-%H%M%S)-XXXXXX") || return 2
        echo "本次补测目录：$folder"
        printf 'launcher=%s\nsource=%s\np10-published=failed (507015)\n' "$REV" "$out" > "$folder/recheck.txt" || return 2
        printf '%s\n' "$inputs" > "$folder/source-inputs.txt" || return 2
    else
        mkdir "$folder" || return 2
    fi
    echo "开始 $name，设备 $dies，模型 $checkpoint，日志 $folder/console.log"
    docker run --rm --init --privileged --network bridge --shm-size=16g \
        "${overlay[@]}" "${args[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
        -v "$smi:/usr/local/bin/npu-smi:ro" -v "$folder:/results" \
        -e "CANN=$CANN" -e "HCCL_SOCKET_IFNAME=$IFACE" -e "AFD_E2E_DEVICES=$dies" \
        "$image_id" "$name" 2>&1 | tee "$folder/console.log"
    statuses=("${PIPESTATUS[@]}")
    status=${statuses[0]}
    if (( status == 0 )); then status=${statuses[1]}; fi
    echo "$status" > "$folder/exit-code" || return 2
    echo "结束 $name，退出码 $status，日志 $folder/console.log"
    if "$recheck"; then
        if tar -czf "$folder.tar.gz" -C "$folder" .; then
            echo "补测归档：$folder.tar.gz"
        elif (( status == 0 )); then
            return 2
        fi
    fi
    return "$status"
}
if [[ $# == 0 ]]; then
    set -- shutdown-pull shutdown-push
fi
for case_id in "$@"; do
    if [[ "$1" == p2-* && "$case_id" != p2-* || "$1" != p2-* && "$case_id" == p2-* ]]; then
        echo "P2 需使用独立批次" >&2
        exit 2
    fi
    case "$case_id" in
        p3-s[1-6]|p4-t[1-5]|p4-seq|p5-g[1-6]) ;;
        p6-tp4|p6-w8a8|p6-dbo|p6-sp|p6-async|p6-dbo-async|p6-pull-idle|p6-pull-busy) ;;
        p7-pull-switch|p7-pull-a1|p8-pull-published|p7-rotate|p7-seq|p7-a1|p7-f1) ;;
        p9-push|p9-pull|p9-target|p9-graphs) ;;
        p10-reference|p10-switch|p10-partial|p10-published|p10-seq) ;;
        p2-idle|p2-busy|p2-a1|p2-f1) ;;
        p0-control|p0-a1|p0-a0|p0-published|p0-before-cs|p1-busy|p1-idle|p1-fail) ;;
        p1-idle-h2d|p1-busy-h2d) ;;
        shutdown-pull|shutdown-push) ;;
        preflight-dspark|preflight-w8a8|preflight|cold-start|global-compat|roles-tp1|roles-tp2|pull-eager|push-eager|push-graph|cancel-eager|cancel-graph|missing-ffn) ;;
        tp4-graph|w8a8-graph|push-dbo|dbo-tp2|sp-eager|push-sp|push-async|async-graph|dspark-eager|dspark-target|push-dspark|dbo-async) ;;
        *) echo "未知用例 $case_id"; exit 2 ;;
    esac
    run_case "$case_id" || exit $?
done
