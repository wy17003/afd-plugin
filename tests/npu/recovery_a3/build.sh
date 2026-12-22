#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
# shellcheck source=/dev/null
source tests/npu/recovery_a3/candidate.env
mkdir -p "$OUT"
docker image inspect "$BASE" --format '{{.Id}}' | tee "$OUT/base-image.txt"
git archive --format=tar "$REV" | docker build --pull=false \
    -f tests/npu/recovery_a3/Dockerfile --build-arg BASE="$BASE" \
    --build-arg REV="$REV" -t "$IMAGE" - 2>&1 | tee "$OUT/build.log"
docker image inspect "$IMAGE" --format '{{.Id}} {{.Config.Labels}}' | tee "$OUT/image.txt"
