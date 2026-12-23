#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# CANN 环境脚本可能读取未设置变量，加载后再开启 nounset。
for setup in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh; do
    if [[ -f "$setup" ]]; then
        # shellcheck disable=SC1090
        source "$setup" || exit 1
        break
    fi
done
sdk=${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:?未找到 CANN}}
export ASCEND_CANN_PACKAGE_PATH="$sdk"
