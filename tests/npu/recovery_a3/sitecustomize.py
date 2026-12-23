# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Only placed on PYTHONPATH for the four instrumented service processes."""

import os
import sys

if os.environ.get("AFD_TIMING_SLOT"):
    from tests.npu.recovery_a3.probes import TimingFinder

    sys.meta_path.insert(0, TimingFinder)
