# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Trace real child wait statuses only inside the two shutdown test services."""

import os
import sys

if sys.platform == "linux" and os.environ.get("AFD_E2E_PROCESS_ROLE"):
    _waitpid = os.waitpid

    def trace_waitpid(pid, options):
        child, status = _waitpid(pid, options)
        if child > 0 and (os.WIFEXITED(status) or os.WIFSIGNALED(status)):
            code = os.waitstatus_to_exitcode(status)
            line = f"AFD_REAP parent={os.getpid()} child={child} code={code}\n"
            os.write(1, line.encode())
        return child, status

    os.waitpid = trace_waitpid
