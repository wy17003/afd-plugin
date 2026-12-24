# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""只验证正常关停。TP1 UniProc 的每个 EngineCore 即一个实际 Worker。"""

import asyncio
import json
import re
import time
from unittest.mock import patch

from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery import cases
from tests.e2e.recovery.config import Profile
from tests.e2e.recovery.recovery import Services, save

PULL_TIMEOUT = 240
PROBE = re.compile(
    r"AFD probe change=(\S+) rank=(\d+) execution=eager deadline=([\d.]+)"
)
EXIT = re.compile(r"AFD_EXIT pid=(\d+) stage=(\w+) at=([\d.]+)")
REAP = re.compile(r"AFD_REAP parent=(\d+) child=(\d+) code=(-?\d+)")


class ShutdownServices(Services):
    def start(self, names, path, port, change=None):
        if change is None:
            self.logs = {}
            self.deadline = 0.0
            self.ready_to_stop = False
        self.logs.update({name: path / f"{name}.log" for name in names})
        super().start(names, path, port, change)

    async def answers(self, client, path):
        results = await super().answers(client, path)
        if self.profile.pull:
            if path.name == "cold":
                return results
            change = json.loads((path / "targets.json").read_bytes())["A0"]["change_id"]
            budgets = {
                int(rank): float(deadline)
                for log in self.logs.values()
                for uuid, rank, deadline in PROBE.findall(
                    log.read_text(errors="replace")
                )
                if uuid == change
            }
            if set(budgets) != set(range(len(self.env.devices))):
                raise AssertionError(f"缺少本轮 Worker probe: {budgets}")
            self.deadline = max(budgets.values())
            print(
                f"全部 probe 通过，等到最晚原期限 {self.deadline} 之后再关停",
                flush=True,
            )
            while time.monotonic() <= self.deadline:
                await asyncio.sleep(max(0, self.deadline - time.monotonic()))
            save(path / "deadlines.json", budgets)
        self.before_stop = self.identities()
        self.ready_to_stop = True
        return results

    def close(self):
        super().close()
        if not self.ready_to_stop:
            return
        if self.cleanup["forced"]:
            raise AssertionError(f"发生强制清理: {self.cleanup}")
        for name, log in self.logs.items():
            text = log.read_text(errors="replace")
            if (
                "force killing remaining" in text
                or "Retain fenced or active Push" in text
            ):
                raise AssertionError(f"强制终止或活跃会话关停错误: {log}")
            ids = self.before_stop[name]
            leader = ids["leader"][0]
            exits = EXIT.findall(text)
            reaped = {
                int(pid): int(code)
                for parent, pid, code in REAP.findall(text)
                if int(parent) == leader
            }
            expected = ["released"]
            if not self.slots[name].attention:
                if not self.profile.pull:
                    expected = ["active_dr", "drained", "released"]
                expected.append("ffn_returned")
            for pid in ids["workers"]:
                stages = [
                    stage
                    for p, stage, at in exits
                    if int(p) == pid and float(at) > self.deadline
                ]
                code = reaped.get(pid)
                print(
                    f"{name} pid={pid} 关停={stages} 退出码={code} 日志={log}",
                    flush=True,
                )
                if stages != expected or code != 0:
                    raise AssertionError(f"{name} Worker {pid} 未确认正常退出: {log}")
        print("所有 Worker 均完成关停，父进程确认退出码为 0", flush=True)


if __name__ == "__main__":
    scenario, env, preview = parse_case_environment(("shutdown-pull", "shutdown-push"))
    stage = (
        cases.Stage(Profile("pull", pull=True, timeout=PULL_TIMEOUT), (("A1",),))
        if scenario == "shutdown-pull"
        else cases.Stage(Profile("push"))
    )
    with patch.object(cases, "Services", ShutdownServices):
        cases.run(scenario, (stage,), env, preview)
