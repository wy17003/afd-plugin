# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""运行正式服务测试，实时显示阶段并核对两代业务执行证据。"""

import re
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery import cases
from tests.e2e.recovery.recovery import POLL_INTERVAL, Services, save
from tests.npu.recovery_a3.scenarios import ADVANCED

PROOF = re.compile(r"AFD_PROOF epoch=(\d+) rank=(\d+) feature=(\w+)")
ERROR = re.compile(r"Traceback|\bERROR\b|\w+Error:|(?<![.\d])507\d{3}\b")
STAGES = re.compile(r"AFD (?:retirement|replacement|probe) change=\S+.*")
MAX_ERRORS = 3


class Observed(Services):
    phase = "启动"

    def start(self, names, path, port, change=None):
        self.phase = "替代实例启动" if change else "冷启动"
        if not change:
            self.logs = {}
            self.epoch = None
        self.logs.update({name: path / f"{name}.log" for name in names})
        super().start(names, path, port, change)

    async def ready(self, client, path, deadline, change=None):
        self.phase = "重建和验证" if change else "冷启动就绪"
        return await super().ready(client, path, deadline, change)

    async def inject(self, victims, before, deadline):
        self.phase = "身份检查与注入"
        await super().inject(victims, before, deadline)
        self.phase = "存活端暂停"

    async def answers(self, client, path):
        self.phase = "冷启动基线" if self.epoch is None else "恢复后业务验证"
        answers = await super().answers(client, path)
        if any(
            not text.lstrip().startswith("42")
            for outputs in answers.values()
            for text, _, _ in outputs
        ):
            raise AssertionError(f"{self.phase} 算术结果异常，检查 {path}/*.json")
        self.check_execution(path)
        self.phase = "并发请求与故障准备" if path.name == "cold" else "比对与清理"
        return answers

    def check_execution(self, path):
        profile = self.profile
        expected = {
            key
            for key, enabled in {
                "model": True,
                "dbo": profile.dbo,
                "sp": profile.sp,
                "target_replay": profile.attention_graph,
                "proposal": profile.draft,
                "draft_replay": profile.draft == "graph",
            }.items()
            if enabled
        }
        epochs: set[int] = set()
        proofs = {}
        for name, log in self.logs.items():
            slot = self.slots[name]
            records = PROOF.findall(log.read_text(errors="replace"))
            proofs[name] = records
            if slot.attention and profile.async_scheduling:
                generation = int(self.epoch is not None and log.parent.name == "cold")
                if not any(
                    k == "async" and int(e) == generation for e, _, k in records
                ):
                    raise AssertionError(
                        f"{log}: 缺少第 {generation} 代多请求在途 Future"
                    )
            required = (
                expected
                if slot.attention
                else ({"ffn_replay"} if profile.ffn_graph else set())
            )
            if not slot.attention and (profile.ffn_graph or profile.draft):
                required.add("W8A8" if profile.name == "w8a8" else "W4A8")
            start = (
                slot.offset * profile.tp
                if slot.attention
                else profile.attention_ranks + slot.offset
            )
            for feature in required:
                hits = [
                    (int(e), int(r))
                    for e, r, k in records
                    if k == feature and int(e) != self.epoch
                ]
                epochs.update(e for e, _ in hits)
                ranks = {r for _, r in hits}
                # A DP load balancer need not dispatch this workload to every
                # replica. Require all TP ranks of at least one real replica.
                width = slot.tp if slot.attention else len(slot.devices)
                if not any(
                    set(range(i, i + width)) <= ranks
                    for i in range(start, start + len(slot.devices), width)
                ):
                    raise AssertionError(f"{log}: {feature} 执行证据不足 ranks={ranks}")
        if len(epochs) != 1:
            raise AssertionError(f"业务证据未指向同一新 CAM 会话: {epochs}")
        self.epoch = epochs.pop()
        save(path / "proof.json", {"epoch": self.epoch, "records": proofs})
        print(
            f"{self.phase} 特性核验通过 epoch={self.epoch}，证据 {path}/proof.json",
            flush=True,
        )

    def monitor(self, stop):
        offsets: dict[Path, int] = {}
        errors: dict[Path, int] = {}
        seen = set()
        while True:
            for log in self.path.glob("*/*.log"):
                with log.open("rb") as stream:
                    stream.seek(offsets.get(log, 0))
                    for raw in stream:
                        if not raw.endswith(b"\n"):
                            break
                        offsets[log] = stream.tell()
                        line = raw.decode(errors="replace").strip()
                        if "AFD_PROOF " in line:
                            print(
                                log.stem, line[line.index("AFD_PROOF ") :], flush=True
                            )
                        elif match := STAGES.search(line):
                            key = (log, re.sub(r"rank=\d+|deadline=\S+", "", match[0]))
                            if key not in seen:
                                seen.add(key)
                                print(log.stem, match[0], flush=True)
                        elif ERROR.search(line) and errors.get(log, 0) < MAX_ERRORS:
                            errors[log] = errors.get(log, 0) + 1
                            print(f"[{self.phase}] {log}: {line[-400:]}", flush=True)
            if stop.is_set():
                return
            stop.wait(POLL_INTERVAL)


async def monitored(stage, services, record):
    stop = Event()
    watcher = Thread(target=services.monitor, args=(stop,), daemon=True)
    watcher.start()
    try:
        return await services_execute(stage, services, record)
    except BaseException as exc:
        print(
            f"失败阶段={services.phase} {exc}，原始日志 {services.path}/*/*.log",
            flush=True,
        )
        raise
    finally:
        stop.set()
        watcher.join()


if __name__ == "__main__":
    scenario, env, preview = parse_case_environment(tuple(ADVANCED))
    services_execute = cases.execute
    with (
        patch.object(cases, "Services", Observed),
        patch.object(cases, "execute", monitored),
    ):
        cases.run(scenario, ADVANCED[scenario], env, preview)
