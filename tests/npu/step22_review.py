# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Temporary A3 review: change the negotiated capability before push-eager."""

import asyncio
import json
import re
import time
from pathlib import Path
from uuid import uuid4

import httpx

from tests.e2e.cancellation import cancellable_run
from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery.cases import SCENARIOS, Stage, describe, execute
from tests.e2e.recovery.config import Profile
from tests.e2e.recovery.recovery import Services, group_members, require, save


class MixedStart(Profile):
    def command(self, env, slot, port, change=None):
        cmd = super().command(env, slot, port, change)
        if slot.name == "F0" and change is None:
            cmd[cmd.index("--distributed-executor-backend") + 1] = "mp"
        return cmd


class PromotionServices(Services):
    def identities(self):
        # The regular TP1 suite assumes workers run inside EngineCore. Require
        # separate F0 processes only at cold start, then verify their removal.
        result = super().identities()
        for name, proc in self.processes.items():
            workers = {
                pid: start
                for pid, (start, title) in group_members(proc.pid).items()
                if "::Worker" in title
            }
            mp = self.generations[name] == "F0-cold"
            if len(workers) != (self.slots[name].dp if mp else 0):
                raise AssertionError(f"Unexpected workers for {name}: {workers}")
            if mp:
                result[name]["workers"] = workers
        return result


def check_order(path: Path, logs: dict, victims, expected: list[str]) -> None:
    targets = json.loads((path / "targets.json").read_bytes())
    changes = {target["change_id"] for target in targets.values()}
    (change,) = changes
    evidence = {}
    for name, log in logs.items():
        if name in victims:
            continue
        evidence[name] = re.findall(
            rf"AFD change={change} stage=(admission_closed|candidate|ready)\b"
            r"(?: epoch=(\d+))?",
            log.read_text(errors="replace"),
        )
    save(path / "order.json", evidence)
    epochs = {
        epoch
        for rows in evidence.values()
        for stage, epoch in rows
        if stage == "candidate"
    }
    if any([stage for stage, _ in rows] != expected for rows in evidence.values()):
        raise AssertionError(f"Incorrect survivor order: {evidence}")
    if "candidate" in expected and (len(epochs) != 1 or "" in epochs or "0" in epochs):
        raise AssertionError(f"Inconsistent candidate epochs: {evidence}")
    for name in victims:
        logs[name] = path / f"{name}.log"


async def promote(stage, services, record):
    env = services.env
    cold = services.path / "cold"
    cold.mkdir(parents=True)
    logs = {name: cold / f"{name}.log" for name in services.slots}
    async with httpx.AsyncClient(trust_env=False) as client:
        services.start(tuple(services.slots), cold, env.afd_port)
        before = await services.ready(
            client, cold, time.monotonic() + env.startup_timeout
        )
        baseline = await services.answers(client, cold)
        # Prove that an otherwise valid online request is rejected by the old
        # group. No fault is injected until the rejection has been confirmed.
        change = str(uuid4())
        body = dict(
            change_id=change,
            pause=False,
            target=stage.profile.target(
                services.slots["A0"], env.afd_host, env.afd_port + 1
            ),
        )
        reply = await client.post(services.url("A0", "/afd/topology"), json=body)
        save(
            cold / "online-denied.json", dict(code=reply.status_code, body=reply.json())
        )
        require(reply, 409, "online preparation unavailable")
        require(
            await client.get(services.url("A0", f"/afd/changes/{change}")),
            404,
            "Unknown AFD change",
        )

        for index, victims in enumerate(stage.replacements, 1):
            path = services.path / f"{index}-{'-'.join(victims)}"
            online = victims == ("A1",)
            before = await services.replace(
                client,
                before,
                victims,
                path,
                env.afd_port + index,
                streaming=stage.stream_last and index == len(stage.replacements),
                online_baseline={"A0": baseline["A0"]} if online else None,
            )
            order = ["admission_closed", "ready"]
            if index > 1:
                order.insert(0 if online else 1, "candidate")
            check_order(path, logs, victims, order)
            if (
                await services.answers(client, path) != baseline
                or services.identities() != before
            ):
                raise AssertionError(f"Changed output or process identity: {path}")
            record["completed"].append(victims)


def main():
    selection, env, preview = parse_case_environment(("all", "tp1", "tp2"))
    tp1, tp2 = dict(SCENARIOS)["push-eager"]
    promotion = Stage(
        MixedStart("tp1"), (("F0",), *tp1.replacements), stream_last=tp1.stream_last
    )
    stages = {"all": (promotion, tp2), "tp1": (promotion,), "tp2": (tp2,)}[selection]
    records = describe(stages, env)
    if promotion in stages:
        records[0]["online_replacement"] = ["A1"]
    if preview:
        print(json.dumps(records, indent=2))
        return
    env.output_path.mkdir(parents=True, exist_ok=False)
    report: dict = dict(
        selection=selection, configuration=records, acceptance_passed=False
    )
    try:
        for stage, record in zip(stages, records, strict=True):
            cls = PromotionServices if stage is promotion else Services
            services = cls(env, stage.profile, uuid4().hex)
            record.update(completed=[], cleanup=services.cleanup)
            with cancellable_run(services.close):
                drive = promote if stage is promotion else execute
                asyncio.run(drive(stage, services, record))
                if stage is tp2:
                    logs = {
                        n: services.path / "cold" / f"{n}.log" for n in services.slots
                    }
                    check_order(
                        services.path / "1-A1-F1",
                        logs,
                        ("A1", "F1"),
                        ["admission_closed", "candidate", "ready"],
                    )
            if services.cleanup["forced"] or record["completed"] != list(
                stage.replacements
            ):
                raise AssertionError(
                    f"Incomplete run or forced cleanup: {stage.profile.name}"
                )
            record["status"] = "passed"
        report["acceptance_passed"] = True
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        save(env.output_path / "run.json", report)


if __name__ == "__main__":
    main()
