# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One-off A3 isolation check: remove F1 and deliberately omit its replacement."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from uuid import uuid4

import httpx

from tests.e2e.cancellation import cancellable_run
from tests.e2e.case import CaseEnvironment
from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery.cases import Stage, describe
from tests.e2e.recovery.config import Profile
from tests.e2e.recovery.recovery import POLL_INTERVAL, REQUEST, Services, require, save

CONTROL_TIMEOUT = 60
OBSERVATION_GRACE = 60
SCENARIO = "missing-ffn"


async def isolate(env: CaseEnvironment, services: Services, report: dict) -> None:
    path = services.path
    cold = path / "cold"
    cold.mkdir(parents=True)
    async with httpx.AsyncClient(trust_env=False) as client:
        services.start(tuple(services.slots), cold, env.afd_port)
        before = await services.ready(
            client, cold, time.monotonic() + env.startup_timeout
        )
        await services.answers(client, cold)
        change = str(uuid4())
        with socket.socket() as check:
            check.bind((env.afd_host, env.afd_port + 1))
        deadline = time.monotonic() + CONTROL_TIMEOUT
        await services.inject(("F1",), before, deadline)
        survivors = {n: before[n] for n in services.processes}
        targets = {
            n: {
                "change_id": change,
                "target": services.profile.target(
                    services.slots[n], env.afd_host, env.afd_port + 1
                ),
            }
            for n in survivors
        }
        report.update(change_id=change, targets=targets)
        await asyncio.gather(
            *(services.notify(client, n, targets[n], deadline) for n in survivors)
        )
        failed = {"change_id": change, "status": "failed"}
        pending = {"change_id": change, "status": "pending"}
        history: list[dict] = []
        report["transitions"] = history
        terminal: set[str] = set()
        while True:
            if time.monotonic() >= deadline + OBSERVATION_GRACE:
                raise TimeoutError("Missing explicit failed status from survivors")
            if services.identities() != survivors:
                raise AssertionError("Survivor identity changed")
            states = {}
            for name in survivors:
                status = await client.get(services.url(name, f"/afd/changes/{change}"))
                if status.json() == failed:
                    require(status, 200, failed)
                    terminal.add(name)
                else:
                    if name in terminal:
                        raise AssertionError(f"{name} left failed state")
                    require(status, 200, pending)
                states[name] = status.json()["status"]
                if services.slots[name].attention:
                    require(
                        await client.post(
                            services.url(name, "/v1/completions"), json=REQUEST
                        ),
                        503,
                        "AFD service paused",
                    )
            if not history or states != history[-1]:
                history.append(states)
                save(path / "transitions.json", history)
            if len(terminal) == len(survivors):
                break
            await asyncio.sleep(POLL_INTERVAL)
        for name in survivors:
            require(
                await client.post(
                    services.url(name, "/afd/topology"), json=targets[name]
                ),
                200,
                failed,
            )
            require(
                await client.get(services.url(name, f"/afd/changes/{change}")),
                200,
                failed,
            )
            if services.slots[name].attention:
                require(
                    await client.post(
                        services.url(name, "/v1/completions"), json=REQUEST
                    ),
                    503,
                    "AFD service paused",
                )
        if services.identities() != survivors:
            raise AssertionError("Survivor restarted during terminal replay")
        report["isolated"] = sorted(terminal)


def main() -> None:
    _, env, preview = parse_case_environment((SCENARIO,))
    profile = Profile(
        SCENARIO,
        tp=2,
        attention_graph="FULL_DECODE_ONLY",
        ffn_graph=True,
        timeout=CONTROL_TIMEOUT,
    )
    plan = describe((Stage(profile, (("F1",),)),), env)
    report: dict = {
        "configuration": plan,
        "case_id": SCENARIO,
        "replace": False,
        "acceptance_passed": False,
    }
    if preview:
        print(json.dumps(report, indent=2))
        return
    env.output_path.mkdir(parents=True, exist_ok=False)
    services = Services(env, profile, uuid4().hex)
    report["cleanup"] = services.cleanup
    try:
        with cancellable_run(services.close):
            asyncio.run(isolate(env, services, report))
        report["acceptance_passed"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save(env.output_path / "run.json", report)


if __name__ == "__main__":
    main()
