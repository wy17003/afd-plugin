# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Cross-generation capability promotion and deadline isolation on real A3 services."""

import asyncio
import json
import socket
import time
from uuid import uuid4

import httpx

from tests.e2e.case import CaseEnvironment
from tests.e2e.recovery.config import Profile
from tests.e2e.recovery.recovery import (
    POLL_INTERVAL,
    REQUEST,
    STREAM_TIMEOUT,
    Services,
    group_members,
    require,
    save,
)

CONTROL_TIMEOUT = 60
OBSERVATION_GRACE = 60
LONG_CONTEXT = 32768
PROMPT_AND_DRAFT_RESERVE = 128


class LongPreparation(Profile):
    """Size one request to outlive loading the replacement TP domain."""

    def command(self, env, slot, port, change=None):
        cmd = super().command(env, slot, port, change)
        cmd[cmd.index("--max-model-len") + 1] = str(LONG_CONTEXT)
        return cmd


class LongPreparationServices(Services):
    """A task represents exactly one SSE request, including its terminal abort."""

    async def stream(self, client, name, first, path, index):
        payload = dict(
            REQUEST,
            stream=True,
            ignore_eos=True,
            max_tokens=LONG_CONTEXT - PROMPT_AND_DRAFT_RESERVE,
        )
        completion_id = None
        reason = None
        async with client.stream(
            "POST",
            self.url(name, "/v1/completions"),
            json=payload,
            timeout=STREAM_TIMEOUT,
        ) as response:
            response.raise_for_status()
            with (path / f"{name}-{index}.sse").open("w") as log:
                async for line in response.aiter_lines():
                    log.write(line + "\n")
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        if first.is_set() and reason == "abort":
                            return
                        break
                    chunk = json.loads(line[6:])
                    if completion_id is None:
                        completion_id = chunk["id"]
                    if not completion_id or chunk["id"] != completion_id:
                        raise AssertionError(f"{name}: stream changed completion ID")
                    for choice in chunk["choices"]:
                        if reason is not None:
                            raise AssertionError(f"{name}: output after {reason}")
                        if choice.get("token_ids") or choice.get("text"):
                            first.set()
                        reason = choice.get("finish_reason")
                        if reason not in (None, "abort"):
                            raise AssertionError(f"{name}: stream ended with {reason}")
        raise AssertionError(f"{name}: expected tokens, abort and [DONE] on one stream")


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


async def promote(stage, services, record):
    env = services.env
    cold = services.path / "cold"
    cold.mkdir(parents=True)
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
            if (
                await services.answers(client, path) != baseline
                or services.identities() != before
            ):
                raise AssertionError(f"Changed output or process identity: {path}")
            record["completed"].append(victims)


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
