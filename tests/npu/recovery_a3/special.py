# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A3 profiles, live MP identities, strict streaming and missing-A1 isolation."""

from __future__ import annotations

import asyncio
import json
import re
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

import httpx

from tests.e2e.case import NPU_ASYNC_TERMINATION_TIMEOUT_S, CaseEnvironment
from tests.e2e.process_utils import terminate_process_groups
from tests.e2e.recovery.config import Profile, Slot
from tests.e2e.recovery.recovery import (
    POLL_INTERVAL,
    REAP_TIMEOUT,
    REQUEST,
    STREAM_TIMEOUT,
    Services,
    group_members,
    require,
    save,
)

CONTROL_TIMEOUT = 60
OBSERVATION_GRACE = 30
DEFAULT_CONTEXT = 4096
LONG_CONTEXT = 32768
PROMPT_AND_DRAFT_RESERVE = 128
DBO_MAX_SEQS = 8  # Four live SSE requests plus the largest pending batch.
MP_OPT_IN = "AFD_EXPERIMENTAL_FFN_MP_ONLINE"
PROCESS = r"\((?:Worker|EngineCore)\S* pid=(\d+)\) [^\n]*?"
STARTUP = (
    PROCESS + r"CAM version=v1 role=(attention|ffn) rank=(\d+) "
    r"backend=native mode=native dispatch=dynamicQuant=1 transport=(PUSH|PULL)\b"
)


@dataclass(frozen=True)
class A3Profile(Profile):
    mp_at: Literal["cold", "replacement"] | None = None
    mp_trial: bool = False
    abort_on_shutdown: bool = False

    @property
    def context_length(self) -> int:
        return (
            LONG_CONTEXT
            if self.pull or self.dspark or self.sp or self.dbo
            else DEFAULT_CONTEXT
        )

    def command(
        self, env: CaseEnvironment, slot: Slot, port: int, change: str | None = None
    ) -> list[str]:
        cmd = super().command(env, slot, port, change)
        cmd[cmd.index("--max-model-len") + 1] = str(self.context_length)
        if self.dbo and slot.attention:
            cmd[cmd.index("--max-num-seqs") + 1] = str(DBO_MAX_SEQS)
        if slot.name == "F0" and self.mp_at == ("replacement" if change else "cold"):
            cmd[cmd.index("--distributed-executor-backend") + 1] = "mp"
        if self.abort_on_shutdown and slot.name == "A0":
            # vLLM aborts unfinished scheduler requests on SIGTERM. The worker
            # teardown budget is independent of the request drain timeout.
            cmd[cmd.index("--shutdown-timeout") + 1] = "0"
        return cmd

    def environment(self, env: CaseEnvironment, slot: Slot) -> dict[str, str]:
        settings = super().environment(env, slot)
        settings[MP_OPT_IN] = "1" if self.mp_trial else "0"
        return settings


class A3Services(Services):
    profile: A3Profile
    f0_log: Path

    def close(self) -> None:
        # Only after the isolation assertions: a frontend abort does not
        # stop old device work. Keep both FFNs alive through A0's final step.
        a0 = self.processes.get("A0")
        if not self.profile.abort_on_shutdown or a0 is None or a0.poll() is not None:
            return super().close()
        forced: list[int] = []
        errors: list[str] = []
        try:
            errors = terminate_process_groups(
                [a0],
                termination_timeout_s=NPU_ASYNC_TERMINATION_TIMEOUT_S,
                poll_interval_s=POLL_INTERVAL,
                reap_timeout_s=REAP_TIMEOUT,
                forced_pgids_out=forced,
            )
        finally:
            try:
                super().close()
            finally:
                self.cleanup.setdefault("forced", []).extend(forced)
                self.cleanup.setdefault("errors", []).extend(errors)
        if errors:
            raise RuntimeError("; ".join(errors))

    def start(
        self, names: tuple[str, ...], path: Path, port: int, change: str | None = None
    ) -> None:
        if "F0" in names:
            self.f0_log = path / "F0.log"
        super().start(names, path, port, change)

    def identities(self) -> dict:
        result = super().identities()
        for name, proc in self.processes.items():
            if self.slots[name].tp > 1:
                # The formal driver already requires all distinct TP workers.
                continue
            members = group_members(proc.pid)
            named = {p for p, (_, title) in members.items() if "::Worker" in title}
            generation = (
                "cold" if self.generations[name] == "F0-cold" else "replacement"
            )
            if name != "F0" or self.profile.mp_at != generation:
                if named:
                    raise AssertionError(f"{name}: unexpected MP workers: {named}")
                continue
            # Process titles alone missed F0 in the original cold-start audit.
            # Identify live group members by the PIDs that actually opened CAM.
            startup = re.findall(STARTUP, self.f0_log.read_text(errors="replace"))
            pids = {int(pid) for pid, *_ in startup}
            if (
                len(pids) != self.slots[name].dp
                or not named <= pids <= members.keys()
                or pids.intersection(result[name]["engines"])
                or proc.pid in pids
            ):
                raise AssertionError(
                    f"F0: expected distinct live MP workers: {startup=}, {members=}"
                )
            result[name]["workers"] = {p: members[p][0] for p in sorted(pids)}
        return result

    async def stream(
        self,
        client: httpx.AsyncClient,
        name: str,
        first: asyncio.Event,
        path: Path,
        index: int,
    ) -> None:
        payload = dict(
            REQUEST,
            stream=True,
            ignore_eos=True,
            max_tokens=self.profile.context_length - PROMPT_AND_DRAFT_RESERVE,
        )
        completion_id = None
        aborted = done = False
        tokens = 0
        async with client.stream(
            "POST",
            self.url(name, "/v1/completions"),
            json=payload,
            timeout=STREAM_TIMEOUT,
        ) as response:
            response.raise_for_status()
            if response.status_code != 200 or not response.headers[
                "content-type"
            ].startswith("text/event-stream"):
                raise AssertionError(f"Expected SSE, got {response}")
            with (path / f"{name}-{index}.sse").open("w") as log:
                # Consume through normal HTTP EOF. Returning on [DONE] would
                # mask a second terminal, late token or truncated HTTP body.
                async for line in response.aiter_lines():
                    log.write(line + "\n")
                    if not line or line.startswith(":"):
                        continue
                    if done or not line.startswith("data: "):
                        raise AssertionError(f"Unexpected SSE event: {line}")
                    if line == "data: [DONE]":
                        if not aborted:
                            raise AssertionError("[DONE] before abort")
                        done = True
                        continue
                    chunk = json.loads(line[6:])
                    if completion_id is None:
                        completion_id = chunk["id"]
                    if not completion_id or completion_id != chunk["id"] or aborted:
                        raise AssertionError(
                            "Changed completion ID or data after abort"
                        )
                    (choice,) = chunk["choices"]
                    if choice["index"] != 0 or choice["finish_reason"] not in (
                        None,
                        "abort",
                    ):
                        raise AssertionError(f"Unexpected stream choice: {choice}")
                    aborted = choice["finish_reason"] == "abort"
                    # vLLM may merge already queued deltas into the final chunk.
                    # No data chunk may follow it, even with the same ID.
                    if aborted and not first.is_set():
                        raise AssertionError("Expected live tokens before abort")
                    if choice.get("token_ids"):
                        tokens += len(choice["token_ids"])
                        if not aborted:
                            first.set()
        if not done:
            raise AssertionError("HTTP ended without abort and [DONE]")
        save(
            path / f"{name}-{index}.http.json",
            dict(code=response.status_code, id=completion_id, tokens=tokens, eof=True),
        )


async def change_without_replacement(
    client: httpx.AsyncClient,
    services: A3Services,
    before: dict,
    baseline: dict,
    path: Path,
    victims: tuple[str, ...],
) -> dict:
    """Rotate all SP members in place, or time out with A1 missing."""
    env = services.env
    change = str(uuid4())
    port = env.afd_port + 1
    with socket.socket() as check:
        check.bind((env.afd_host, port))
    path.mkdir()
    save(path / "before.json", before)
    survivors = {n: identity for n, identity in before.items() if n not in victims}
    targets = {
        n: dict(
            change_id=change,
            target=services.profile.target(services.slots[n], env.afd_host, port),
            pause=False,
        )
        for n in survivors
    }
    save(path / "targets.json", targets)
    pending = path / "pending"
    pending.mkdir()
    first = asyncio.Event()
    async with asyncio.TaskGroup() as group:
        stream = group.create_task(services.stream(client, "A0", first, path, 0))
        await asyncio.wait_for(first.wait(), STREAM_TIMEOUT)
        if stream.done():
            raise AssertionError("A0 stream ended before topology change")
        started = time.monotonic()
        deadline = started + services.profile.timeout
        if victims:
            await services.inject(victims, before, deadline)
        await services.notify(client, "A0", targets["A0"], deadline)
        if not victims:
            # Let the MP FFN join preparation. Hold back F1 until a fresh
            # request proves progress; no replacement startup delays cutover.
            await services.notify(client, "F0", targets["F0"], deadline)
        # Only the expected failure needs observation time beyond expiry.
        grace = OBSERVATION_GRACE if victims else 0
        async with asyncio.timeout(deadline - time.monotonic() + grace):
            if await services.answers(client, pending, only="A0") != {
                "A0": baseline["A0"]
            }:
                raise AssertionError("A0 changed output during preparation")
            if victims:
                # Missing A1 keeps the timeout round pending even with both FFNs.
                await asyncio.gather(
                    *(
                        services.notify(client, n, targets[n], deadline)
                        for n in ("F0", "F1")
                    )
                )
            if stream.done():
                raise AssertionError("Stream ended during online preparation")
            first.clear()
            await first.wait()
            status = await client.get(services.url("A0", f"/afd/changes/{change}"))
            save(pending / "status.json", status.json())
            require(status, 200, {"change_id": change, "status": "pending"})
            if stream.done() or services.identities() != survivors:
                raise AssertionError(
                    "Lost active stream or survivor during preparation"
                )
            if victims:
                await asyncio.wait({stream}, timeout=services.profile.timeout)
                await check_failed(client, services, targets, path)
                await stream
            else:
                await services.notify(client, "F1", targets["F1"], deadline)
                await stream
                after = await services.ready(client, path, deadline, change)
                save(path / "elapsed.json", {"seconds": time.monotonic() - started})
                for name, target in targets.items():
                    reply = await client.post(
                        services.url(name, "/afd/topology"), json=target
                    )
                    require(reply, 200, {"change_id": change, "status": "ready"})
                if after != survivors:
                    raise AssertionError("A service restarted during SP cutover")
    after = services.identities()
    save(path / "processes.json", after)
    if after != survivors:
        raise AssertionError("Survivor restarted during terminal replay")
    return after


async def check_failed(
    client: httpx.AsyncClient, services: A3Services, targets: dict, path: Path
) -> None:
    evidence = {}
    for name, target in targets.items():
        change = target["change_id"]
        failed = {"change_id": change, "status": "failed"}
        query = services.url(name, f"/afd/changes/{change}")
        # A0 must already be failed when the old stream ends. FFNs were
        # notified later; only their deadlines can still be outstanding.
        reply = await client.get(query)
        pending = {"change_id": change, "status": "pending"}
        while name != "A0" and reply.json() == pending:
            require(reply, 200, pending)
            await asyncio.sleep(POLL_INTERVAL)
            reply = await client.get(query)
        require(reply, 200, failed)
        replay = await client.post(services.url(name, "/afd/topology"), json=target)
        require(replay, 200, failed)
        require(await client.get(query), 200, failed)
        rejected = await client.post(
            services.url(name, "/v1/completions"), json=REQUEST
        )
        require(rejected, 503, "AFD service paused")
        evidence[name] = {
            "status": reply.json(),
            "replay": [replay.status_code, replay.json()],
            "inference": [rejected.status_code, rejected.json()],
        }
        save(path / "status.json", evidence)
