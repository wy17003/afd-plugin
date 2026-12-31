# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Check global launches, live MP worker identities and streaming terminals."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

from tests.e2e.case import CaseEnvironment
from tests.e2e.recovery.config import Profile, Slot
from tests.e2e.recovery.recovery import (
    REQUEST,
    STREAM_TIMEOUT,
    Services,
    group_members,
    save,
)

PROMPT_RESERVE = 128
PROCESS = r"\((?:Worker|EngineCore)\S* pid=(\d+)\) [^\n]*?"
STARTUP = (
    PROCESS + r"CAM version=v1 role=(attention|ffn) rank=(\d+) "
    r"backend=native mode=native dispatch=dynamicQuant=1 transport=(PUSH|PULL)\b"
)


@dataclass(frozen=True)
class A3Profile(Profile):
    """Use the existing global layout or replace F0 with a local MP executor."""

    def command(
        self, env: CaseEnvironment, slot: Slot, port: int, change: str | None = None
    ) -> list[str]:
        cmd = super().command(env, slot, port, change)
        if not self.recovery:
            # Exercise a pre-recovery launch with no new fields or rank offsets.
            config = json.loads(cmd[-1])
            del config["afd"]["control_timeout_s"]
            cmd[-1] = json.dumps(config)
        elif slot.name == "F0" and change:
            cmd[cmd.index("--distributed-executor-backend") + 1] = "mp"
        return cmd


class A3Services(Services):
    profile: A3Profile
    f0_log: Path

    def start(
        self, names: tuple[str, ...], path: Path, port: int, change: str | None = None
    ) -> None:
        if "A0" in names:
            args = self.profile.command(self.env, self.slots["A0"], port, change)
            self.context_length = int(args[args.index("--max-model-len") + 1])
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
            if name != "F0" or generation != "replacement":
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
            max_tokens=self.context_length - PROMPT_RESERVE,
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
