# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise global DP without recovery and the final FFN MP transition."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from uuid import uuid4

import httpx

from tests.e2e.cancellation import cancellable_run
from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery.cases import Stage, describe
from tests.e2e.recovery.config import FFN_RANKS
from tests.e2e.recovery.recovery import require, save
from tests.npu.recovery_a3.special import A3Profile, A3Services
from tests.npu.recovery_a3.verify import audit

# 41316d12, global cold start, W4A8 MTP, tests.e2e.recovery.recovery.REQUEST.
# Serialize (text, token_ids, finish_reason) exactly as Services.answers returns it.
REFERENCE = "87c6d4aecdac6094c6f467a608fb9d4b6fb0d3a2a6f97a95a7b54473403a9a04"

CASES = {
    "legacy-push-graph": Stage(
        A3Profile("global", global_dp=True, recovery=False, ffn_graph=True)
    ),
    "legacy-pull": Stage(
        A3Profile("global", global_dp=True, recovery=False, pull=True)
    ),
    "uni-to-mp": Stage(A3Profile("tp1"), (("F0",), ("A1",))),
}


async def drive(services: A3Services, record: dict) -> None:
    env = services.env
    cold = services.path / "cold"
    cold.mkdir(parents=True)

    async def record_control(response: httpx.Response) -> None:
        request = response.request
        if request.url.path != "/afd/topology" and response.status_code != 503:
            return
        await response.aread()
        entry = dict(
            url=str(request.url),
            request=request.content.decode(),
            code=response.status_code,
            response=response.text,
        )
        with (services.path / "control.jsonl").open("a") as log:
            log.write(json.dumps(entry) + "\n")

    async with httpx.AsyncClient(
        trust_env=False, event_hooks={"response": [record_control]}
    ) as client:
        services.start(tuple(services.slots), cold, env.afd_port)
        before = await services.ready(
            client, cold, time.monotonic() + env.startup_timeout
        )
        baseline = await services.answers(client, cold)
        # The first entry on each Attention endpoint is the single-prompt case.
        fingerprints = {
            name: hashlib.sha256(json.dumps(answers[0]).encode()).hexdigest()
            for name, answers in baseline.items()
        }
        save(cold / "reference.json", {"expected": REFERENCE, "actual": fingerprints})
        if set(fingerprints.values()) != {REFERENCE}:
            raise AssertionError("Cold output differs from the A3 global DP reference")
        if services.identities() != before:
            raise AssertionError("Service restarted during cold requests")
        if not services.profile.recovery:
            repeat = services.path / "repeat"
            repeat.mkdir()
            for name in services.slots:
                response = await client.post(
                    services.url(name, "/afd/topology"), json={}
                )
                require(response, 404, "Not Found")
            if (
                await services.answers(client, repeat) != baseline
                or services.identities() != before
            ):
                raise AssertionError("Legacy output or process identity changed")
            return
        for index, victims in enumerate(record["replacements"], 1):
            path = services.path / f"{index}-{'-'.join(victims)}"
            before = await services.replace(
                client,
                before,
                victims,
                path,
                env.afd_port + index,
                streaming=False,
                online_baseline={"A0": baseline["A0"]} if index == 2 else None,
            )
            if (
                await services.answers(client, path) != baseline
                or services.identities() != before
            ):
                raise AssertionError(f"Changed output or process identity: {path}")
            record["completed"].append(victims)


def main() -> None:
    name, env, preview = parse_case_environment(tuple(CASES))
    stage = CASES[name]
    config = describe((stage,), env)
    required = stage.profile.attention_ranks + FFN_RANKS
    if len(env.devices) != required or (
        tuple(sorted(set(env.devices), key=int)) != env.devices
    ):
        raise ValueError(f"Expected {required} distinct ascending DIEs")
    record = config[0]
    del record["online_first"]
    record["online_round"] = 2 if stage.profile.recovery else None
    if preview:
        slots = {slot.name: slot for slot in stage.profile.layout(env)}
        record["replacement_commands"] = [
            stage.profile.command(env, slots[name], env.afd_port + index, str(uuid4()))
            for index, victims in enumerate(stage.replacements, 1)
            for name in victims
        ]
        print(json.dumps(config, indent=2))
        return
    env.output_path.mkdir(parents=True, exist_ok=False)
    services = A3Services(env, stage.profile, uuid4().hex)
    record.update(completed=[], cleanup=services.cleanup)
    report = dict(case_id=name, configuration=config, acceptance_passed=False)
    try:
        with cancellable_run(services.close):
            asyncio.run(drive(services, record))
            record["functional_checks"] = "passed"
        report["full_ffn_forced"] = audit(services.path, record)
        if services.cleanup["errors"] or services.cleanup["forced"]:
            raise AssertionError(f"Outer cleanup was not clean: {services.cleanup}")
        record["status"] = "passed"
        report["acceptance_passed"] = True
        print(f"{name} completed; FULL FFN reaping: {report['full_ffn_forced']}")
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        save(env.output_path / "run.json", report)


if __name__ == "__main__":
    main()
