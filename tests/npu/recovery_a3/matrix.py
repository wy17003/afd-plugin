# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A3 only: two MP cutover cases and a missing online Attention replacement."""

from __future__ import annotations

import asyncio
import json
import time
from uuid import uuid4

import httpx

from tests.e2e.cancellation import cancellable_run
from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery.cases import Stage, describe
from tests.e2e.recovery.config import ATTENTION_REPLICAS, FFN_RANKS
from tests.e2e.recovery.recovery import save
from tests.npu.recovery_a3.special import (
    CONTROL_TIMEOUT,
    MP_OPT_IN,
    A3Profile,
    A3Services,
    isolate,
)
from tests.npu.recovery_a3.verify import main as audit

CASES = (
    (
        "mp-survivor",
        Stage(A3Profile("tp1", mp_at="cold"), (("A1",),), online_first=True),
    ),
    ("uni-to-mp", Stage(A3Profile("tp1", mp_at="replacement"), (("F0",), ("A1",)))),
    (
        "online-timeout",
        Stage(
            A3Profile("tp1", timeout=CONTROL_TIMEOUT, abort_on_shutdown=True),
            (("A1",),),
            online_first=True,
        ),
    ),
)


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
        if services.identities() != before:
            raise AssertionError("Service restarted during cold requests")
        for index, victims in enumerate(record["replacements"], 1):
            path = services.path / f"{index}-{'-'.join(victims)}"
            if not record["replace"]:
                await isolate(client, services, before, baseline, path)
                record["isolated"] = sorted(services.processes)
                return
            online = victims == record["online_replacement"]
            before = await services.replace(
                client,
                before,
                victims,
                path,
                env.afd_port + index,
                streaming=online,
                online_baseline={"A0": baseline["A0"]} if online else None,
            )
            if (
                await services.answers(client, path) != baseline
                or services.identities() != before
            ):
                raise AssertionError(f"Changed output or process identity: {path}")
            record["completed"].append(victims)


def main() -> None:
    cases = dict(CASES)
    name, env, preview = parse_case_environment(tuple(cases))
    stage = cases[name]
    config = describe((stage,), env)
    if len(env.devices) != ATTENTION_REPLICAS + FFN_RANKS or (
        tuple(sorted(set(env.devices), key=int)) != env.devices
    ):
        raise ValueError("Expected six distinct ascending DIEs")
    record = config[0]
    # The formal Stage can only mark the first fault online; here it is
    # always A1, including the second round after UniProc -> MP.
    del record["stream_last"], record["online_first"]
    record.update(
        replace=name != "online-timeout",
        online_replacement=("A1",),
        environment={MP_OPT_IN: "1" if record["profile"]["mp_at"] else "0"},
    )
    if preview:
        print(json.dumps(config, indent=2))
        return
    env.output_path.mkdir(parents=True, exist_ok=False)
    services = A3Services(env, stage.profile, uuid4().hex)
    record.update(completed=[], cleanup=services.cleanup)
    report = dict(case_id=name, configuration=config, acceptance_passed=False)
    try:
        with cancellable_run(services.close):
            asyncio.run(drive(services, record))
        record["status"] = "passed"
        report["acceptance_passed"] = True
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        save(env.output_path / "run.json", report)
    audit(name, env.output_path)


if __name__ == "__main__":
    main()
