# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise experimental FFN MP and unchanged controls with the formal A3 driver."""

from __future__ import annotations

import asyncio
import json
import time
from uuid import uuid4

import httpx

from tests.e2e.cancellation import cancellable_run
from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery.cases import DECODE, Stage, describe
from tests.e2e.recovery.config import FFN_RANKS
from tests.e2e.recovery.recovery import require, save
from tests.npu.recovery_a3.special import (
    CONTROL_TIMEOUT,
    MP_OPT_IN,
    A3Profile,
    A3Services,
    change_without_replacement,
)
from tests.npu.recovery_a3.verify import main as audit

CASES = (
    (
        "mp-dbo-async",
        Stage(
            A3Profile(
                "tp2",
                tp=2,
                mp_at="cold",
                mp_trial=True,
                dbo=True,
                async_scheduling=True,
                ffn_graph=True,
            ),
            (("A1",),),
        ),
    ),
    (
        "mp-push-sp",
        Stage(
            A3Profile(
                "tp2",
                tp=2,
                mp_at="cold",
                mp_trial=True,
                sp=True,
                attention_graph=DECODE,
                ffn_graph=True,
            ),
            ((),),  # One in-place change; no process is a fault victim.
        ),
    ),
    (
        "mp-dspark-tp2",
        Stage(
            A3Profile(
                "tp2",
                tp=2,
                mp_at="cold",
                mp_trial=True,
                dspark=True,
                attention_graph=DECODE,
                ffn_graph=True,
            ),
            (("A1",),),
        ),
    ),
    (
        "mp-pull-tp2",
        Stage(
            A3Profile("tp2", tp=2, mp_at="cold", mp_trial=True, pull=True), (("A1",),)
        ),
    ),
    (
        "promotion",
        Stage(
            A3Profile("tp1", mp_at="cold"),
            (("F0",), ("A1",), ("F1",)),
            stream_last=True,
        ),
    ),
    (
        "pull-tp2",
        Stage(A3Profile("tp2", tp=2, pull=True), (("A1",), ("F1",)), stream_last=True),
    ),
    ("push-multi", Stage(A3Profile("tp2", tp=2), (("A1", "F1"),), stream_last=True)),
    (
        "mp-survivor",
        Stage(A3Profile("tp1", mp_at="cold", mp_trial=True), (("A1",),)),
    ),
    (
        "uni-to-mp",
        Stage(A3Profile("tp1", mp_at="replacement", mp_trial=True), (("F0",), ("A1",))),
    ),
    (
        "online-timeout",
        Stage(
            A3Profile("tp1", timeout=CONTROL_TIMEOUT, abort_on_shutdown=True),
            (("A1",),),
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
        if services.profile.mp_at == "cold" and not services.profile.mp_trial:
            # With the switch off this group's FFN MP must veto online work.
            # A rejected UUID must not be registered as an active change.
            change = str(uuid4())
            body = dict(
                change_id=change,
                pause=False,
                target=services.profile.target(
                    services.slots["A0"], env.afd_host, env.afd_port + 1
                ),
            )
            reply = await client.post(services.url("A0", "/afd/topology"), json=body)
            query = await client.get(services.url("A0", f"/afd/changes/{change}"))
            save(
                cold / "online-denied.json",
                dict(
                    change_id=change,
                    code=reply.status_code,
                    body=reply.json(),
                    query_code=query.status_code,
                    query=query.json(),
                ),
            )
            require(reply, 409, "online preparation unavailable")
            require(query, 404, "Unknown AFD change")
        for index, victims in enumerate(record["replacements"], 1):
            path = services.path / f"{index}-{'-'.join(victims) or 'rotate'}"
            if not record["replace"]:
                before = await change_without_replacement(
                    client, services, before, baseline, path, victims
                )
                if victims:
                    record["isolated"] = sorted(services.processes)
                    return
            else:
                online = victims == record["online_replacement"]
                before = await services.replace(
                    client,
                    before,
                    victims,
                    path,
                    env.afd_port + index,
                    streaming=record["stream_last"]
                    and index == len(record["replacements"]),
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
    required = stage.profile.attention_ranks + FFN_RANKS
    if len(env.devices) != required or (
        tuple(sorted(set(env.devices), key=int)) != env.devices
    ):
        raise ValueError(f"Expected {required} distinct ascending DIEs")
    record = config[0]
    # Match by victims, including the empty set for the SP rotation.
    del record["online_first"]
    record.update(
        replace=name not in ("online-timeout", "mp-push-sp"),
        online_replacement=("A1",) if ("A1",) in stage.replacements else (),
        environment={MP_OPT_IN: "1" if record["profile"]["mp_trial"] else "0"},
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
