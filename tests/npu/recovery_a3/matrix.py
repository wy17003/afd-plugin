# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Reuse the shipped recovery driver; add only A3-specific profiles and failures."""

from __future__ import annotations

import asyncio
import json
import math
from uuid import uuid4

from tests.e2e.cancellation import cancellable_run
from tests.e2e.case import CaseEnvironment
from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery.cases import (
    DECODE,
    SCENARIOS,
    Stage,
    describe,
    execute,
    run,
)
from tests.e2e.recovery.config import Profile
from tests.e2e.recovery.recovery import Services, save
from tests.npu.recovery_a3.special import (
    CONTROL_TIMEOUT,
    LongPreparation,
    LongPreparationServices,
    MixedStart,
    PromotionServices,
    isolate,
    promote,
)
from tests.npu.recovery_a3.verify import main as audit


def scenarios() -> dict[str, tuple[Stage, ...]]:
    formal = dict(SCENARIOS)
    tp1, _ = formal["push-eager"]
    return {
        "cold-start": formal["cold-start"][:2],
        "push-multi": (
            Stage(
                Profile("tp2", tp=2),
                (("A0", "A1"), ("F0", "F1"), ("A1", "F1")),
                stream_last=True,
            ),
        ),
        "push-sp": formal["push-sp"],
        "promotion": (
            Stage(MixedStart("tp1"), (("F0",), *tp1.replacements), stream_last=True),
        ),
        "missing-ffn": (
            Stage(
                Profile(
                    "missing-ffn",
                    tp=2,
                    attention_graph=DECODE,
                    ffn_graph=True,
                    timeout=CONTROL_TIMEOUT,
                ),
                (("F1",),),
            ),
        ),
        "dbo-async": (
            Stage(
                Profile("tp2", tp=2, dbo=True, async_scheduling=True, ffn_graph=True),
                (("A1",),),
                stream_last=True,
            ),
        ),
        "pull-tp2": (
            Stage(
                LongPreparation("tp2", tp=2, pull=True),
                (("A1",), ("F1",)),
                stream_last=True,
                online_first=True,
            ),
        ),
        "dspark-tp2": (
            Stage(
                LongPreparation(
                    "tp2", tp=2, dspark=True, attention_graph=DECODE, ffn_graph=True
                ),
                (("A1",), ("F1",)),
                stream_last=True,
                online_first=True,
            ),
        ),
    }


def main() -> None:
    options = scenarios()
    name, env, preview = parse_case_environment(tuple(options))
    run_case(name, options[name], env, preview)
    if not preview:
        audit(name, env.output_path)


def run_case(
    name: str, stages: tuple[Stage, ...], env: CaseEnvironment, preview: bool
) -> None:
    if (
        env.device_backend != "npu"
        or not math.isfinite(env.startup_timeout)
        or env.startup_timeout <= 0
    ):
        raise ValueError("Expected NPU and positive startup timeout")
    if any(
        not d.isascii() or not d.isdecimal() or str(int(d)) != d for d in env.devices
    ) or (tuple(sorted(set(env.devices), key=int)) != env.devices):
        raise ValueError("Expected distinct ascending DIEs without leading zeroes")
    stage = stages[0]
    long_online = isinstance(stage.profile, LongPreparation)
    if not long_online and name not in ("promotion", "missing-ffn"):
        run(name, stages, env, preview)
        return
    config = describe(stages, env)
    record = config[0]
    if name == "promotion":
        record["online_replacement"] = ["A1"]
    if name == "missing-ffn":
        record["replace"] = False
    if preview:
        print(json.dumps(config, indent=2))
        return
    env.output_path.mkdir(parents=True, exist_ok=False)
    cls = Services
    if name == "promotion":
        cls = PromotionServices
    elif long_online:
        cls = LongPreparationServices
    services = cls(env, stage.profile, uuid4().hex)
    record.update(completed=[], cleanup=services.cleanup)
    report = dict(case_id=name, configuration=config, acceptance_passed=False)
    try:
        with cancellable_run(services.close):
            if name == "missing-ffn":
                asyncio.run(isolate(env, services, report))
            else:
                drive = promote if name == "promotion" else execute
                asyncio.run(drive(stage, services, record))
                if record["completed"] != list(stage.replacements):
                    raise AssertionError("Not all planned replacements completed")
        record["status"] = "passed"
        report["acceptance_passed"] = True
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        save(env.output_path / "run.json", report)


if __name__ == "__main__":
    main()
