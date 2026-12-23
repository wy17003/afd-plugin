# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""仅本轮使用的 A3 对照，复用正式 E2E 的进程、HTTP、注入及清理。"""

from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery.cases import DECODE, SCENARIOS, Stage, run, streaming
from tests.e2e.recovery.config import Profile

ADVANCED = {
    "tp4-graph": (
        streaming(
            Profile(
                "tp4",
                tp=4,
                attention_replicas=1,
                attention_graph=DECODE,
                ffn_graph=True,
            )
        ),
    ),
    "w8a8-graph": (
        streaming(
            Profile(
                "w8a8",
                tp=2,
                attention_replicas=1,
                ffn_ranks=8,
                attention_graph=DECODE,
                ffn_graph=True,
            )
        ),
    ),
    **{
        name: steps
        for name, steps in SCENARIOS
        if name in ("push-dbo", "push-sp", "push-async", "push-dspark")
    },
    "dbo-tp2": (streaming(Profile("tp2", tp=2, dbo=True, ffn_graph=True)),),
    "sp-eager": (streaming(Profile("tp2", tp=2, sp=True, ffn_graph=True)),),
    "async-graph": (
        streaming(
            Profile(
                "tp2",
                tp=2,
                async_scheduling=True,
                attention_graph=DECODE,
                ffn_graph=True,
            )
        ),
    ),
    "dspark-eager": (streaming(Profile("tp1", draft="eager")),),
    "dspark-target": (
        streaming(
            Profile("tp1", draft="eager", attention_graph=DECODE, ffn_graph=True)
        ),
    ),
    "dbo-async": (
        Stage(
            Profile("tp2", tp=2, dbo=True, async_scheduling=True, ffn_graph=True),
            (("A1",),),
            stream_last=True,
        ),
    ),
}


def stages(name: str) -> tuple[Stage, ...]:
    if name in ADVANCED:
        return ADVANCED[name]
    if name == "global-compat":
        return (
            Stage(
                Profile(
                    "graph",
                    global_dp=True,
                    recovery=False,
                    attention_graph="FULL_DECODE_ONLY",
                    ffn_graph=True,
                )
            ),
            Stage(Profile("pull", global_dp=True, recovery=False, pull=True)),
        )
    tp = 1 if name == "roles-tp1" else 2
    # 每种混合模式各覆盖一次图端被替换、一次图端存活。
    return (
        Stage(
            Profile("ffn-graph", tp=tp, ffn_graph=True),
            (("F1",),) if tp == 1 else (("A1",),),
            stream_last=tp == 1,
        ),
        Stage(
            Profile("attention-graph", tp=tp, attention_graph="FULL_DECODE_ONLY"),
            (("A1",),) if tp == 1 else (("F1",),),
            stream_last=tp == 2,
        ),
        Stage(
            Profile(
                "same-mode",
                tp=tp,
                attention_graph="FULL_DECODE_ONLY" if tp == 2 else None,
                ffn_graph=tp == 2,
            ),
            (("F1",),) if tp == 1 else (("A1",),),
            stream_last=tp == 1,
        ),
    )


if __name__ == "__main__":
    scenario, env, preview = parse_case_environment(
        ("global-compat", "roles-tp1", "roles-tp2", *ADVANCED)
    )
    run(scenario, stages(scenario), env, preview)
