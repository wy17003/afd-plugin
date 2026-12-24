# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""仅汇总同一次运行的有效结果，不用空报告或缺项代替通过。"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if len(sys.argv) not in (2, 3):
    sys.exit("用法: summarize.py OUT [dspark|w8a8|tp4]")
root = Path(sys.argv[1])
batch = sys.argv[2] if len(sys.argv) == 3 else "dspark"
dspark = ("dspark-eager", "dspark-target", "push-dspark")
batches = {
    "dspark": ("preflight-dspark", *dspark),
    "w8a8": ("preflight-w8a8", "w8a8-graph"),
    "tp4": ("preflight", "tp4-graph"),
}
if batch not in batches:
    sys.exit(f"未知批次: {batch}")
gate, *required = batches[batch]
profiles = {"tp4-graph": (4, 4, "W4A8"), "w8a8-graph": (2, 8, "W8A8")}
advanced = (
    "push-dbo",
    "dbo-tp2",
    "sp-eager",
    "push-sp",
    "push-async",
    "async-graph",
    *dspark,
    "dbo-async",
)
cases: dict[str, list[list[list[str]]] | None] = {gate: None}
for scenario in required:
    cases[scenario] = [[["F1"]]]
optional: dict[str, list[list[list[str]]] | None] = {
    **{
        s: [[["A1" if s == "dbo-async" else "F1"]]] for s in advanced if s not in dspark
    },
    "cold-start": [[], [], []],
    "global-compat": [[], []],
    "roles-tp1": [[["F1"]], [["A1"]], [["F1"]]],
    "pull-eager": [[["A1"]]],
    "roles-tp2": [[["A1"]], [["F1"]], [["A1"]]],
    "cancel-eager": None,
    "cancel-graph": None,
    "push-eager": [[["F1"]], [["A1", "F1"]]],
    "push-graph": [[["F1"]], [["A0"], ["F1"]]],
    "missing-ffn": None,
}
if not __debug__:
    sys.exit("不要使用 python -O")


def read(path: Path):
    return json.loads(path.read_bytes())


def answer(path: Path):
    (choice,) = read(path)["choices"]
    return choice["token_ids"], choice["text"], choice["finish_reason"]


def check_xml(path: Path, count: int | None = None):
    tests = ET.parse(path).findall(".//testcase")
    assert tests and (count is None or len(tests) == count), (path, len(tests))
    assert not any(
        t.find(tag) is not None
        for t in tests
        for tag in ("skipped", "error", "failure")
    ), path


def check_execution(proof: dict, scenario: str):
    if scenario in dspark:
        attention = ["model", "proposal"]
        ffn = ["W4A8"]
        if scenario != "dspark-eager":
            attention.append("target_replay")
            ffn.append("ffn_replay")
        if scenario == "push-dspark":
            attention.append("draft_replay")
        slots = [
            ("A0", 0, 1, attention),
            ("A1", 1, 1, attention),
            ("F0", 2, 2, ffn),
            ("F1", 4, 2, ffn),
        ]
    else:
        tp, ep, precision = profiles[scenario]
        slots = [
            ("A0", 0, tp, ["model", "target_replay"]),
            ("F0", tp, ep // 2, ["ffn_replay", precision]),
            ("F1", tp + ep // 2, ep // 2, ["ffn_replay", precision]),
        ]
    for name, start, size, features in slots:
        for feature in features:
            hits = {
                int(rank)
                for epoch, rank, key in proof["records"][name]
                if int(epoch) == proof["epoch"] and key == feature
            }
            assert hits == set(range(start, start + size)), (name, feature, hits)


def check_probes(path: Path, stage: dict, scenario: str):
    profile = stage["profile"]
    tp = profile["tp"]
    attention_ranks = sum(
        len(s["devices"]) for s in stage["slots"] if s["name"].startswith("A")
    )
    if scenario in dspark:
        assert tp == 1 and attention_ranks == 2 and profile["ffn_ranks"] == 4
        assert stage["stream_last"] and not profile["pull"]
        graph = scenario != "dspark-eager"
        assert profile["attention_graph"] == ("FULL_DECODE_ONLY" if graph else None)
        assert profile["ffn_graph"] is graph
        assert profile["draft"] == ("graph" if scenario == "push-dspark" else "eager")
    if scenario in profiles:
        width, ep, _ = profiles[scenario]
        assert tp == attention_ranks == width and profile["ffn_ranks"] == ep
        assert stage["stream_last"] and not profile["pull"]
        assert profile["attention_graph"] == "FULL_DECODE_ONLY" and profile["ffn_graph"]
        assert [
            (s["name"], s["offset"], len(s["devices"])) for s in stage["slots"]
        ] == [("A0", 0, width), ("F0", 0, ep // 2), ("F1", ep // 2, ep // 2)]
    logs = {slot["name"]: path / "cold" for slot in stage["slots"]}
    for index, victims in enumerate(stage["completed"], 1):
        folder = path / f"{index}-{'-'.join(victims)}"
        change = read(folder / "targets.json")["A0"]["change_id"]
        if scenario in advanced or scenario in profiles:
            old = read(path / "cold" / "proof.json")
            new = read(folder / "proof.json")
            assert old["epoch"] and new["epoch"] and old["epoch"] != new["epoch"]
            assert old["records"].keys() == new["records"].keys() == logs.keys()
            if scenario in profiles or scenario in dspark:
                check_execution(old, scenario)
                check_execution(new, scenario)
            elapsed = read(folder / "elapsed.json")["seconds"]
            assert 0 < elapsed <= profile["timeout"]
            print(
                change,
                "恢复耗时",
                round(elapsed, 3),
                "s，特性证据",
                folder / "proof.json",
            )
        for name in victims:
            logs[name] = folder
        for slot in stage["slots"]:
            name = slot["name"]
            attention = name.startswith("A")
            start = (
                slot["offset"] * tp if attention else attention_ranks + slot["offset"]
            )
            ranks = set(range(start, start + len(slot["devices"])))
            graph = profile["attention_graph" if attention else "ffn_graph"]
            mode = "graph" if graph else "eager"
            log = (logs[name] / f"{name}.log").read_text(errors="replace")
            probes = re.findall(
                rf"AFD probe change={change} rank=(\d+) "
                rf"execution={mode} deadline=(\d+\.\d+)",
                log,
            )
            assert {int(r) for r, _ in probes} == ranks, f"{change} {name} {mode} probe"
            if name in victims:
                prefix = f"AFD replacement change={change} "
                initial = re.findall(
                    prefix + r"rank=(\d+) stage=store_connected deadline=(\d+\.\d+)",
                    log,
                )
                assert {int(r) for r, _ in initial} == ranks, f"{name} Worker 建连"
                joined = re.findall(
                    prefix + r"rank=(\d+) stage=negotiated deadline=(\d+\.\d+)", log
                )
                frontend = re.findall(prefix + r"stage=probe deadline=(\d+\.\d+)", log)
                assert {int(r) for r, _ in joined} == ranks, f"{name} Worker 协商"
                assert frontend and len(set(frontend)) == 1, f"{name} Manager 探测"
                assert float(frontend[0]) == min(float(d) for _, d in initial), name
                assert {d for _, d in joined + probes} == set(frontend), (
                    f"{change} {name} 期限不同"
                )
                print(change, name, "本地 deadline", frontend[0])


def check_cold(case: str, folder: Path, stages: list[dict]):
    for stage in stages:
        cold = folder / stage["profile"]["name"] / "cold"
        for slot in stage["slots"]:
            launch = read(cold / (slot["name"] + ".launch.json"))
            assert launch["plugins"] == "ascend,afd" and launch["task_queue"] == "1"
    if case == "global-compat":
        assert [s["profile"]["pull"] for s in stages] == [False, True]
        (baseline,) = (root / "cold-start").rglob("global/cold/A.1.json")
        for mode in ("graph", "pull"):
            assert answer(folder / mode / "cold/A.1.json") == answer(baseline), mode
        log = (folder / "graph/cold/A.log").read_text(errors="replace")
        assert "ACL graph replay is active" in log, "缺少全局编号 Attention Replay"


cases.update({k: v for k, v in optional.items() if (root / k).exists()})
result = {}
for name, rounds in cases.items():
    folder = root / name
    try:
        assert (folder / "exit-code").read_text(encoding="utf-8").strip() == "0", (
            "命令失败"
        )
        if name == "w8a8-graph":
            check_xml(folder / "w8a8.xml", count=8)
        if batch != "tp4" and (name == gate or name in required):
            weights = read(folder / "weights.json")
            assert weights["family"] == batch and weights["shards"] > 0
            assert weights == read(root / gate / "weights.json"), "与预检权重不一致"
        if name == gate:
            check_xml(folder / "meta.xml", count=41)
        elif name.startswith("cancel-"):
            op = json.loads((folder / "operator.json").read_text(encoding="utf-8"))
            assert op["status"] == "passed" and op["cleanup_complete"] and op["rounds"]
            ranks = op["cancellation"]
            assert len(ranks) == 2 and {r["cancelled"] for r in ranks} == {
                "dispatch_recv",
                "combine_recv",
            }
            assert all(r.get("graph", False) == (name == "cancel-graph") for r in ranks)
        else:
            files = list(folder.rglob("run.json"))
            assert len(files) == 1, f"找到 {len(files)} 份 run.json"
            run = json.loads(files[0].read_text(encoding="utf-8"))
            assert run["case_id"] == name and run["acceptance_passed"] is True
            if name == "missing-ffn":
                assert run["isolated"] == ["A0", "A1", "F0"] and run["replace"] is False
                assert not run["cleanup"]["errors"]
                assert run["transitions"][-1] == dict.fromkeys(
                    run["isolated"], "failed"
                )
            else:
                stages = run["configuration"]
                assert [s["completed"] for s in stages] == rounds
                assert all(
                    s["status"] == "passed" and not s["cleanup"]["errors"]
                    for s in stages
                )
                if name in ("cold-start", "global-compat"):
                    check_cold(name, files[0].parent, stages)
                else:
                    if name == "pull-eager":
                        assert stages[0]["profile"]["pull"] is True
                    if name.startswith("roles-"):
                        tp = int(name[-1])
                        assert [
                            (p["tp"], p["attention_graph"], p["ffn_graph"], p["pull"])
                            for p in (s["profile"] for s in stages)
                        ] == [
                            (tp, None, True, False),
                            (tp, "FULL_DECODE_ONLY", False, False),
                            (
                                tp,
                                "FULL_DECODE_ONLY" if tp == 2 else None,
                                tp == 2,
                                False,
                            ),
                        ]
                    for stage in stages:
                        check_probes(
                            files[0].parent / stage["profile"]["name"], stage, name
                        )
        result[name] = "通过"
    except (
        OSError,
        AssertionError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        ET.ParseError,
    ) as error:
        result[name] = f"未通过或缺失: {type(error).__name__} {error}"
    print(name, result[name])
(root / "summary.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
sys.exit(int(any(v != "通过" for v in result.values())))
