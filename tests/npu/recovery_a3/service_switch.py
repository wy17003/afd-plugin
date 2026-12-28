# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""P3–P10: exercise fixed-slot services with client and per-rank timestamps."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx

from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery import cases
from tests.e2e.recovery.cases import DECODE, Stage, execute
from tests.e2e.recovery.config import Profile
from tests.e2e.recovery.recovery import (
    REQUEST,
    REQUEST_TIMEOUT,
    STREAM_TIMEOUT,
    Services,
    require,
    save,
)
from tests.npu.recovery_a3.scenarios import ADVANCED

RESULTS = Path("/results")
# Empty tuple means rotate the session without killing a process.
ROUNDS = {
    "p3-s1": ((),),
    "p3-s2": (("A1",),),
    "p3-s3": (("F1",),),
    "p3-s4": ((),),
    "p3-s5": ((),),
    "p3-s6": (("A1",), ("F1",)),
    "p4-t1": ((),),
    "p4-t2": (("A1",),),
    "p4-t3": (("F1",),),
    "p4-t4": ((),),
    "p4-t5": (),  # Failure isolation after the real cold baseline.
    "p4-seq": ((), ("A1",), ("F1",)),
    "p5-g1": ((),),
    "p5-g2": (("A1",),),
    "p5-g3": (("A1",),),
    "p5-g4": (("F1",),),
    "p5-g5": ((),),
    "p5-g6": (),
    "p6-tp4": ((),),
    "p6-w8a8": ((),),
    "p6-dbo": (("A1",),),
    "p6-sp": ((),),
    "p6-async": (("A1",),),
    "p6-dbo-async": (("A1",),),
    "p7-rotate": ((),),
    "p7-seq": (("A1",), ("F1",)),
    "p7-a1": (("A1",),),
    "p7-f1": (("F1",),),
    "p9-push": (("A1",), ("F1",)),
    "p9-pull": (("A1",), ("F1",)),
    "p9-target": ((),),
    "p9-graphs": (("A1",), ("F1",)),
    "p10-seq": ((), ("A1",), ("F1",)),
}
SAMPLE_INTERVAL = 0.05
MS = 1_000_000
ATTENTION = ("A0", "A1")


SKEW = RESULTS / "skew"
GATE_TIMEOUT = 45
FAILURE_TIMEOUT = 60
# 2d175f60 P7 and 002f2f3 p4-seq TP2 share the same fixed completion.
P7_ANSWER = "87c6d4aecdac6094c6f467a608fb9d4b6fb0d3a2a6f97a95a7b54473403a9a04"


def switch_profile(name):
    if name == "p10-seq":
        return Profile(name, tp=2, pull=True)
    if name.startswith("p9-"):
        graphs = name == "p9-graphs"
        return Profile(
            name,
            pull=name == "p9-pull",
            tp=2 if graphs else 1,
            draft="graph" if graphs else "eager",
            attention_graph=DECODE if graphs or name == "p9-target" else None,
            ffn_graph=graphs,
        )
    if name.startswith("p7-"):
        return Profile(name, pull=True)
    if name.startswith("p6-"):
        historical = {
            "p6-tp4": "tp4-graph",
            "p6-w8a8": "w8a8-graph",
            "p6-dbo": "push-dbo",
            "p6-sp": "push-sp",
            "p6-async": "async-graph",
            "p6-dbo-async": "dbo-async",
        }
        return replace(ADVANCED[historical[name]][0].profile, name=name)
    if not name.startswith("p5-"):
        return Profile(name, tp=2 if name.startswith("p4-") else 1)
    return Profile(
        name,
        tp=1 if name in ("p5-g1", "p5-g2") else 2,
        attention_graph=None if name == "p5-g1" else DECODE,
        ffn_graph=name != "p5-g2",
    )


async def wait_progress(change, profile, events, tasks):
    """Hold back F1 on short rotations until the live A services progress."""
    deadline = time.monotonic() + GATE_TIMEOUT
    expected = set(range(profile.attention_ranks))
    while True:
        # Workers append concurrently. Only consume newline-terminated records.
        prepared = {}
        draft_hits: dict[str, set[int]] = (
            {key: set() for key in ("proposal", "verify_drafts", "target_replay")}
            if profile.draft
            else {}
        )
        stopped = None
        for line in (RESULTS / "stages.jsonl").read_bytes().split(b"\n")[:-1]:
            row = json.loads(line)
            if row["change"] != change:
                continue
            if row["stage"] in ("closed", "failed") and stopped is None:
                stopped = f"{row['service']} {row['stage']}"
            if row["stage"] == "prepare" and row["service"] in ATTENTION:
                prepared[row["rank"]] = row["ns"]
            if row["stage"] in draft_hits:
                draft_hits[row["stage"]].add(row["rank"])
        missing_ranks = sorted(expected - prepared.keys())
        for task in tasks:
            if task.done():
                task.result()
                stopped = stopped or "traffic stopped"
        if stopped:
            raise AssertionError(
                f"{change}: {stopped} before F1 submission; "
                f"missing Attention prepare ranks: {missing_ranks}"
            )
        missing = [f"rank {rank} prepare" for rank in missing_ranks]
        missing.extend(k for k, ranks in draft_hits.items() if ranks != expected)
        since = max(prepared.values(), default=0)
        for name, traffic in events.items():
            if any(status != "ok" for _, _, status in traffic["samples"]):
                raise AssertionError(f"{name}: early abort or rejection before F1")
            if missing_ranks:
                continue
            if not traffic["tokens"] or traffic["tokens"][-1] <= since:
                missing.append(f"{name} SSE")
            if not traffic["samples"] or traffic["samples"][-1][0] <= since:
                missing.append(f"{name} short completion")
        if not missing:
            print(f"{change}: Attention progressed; submitting F1", flush=True)
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{change}: waiting for {missing} before F1")
        await asyncio.sleep(SAMPLE_INTERVAL)


async def wait_skew(before):
    async with asyncio.timeout(GATE_TIMEOUT):
        while not all(
            (SKEW / name).is_file() for name in ("0-pending.json", "1-before.json")
        ):
            await asyncio.sleep(SAMPLE_INTERVAL)
    calls = [json.loads((SKEW / f"{rank}-before.json").read_text()) for rank in (0, 1)]
    if (
        {r["pid"] for r in calls} != set(before["A0"]["workers"])
        or any(
            calls[0][key] != calls[1][key]
            for key in ("request", "epoch", "shape", "dtype", "dim")
        )
        or calls[0]["dim"] != 0
        or (SKEW / "1-submit.json").exists()
    ):
        raise AssertionError("Expected the same A0 decode with only TP0 submitted")


def verify_skew(path, change, start, epoch, *, pull):
    evidence = {p.stem: json.loads(p.read_text()) for p in SKEW.glob("*.json")}
    save(path / "skew.json", evidence)
    for rank in (0, 1):
        before = evidence[f"{rank}-before"]
        cancel = evidence[f"{rank}-cancel"]
        synced = evidence[f"{rank}-synced"]
        if (
            before["epoch"] != epoch
            or any(
                r["change"] != change or r["pid"] != before["pid"]
                for r in (cancel, synced)
            )
            or not (
                before["ns"]
                < start
                < cancel["ns"]
                < evidence["0-held"]["ns"]
                < evidence["1-submit"]["ns"]
                < synced["ns"]
            )
        ):
            raise AssertionError(f"TP{rank} did not drain the held AllGather")
    if not evidence["0-submit"]["ns"] < evidence["0-pending"]["ns"] < start:
        raise AssertionError("Missing pending TP0 AllGather before F1 failure")
    if pull:
        neutral = evidence["1-neutral"]
        if (
            any(
                neutral[k] != evidence["1-before"][k]
                for k in ("pid", "shape", "dtype", "dim")
            )
            or not evidence["0-held"]["ns"] < neutral["ns"] < evidence["1-submit"]["ns"]
        ):
            raise AssertionError("TP1 did not gather the cancelled Pull shard")


async def stream(client, url, first, log, events):
    # Rotate long requests if model loading exceeds a decode. Only a real
    # abort followed by DONE ends the surviving stream at cutover.
    payload = dict(REQUEST, stream=True, ignore_eos=True, max_tokens=2048)
    with log.open("w") as output:
        while True:
            reason = None
            async with client.stream(
                "POST", url, json=payload, timeout=STREAM_TIMEOUT
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    now = time.monotonic_ns()
                    output.write(f"{now} {line}\n")
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        if reason == "abort":
                            events["abort"] = now
                            return
                        if reason != "length":
                            raise AssertionError(f"{url}: unexpected finish {reason}")
                        break
                    choice = json.loads(line[6:])["choices"][0]
                    if choice.get("token_ids") or choice.get("text"):
                        events["tokens"].append(now)
                        first.set()
                    reason = choice.get("finish_reason") or reason
                else:
                    raise AssertionError(f"{url}: missing DONE")


async def sample(client, url, token, events):
    # No routing or retries inside the service. Stop at the first valid
    # completion after observing the actual HTTP admission closure.
    closed = False
    while True:
        begin = time.monotonic_ns()
        response = await client.post(
            url, json=dict(REQUEST, max_tokens=1), timeout=REQUEST_TIMEOUT
        )
        end = time.monotonic_ns()
        if response.status_code == 503:
            require(response, 503, "AFD service paused")
            status = "paused"
            closed = True
        else:
            response.raise_for_status()
            choice = response.json()["choices"][0]
            if choice["finish_reason"] == "abort":
                status = "abort"
            elif choice["token_ids"] == [token] and choice["finish_reason"] in (
                "length",
                "stop",
            ):
                status = "ok"
            else:
                raise AssertionError(f"Wrong short completion: {choice}")
        events["samples"].append((begin, end, status))
        if closed and status == "ok":
            return
        if closed:
            await asyncio.sleep(SAMPLE_INTERVAL)


def traces():
    return [
        json.loads(line) for line in (RESULTS / "stages.jsonl").read_text().splitlines()
    ]


def graph_ranks(profile):
    a = set(range(profile.attention_ranks)) if profile.attention_graph else set()
    f = (
        {profile.attention_ranks + i for i in range(profile.ffn_ranks)}
        if profile.ffn_graph
        else set()
    )
    return a, f


def has_domain(profile, hits, expected):
    # The local DP balancer can send a batch to either TP domain. Require
    # all TP ranks in one replica, never a mixture of isolated ranks.
    if profile.sp and expected:
        return any(
            set(range(start, start + profile.tp)) <= hits
            for start in range(0, profile.attention_ranks, profile.tp)
        )
    return hits == expected


def check_features(services, path, epoch):
    profile = services.profile
    cold = path.name == "cold"
    records = traces()
    if profile.draft and cold:
        epochs = {r["epoch"] for r in records if r["stage"] == "proposal"}
        if len(epochs) != 1:
            raise AssertionError(f"Missing unique DSpark proposal epoch: {epochs}")
        epoch = epochs.pop()
    rows = [r for r in records if r["epoch"] == epoch]
    attention = set(range(profile.attention_ranks))
    _, ffn = graph_ranks(profile)
    required = ["model"]
    if profile.draft:
        required.extend(("proposal", "verify_drafts"))
        ffn = set(
            range(profile.attention_ranks, profile.attention_ranks + profile.ffn_ranks)
        )
        if not profile.ffn_graph:
            experts = {r["rank"] for r in rows if r["stage"] == "draft_experts"}
            if experts != ffn:
                raise AssertionError(f"Missing DSpark expert transactions: {experts}")
    if profile.dbo:
        required.append("dbo")
    if profile.sp:
        required.append("sp")
    precision = "W8A8" if profile.name == "p6-w8a8" else "W4A8"
    if profile.async_scheduling:
        current = services.identities()
        for name, slot in services.slots.items():
            if not slot.attention:
                continue
            generation = int(not cold and services.generations[name] == f"{name}-cold")
            hits = [
                r
                for r in records
                if r["stage"] == "async"
                and r["service"] == name
                and r["generation"] == generation
                and r["requests"] > 1
                and r["pid"] in current[name]["engines"]
            ]
            if not hits:
                raise AssertionError(f"{name} missing outstanding multi-request Future")
            rows.extend(hits)
    save(path / "features.json", rows)
    for feature in required:
        ranks = {r["rank"] for r in rows if r["stage"] == feature}
        if not has_domain(profile, ranks, attention):
            raise AssertionError(f"{feature} not exercised: {ranks}")
    if {r["rank"] for r in rows if r["stage"] == precision} != ffn:
        raise AssertionError(f"Missing {precision} FFN execution")
    return epoch


def check_replays(profile, path, epoch):
    # Attention markers come from request batches only. FULL FFN completion
    # includes startup traffic and cannot identify an individual request.
    rows = [
        row
        for row in traces()
        if row["stage"] in ("target_replay", "draft_replay", "ffn_replay")
        and (row["change"] == "cold" if epoch is None else row["epoch"] == epoch)
    ]
    save(path / "replays.json", rows)
    a, f = graph_ranks(profile)
    if len({row["epoch"] for row in rows}) != 1:
        raise AssertionError("Expected a single active graph epoch")
    draft = a if profile.draft == "graph" else set()
    for stage, expected in (
        ("target_replay", a),
        ("draft_replay", draft),
        ("ffn_replay", f),
    ):
        hits = {row["rank"] for row in rows if row["stage"] == stage}
        if hits != expected and not (
            stage == "target_replay" and has_domain(profile, hits, expected)
        ):
            raise AssertionError(f"Missing or unexpected {stage}: {rows}")
    return rows[0]["epoch"]


def check_graph_switch(profile, rows, survivors, *, failed=False, pause=False):
    a, f = graph_ranks(profile)

    def stamps(stage, expected):
        found = [r for r in rows if r["stage"] == stage]
        times = {r["rank"]: r["ns"] for r in found}
        if len(found) != len(expected) or times.keys() != expected:
            raise AssertionError(f"Missing or duplicate {stage}: {found}")
        return times

    ranks = set(range(profile.attention_ranks + profile.ffn_ranks))
    candidates = stamps("candidate", ranks)
    drains = stamps("drained", survivors)
    releases = stamps("graph_released", survivors & (a | f))
    votes = stamps("quiescent_begin", survivors)
    installs = stamps("installed", ranks)
    for rank, released in releases.items():
        if not max(drains[rank], candidates[rank]) < released < votes[rank]:
            raise AssertionError(f"Unsafe graph retirement on rank {rank}")
    if max(votes.values()) > min(installs.values()):
        raise AssertionError("Installed before old graph retirement")
    if failed:
        return
    if profile.name == "p5-g1":
        stamps("idle_receiver", f)
    elif not pause:
        old = {r["epoch"] for r in rows if r["stage"] == "prepare"}
        closed = {r["service"]: r["ns"] for r in rows if r["stage"] == "closed"}
        live = {
            r["rank"]
            for r in rows
            if r["stage"] == "target_replay"
            and r["epoch"] in old
            and r["ns"] < closed[r["service"]]
        }
        if not has_domain(profile, live, survivors & a):
            raise AssertionError(f"Missing online Attention graph replay: {live}")
        if profile.dbo:
            hooks = {
                r["rank"]
                for r in rows
                if r["stage"] == "dbo"
                and r["epoch"] in old
                and r["ns"] < closed[r["service"]]
            }
            if hooks != survivors & set(range(profile.attention_ranks)):
                raise AssertionError(f"Missing online DBO receives: {hooks}")
        if profile.async_scheduling:
            queued = {
                r["service"]
                for r in rows
                if r["stage"] == "async"
                and r["requests"] > 1
                and r["ns"] < closed[r["service"]]
            }
            if queued != set(closed).intersection(ATTENTION):
                raise AssertionError("Missing online multi-request Future")
    captured = stamps("f_captured", f)
    recaptured = stamps("a_recaptured", survivors & a)
    verified = stamps("a_verified", a)
    if any(t <= installs[r] for r, t in (captured | recaptured).items()):
        raise AssertionError("Capture before installation")
    if any(t <= max(captured.values(), default=0) for t in recaptured.values()):
        raise AssertionError("Attention recaptured before FFN")
    if any(verified[r] <= t for r, t in recaptured.items()):
        raise AssertionError("Replay verification before recapture")


def summarize(path, changes, events, before, start, ready, pause, profile):
    rows = [row for row in traces() if row["change"] in changes]
    save(path / "stages.json", rows)
    current = changes[-1]

    def stage(name, change=current):
        return [row for row in rows if row["stage"] == name and row["change"] == change]

    expected = set(range(profile.attention_ranks + profile.ffn_ranks))
    for name in ("candidate", "installed", "probe", "new"):
        found = stage(name)
        if len(found) != len(expected) or {row["rank"] for row in found} != expected:
            raise AssertionError(f"Incomplete {name}: {found}")
    epochs = {
        r["epoch"] for r in rows if r["stage"] in ("candidate", "installed", "probe")
    }
    old = {r["epoch"] for r in stage("prepare")}
    if len(epochs) != 1 or len(old) != 1 or epochs & old or 0 in old | epochs:
        raise AssertionError(f"Invalid epoch transition {old} -> {epochs}")
    if len(changes) == 2:
        failed = changes[0]
        if len(stage("rejected", failed)) != 1 or any(
            stage(name, failed)
            for name in (
                "comm_begin",
                "candidate",
                "graph_released",
                "installed",
                "probe",
            )
        ):
            raise AssertionError("Rejected attempt crossed plan boundary")
        if profile.attention_graph:
            resumed = {
                r["rank"] for r in stage("rejected_replay", failed) if r["epoch"] in old
            }
            if not graph_ranks(profile)[0] <= resumed:
                raise AssertionError("No old Attention replay after rejection")
    timing_errors: list[str] = []
    summary = {
        "epoch": epochs.pop(),
        "old_epoch": old.pop(),
        "round_ms": (ready - start) / MS,
        "timing_errors": timing_errors,
    }
    retained = {r["rank"]: r for r in stage("old")}
    if profile.draft:
        weights = json.loads((RESULTS / "weights.json").read_bytes())
        expected_layers = [weights["layers"] + i for i in weights["mtp_stages"]]
        if any(
            r["draft_layers"] != expected_layers for r in stage("old") + stage("new")
        ):
            raise AssertionError("Draft layer offsets differ from the checkpoint")
        if profile.pull and pause:
            held = json.loads((RESULTS / "selected").read_bytes())
            if (
                held["pid"] != retained[0]["pid"]
                or held["epoch"] != summary["old_epoch"]
                or held["layer"] not in expected_layers
                or held["ns"] >= start
            ):
                raise AssertionError(f"Invalid A0 draft injection: {held}")
            last = start
            for name in ("draft_cancel", "draft_copy_done", "draft_synced", "drained"):
                (event,) = [r for r in stage(name) if r["rank"] == 0]
                if event["pid"] != held["pid"] or event["ns"] <= last:
                    raise AssertionError(f"Invalid draft drain order: {event}")
                last = event["ns"]
        if not pause:
            prepared = {r["rank"]: r["ns"] for r in stage("prepare")}
            closed = {r["service"]: r["ns"] for r in stage("closed")}
            for feature in ("proposal", "verify_drafts", "draft_replay"):
                if feature == "draft_replay" and profile.draft != "graph":
                    continue
                live = {
                    r["rank"]
                    for r in stage(feature)
                    if r["epoch"] == summary["old_epoch"]
                    and prepared[r["rank"]] <= r["ns"] < closed[r["service"]]
                }
                if live != retained.keys() & set(range(profile.attention_ranks)):
                    raise AssertionError(f"Missing online {feature}: {live}")
    if profile.pull:
        strides = {item["inbox_stride"] for item in stage("probe")}
        if len(strides) != 1 or min(strides) <= 0:
            raise AssertionError(f"Missing or inconsistent Pull inboxes: {strides}")
        for item in stage("probe"):
            if item["device_epoch"] != summary["epoch"] or item["stop"] != 0:
                raise AssertionError(f"Stale Pull device state: {item}")
            if item["rank"] >= profile.attention_ranks and (
                item["completed"] < profile.attention_ranks // profile.tp
            ):
                raise AssertionError(f"Missing native FFN probe transactions: {item}")
        if len(changes) == 2:
            original = {r["rank"]: r for r in stage("old", changes[0])}
            if original.keys() != retained.keys() or any(
                original[rank][key] != row[key]
                for rank, row in retained.items()
                for key in ("pid", "state", "group", "native", "weights")
            ):
                raise AssertionError("Rejected plan changed the old Pull binding")
    if profile.attention_graph or profile.ffn_graph:
        check_graph_switch(
            profile,
            [r for r in rows if r["change"] == current],
            set(retained),
            pause=pause,
        )
    summary["candidate_delta_bytes"] = {
        r["rank"]: retained[r["rank"]]["free"] - r["free"]
        for r in stage("candidate")
        if r["rank"] in retained
    }
    for service, info in before.items():
        pids = {r["pid"] for r in retained.values() if r["service"] == service}
        if pids != set(info["workers"]):
            raise AssertionError(f"{service}: incomplete survivor evidence")
    for name in ("prepare", "comm_begin", "comm_end"):
        found = stage(name)
        if len(found) != len(retained) or {r["rank"] for r in found} != retained.keys():
            raise AssertionError(f"Incomplete survivor {name}")
    fences = [r for r in rows if r["stage"] == "drained"]
    if len(fences) != len(retained) or {r["rank"] for r in fences} != retained.keys():
        raise AssertionError("Missing or repeated execution fence")
    if max(r["ns"] for r in fences) > min(r["ns"] for r in stage("installed")):
        raise AssertionError("Installation before execution drain")
    if profile.pull:
        boundary = {
            r["rank"]: r["ns"] for r in stage("prepare" if pause else "candidate")
        }
        for fence in fences:
            if (fence["ns"] < boundary[fence["rank"]]) != pause:
                raise AssertionError(f"Pull drain violates pause policy: {fence}")
    for item in stage("new"):
        previous = retained.get(item["rank"])
        if (
            profile.name in ("p9-target", "p9-graphs", "p5-g3")
            and item["rank"] < profile.attention_ranks
        ):
            pools = item["graph_pools"]
            roles = {"target", "draft"} if profile.draft == "graph" else {"target"}
            if pools.keys() != roles or any(
                p != pools["target"] for p in pools.values()
            ):
                raise AssertionError(f"Expected a shared Attention pool: {item}")
            if previous and pools["target"] in previous["graph_pools"].values():
                raise AssertionError(f"Reused retired Attention pool: {item}")
            if len(changes) == 2:
                first = [
                    r for r in stage("old", changes[0]) if r["rank"] == item["rank"]
                ]
                if (
                    previous is None
                    or len(first) != 1
                    or first[0]["graph_pools"] != previous["graph_pools"]
                ):
                    raise AssertionError("Plan rejection changed the old graph pool")
        if (
            profile.pull
            and previous
            and (
                item["state"] == previous["state"] or item["group"] == previous["group"]
            )
        ):
            raise AssertionError(f"Rank {item['rank']} retained a stale Pull binding")
        if previous and any(
            previous[k] != item[k] for k in ("pid", "weights", "native")
        ):
            raise AssertionError(f"Rank {item['rank']} changed resident resources")
    # S5 reuses the first attempt's completed fence; S4 only stops on retry.
    stop = changes[0] if pause else current
    for name in before:
        for action in ("closed", "cancel"):
            attempts = [
                r["change"]
                for r in rows
                if r["service"] == name and r["stage"] == action
            ]
            if attempts != [stop]:
                raise AssertionError(f"{name}: expected one {action} on {stop}")
    for service in ATTENTION:
        if service not in before:
            continue

        def one(name, change=current, service=service):
            (timestamp,) = [
                r["ns"] for r in stage(name, change) if r["service"] == service
            ]
            return timestamp

        close, opened = one("closed", stop), one("ready")
        if profile.name == "p5-g1":
            if not one("candidate") < close < opened:
                raise AssertionError(f"{service}: invalid idle cutover")
            summary[service] = dict(admission_ms=(opened - close) / MS)
            continue
        traffic = events[service]
        tokens = traffic["tokens"]
        probes = traffic["samples"]
        old_tokens = [t for t in tokens if t < close]

        def workers(name, service=service):
            return {r["rank"]: r["ns"] for r in stage(name) if r["service"] == service}

        prepare = min(workers("prepare").values())
        during = [t for t in tokens if prepare < t < close]
        successful = [(b, e) for b, e, s in probes if s == "ok" and e < close]
        accepted = close if pause else one("accepted")
        admitted = sum(accepted <= b < e for b, e in successful)
        completed = sum(prepare < e for _, e in successful)
        contained = sum(prepare <= b < e for b, e in successful)
        if not old_tokens or traffic["abort"] < close or opened <= close:
            timing_errors.append(f"{service}: invalid cutover/early abort")
        if any(end < close and status != "ok" for _, end, status in probes):
            timing_errors.append(f"{service}: early rejection or abort")
        if not any(
            s == "paused" and close <= end and begin <= opened
            for begin, end, s in probes
        ):
            timing_errors.append(f"{service}: no HTTP pause evidence")
        # Admission starts at Manager acceptance. A request can already be in
        # flight when the Worker starts preparing and finish while it prepares.
        if not pause and not admitted:
            timing_errors.append(f"{service}: no successful pending admission")
        if not pause and (not during or not completed):
            timing_errors.append(f"{service}: no old-session progress")
        begin, end = workers("comm_begin"), workers("comm_end")
        comm = {rank: (end[rank] - ts) / MS for rank, ts in begin.items()}
        if not pause and max(workers("candidate").values()) > close:
            timing_errors.append(f"{service}: closed before candidate confirmation")
        if pause and close > prepare:
            timing_errors.append(f"{service}: late immediate pause")
        gaps = sorted(b - a for a, b in pairwise(during))
        summary[service] = dict(
            admission_ms=(opened - close) / MS,
            comm_ms=max(comm.values()),
            comm_ms_by_rank=comm,
            admitted_shorts=admitted,
            preparation_completed_shorts=completed,
            preparation_contained_shorts=contained,
            preparation_events=len(during),
            preparation_events_s=len(during) * 1e9 / (close - prepare)
            if during
            else None,
            p99_gap_ms=gaps[(len(gaps) * 99 - 1) // 100] / MS if gaps else None,
            max_old_gap_ms=max((b - a for a, b in pairwise(old_tokens)), default=0)
            / MS,
            client_gap_ms=(probes[-1][1] - old_tokens[-1]) / MS if old_tokens else None,
            first_new_response_ms=(probes[-1][1] - start) / MS,
        )
    print(json.dumps(summary), flush=True)
    save(path / "metrics.json", summary)
    return summary


class SwitchServices(Services):
    def close(self):
        super().close()
        if self.cleanup["forced"]:
            raise RuntimeError(f"Forced survivor shutdown: {self.cleanup['forced']}")

    async def answers(self, client, path):
        answers = await super().answers(client, path)
        if self.profile.pull and self.profile.draft:
            for name, (answer,) in answers.items():
                ref = json.loads((Path("/push-cold") / f"{name}.1.json").read_bytes())
                choice = ref["choices"][0]
                if answer != (
                    choice["text"],
                    choice["token_ids"],
                    choice["finish_reason"],
                ):
                    raise AssertionError(f"{name}: DSpark differs from AsyncPush")
        elif self.profile.pull:
            for name, (answer,) in answers.items():
                raw = json.dumps(answer, ensure_ascii=False).encode()
                if hashlib.sha256(raw).hexdigest() != P7_ANSWER:
                    raise AssertionError(f"{name}: output differs from P7 at {path}")
        graph = self.profile.attention_graph or self.profile.ffn_graph
        if path.name == "cold":
            self.baseline = answers
            self.first_token = {
                name: values[0][1][0] for name, values in answers.items()
            }
            self.epoch = check_replays(self.profile, path, None) if graph else None
        elif self.timing_errors:
            # Finish both full completions even when the timing gate failed.
            # Raising here prevents the outer E2E from comparing them itself.
            if answers != self.baseline:
                self.timing_errors.append("Output changed after cutover")
            raise AssertionError("; ".join(self.timing_errors))
        elif graph:
            check_replays(self.profile, path, self.epoch)
        if self.profile.name.startswith(("p6-", "p9-")):
            self.epoch = check_features(self, path, self.epoch)
        return answers

    async def submit(self, client, targets, change, pause):
        async def post(name):
            target = targets[name]
            url = self.url(name, "/afd/topology")
            reply = await client.post(url, json=target)
            require(reply, 202, {"change_id": change, "status": "pending"})
            conflict = await client.post(url, json=target | {"pause": not pause})
            if conflict.status_code != 409:
                raise AssertionError(f"{name} accepted conflicting pause policy")

        await asyncio.gather(*(post(name) for name in targets))

    async def wait_failed(self, client, targets, change, *, expect_paused):
        for name in targets:
            url = self.url(name, f"/afd/changes/{change}")
            while True:
                reply = await client.get(url)
                if reply.json().get("status") != "pending":
                    require(reply, 200, {"change_id": change, "status": "failed"})
                    break
                await asyncio.sleep(SAMPLE_INTERVAL)
        for name in ATTENTION:
            response = await client.post(
                self.url(name, "/v1/completions"),
                json=REQUEST,
                timeout=client.timeout if expect_paused else REQUEST_TIMEOUT,
            )
            if expect_paused:
                require(response, 503, "AFD service paused")
            else:
                response.raise_for_status()
                if (
                    response.json()["choices"][0]["token_ids"][0]
                    != self.first_token[name]
                ):
                    raise AssertionError("Old service output changed after rejection")

    async def replace(self, client, before, victims, path, port, streaming):
        path.mkdir()
        case = self.profile.name
        pause = case == "p3-s5" or "F1" in victims
        reject = case in ("p3-s4", "p3-s5", "p4-t4", "p5-g5", "p7-rotate", "p9-target")
        skew = case in ("p4-t3", "p4-seq", "p10-seq") and "F1" in victims
        if skew:
            (RESULTS / "skew").mkdir()
        survivors = {n: ident for n, ident in before.items() if n not in victims}
        traffic = () if case == "p5-g1" else tuple(n for n in ATTENTION if n in before)
        events: dict[str, dict] = {
            name: dict(tokens=[], samples=[]) for name in traffic
        }
        first = {name: asyncio.Event() for name in traffic}
        streams = {
            name: asyncio.create_task(
                stream(
                    client,
                    self.url(name, "/v1/completions"),
                    first[name],
                    path / f"{name}.sse",
                    events[name],
                )
            )
            for name in traffic
        }
        tasks = list(streams.values())
        # Exercise both microbatches / local DP replicas under sustained load.
        # Keep one primary stream per service for the P3 timing definition.
        extra: dict[str, dict] = {}
        concurrency = (
            4
            if self.profile.sp
            else 2
            if self.profile.dbo or self.profile.async_scheduling
            else 1
        )
        for name in traffic:
            if name not in survivors:
                continue
            for index in range(1, concurrency):
                key = f"{name}-{index}"
                extra[key] = dict(tokens=[])
                first[key] = asyncio.Event()
                tasks.append(
                    asyncio.create_task(
                        stream(
                            client,
                            self.url(name, "/v1/completions"),
                            first[key],
                            path / f"{key}.sse",
                            extra[key],
                        )
                    )
                )
        attempts = {}
        try:
            async with asyncio.timeout(self.profile.timeout):
                await asyncio.wait_for(
                    asyncio.gather(*(e.wait() for e in first.values())), STREAM_TIMEOUT
                )
                if skew:
                    await wait_skew(before)
                if case == "p3-s3" or (case == "p9-pull" and pause):
                    (RESULTS / "armed").touch()
                    async with asyncio.timeout(30):
                        while not (RESULTS / "selected").exists():
                            await asyncio.sleep(SAMPLE_INTERVAL)
                for task in tasks:
                    if task.done():
                        task.result()
                        raise AssertionError("Missing live stream before injection")
                start = time.monotonic_ns()
                deadline = time.monotonic() + self.profile.timeout
                if victims:
                    await self.inject(victims, before, deadline)
                for attempt in range(1 + int(reject)):
                    change = str(uuid4())
                    endpoint = port + attempt
                    targets = {}
                    for name in survivors:
                        targets[name] = dict(
                            change_id=change,
                            target=self.profile.target(
                                self.slots[name], self.env.afd_host, endpoint
                            ),
                        )
                        if not (
                            case in ("p3-s6", "p7-seq", "p9-pull", "p9-graphs")
                            and pause
                        ):
                            targets[name]["pause"] = pause
                    attempts[change] = targets
                    save(path / "attempts.json", attempts)
                    if reject and attempt == 0:
                        (RESULTS / f"reject-{change}").touch()
                    hold = (reject and attempt == 1 and not case.startswith("p3-")) or (
                        case.startswith(("p6-", "p10-")) and not victims
                    )
                    if hold:
                        early = {k: v for k, v in targets.items() if k != "F1"}
                        await self.submit(client, early, change, pause)
                    else:
                        await self.submit(client, targets, change, pause)
                    if attempt == 0:
                        for name in traffic:
                            if name in survivors:
                                tasks.append(
                                    asyncio.create_task(
                                        sample(
                                            client,
                                            self.url(name, "/v1/completions"),
                                            self.first_token[name],
                                            events[name],
                                        )
                                    )
                                )
                    if hold:
                        await wait_progress(change, self.profile, events, tasks)
                        await self.submit(client, {"F1": targets["F1"]}, change, pause)
                    if reject and attempt == 0:
                        await self.wait_failed(
                            client, targets, change, expect_paused=pause
                        )
                if victims:
                    self.start(victims, path, endpoint, change)
                after = await self.ready(client, path, deadline, change)
                ready = time.monotonic_ns()
                for task in tasks:
                    if "A1" in victims and task is streams["A1"]:
                        # SIGKILL of this process group is already verified by inject().
                        continue
                    await asyncio.wait_for(task, STREAM_TIMEOUT)
                if extra:
                    closed = {
                        r["service"]: r["ns"]
                        for r in traces()
                        if r["stage"] == "closed" and r["change"] == change
                    }
                    for key, event in extra.items():
                        if event["abort"] < closed[key.split("-")[0]]:
                            raise AssertionError(f"{key}: early abort")
                for uid, assignments in attempts.items():
                    for name, body in assignments.items():
                        reply = await client.post(
                            self.url(name, "/afd/topology"),
                            json=body | {"pause": pause},
                        )
                        require(
                            reply,
                            200,
                            {
                                "change_id": uid,
                                "status": "ready" if uid == change else "failed",
                            },
                        )
                if any(after[n] != survivors[n] for n in survivors):
                    raise AssertionError("Survivor identity changed")
                for name in victims:
                    if before[name]["leader"] == after[name]["leader"] or any(
                        before[name][key].items() & after[name][key].items()
                        for key in ("engines", "workers")
                    ):
                        raise AssertionError(f"Incomplete replacement: {name}")
                metrics = summarize(
                    path,
                    list(attempts),
                    events,
                    survivors,
                    start,
                    ready,
                    pause,
                    self.profile,
                )
                if skew:
                    verify_skew(
                        path,
                        change,
                        start,
                        metrics["old_epoch"],
                        pull=self.profile.pull,
                    )
                self.timing_errors = metrics["timing_errors"]
                if self.epoch is not None and self.epoch != metrics["old_epoch"]:
                    raise AssertionError("Lost previous generation")
                self.epoch = metrics["epoch"]
                return after
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            save(path / "traffic.json", events)
            if extra:
                save(path / "extra-streams.json", extra)


async def isolate(stage, services, record):
    # Run the normal cold baseline, but never request a successful post-fault
    # completion from a deliberately isolated service.
    baseline = await execute(stage, services, record)
    path = services.path / "isolation"
    path.mkdir()
    before = services.identities()
    change = str(uuid4())
    targets = {
        name: dict(
            change_id=change,
            pause=False,
            target=services.profile.target(
                slot, services.env.afd_host, services.env.afd_port + 1
            ),
        )
        for name, slot in services.slots.items()
    }
    save(path / "attempts.json", {change: targets})
    async with httpx.AsyncClient(trust_env=False) as client:
        async with asyncio.timeout(FAILURE_TIMEOUT):
            await services.submit(client, targets, change, False)
            await services.wait_failed(client, targets, change, expect_paused=True)
            for name, target in targets.items():
                reply = await client.post(
                    services.url(name, "/afd/topology"), json=target
                )
                require(reply, 200, {"change_id": change, "status": "failed"})
                conflict = await client.post(
                    services.url(name, "/afd/topology"),
                    json=dict(
                        target,
                        change_id=str(uuid4()),
                        pause=True,
                        target=dict(target["target"], port=services.env.afd_port + 2),
                    ),
                )
                if conflict.status_code != 409:
                    raise AssertionError(f"{name} allowed an unsafe retry")
    rows = [r for r in traces() if r["change"] == change]
    save(path / "stages.json", rows)
    expected = list(range(stage.profile.attention_ranks + stage.profile.ffn_ranks))
    recapture = stage.profile.name == "p5-g6"
    if recapture:
        check_graph_switch(stage.profile, rows, set(expected), failed=True)
        victim = "F1"
        rank = stage.profile.attention_ranks + stage.profile.ffn_ranks // 2
        injection = "recapture_injected"
        forbidden = ("a_recaptured", "a_verified", "probe", "ready")
    else:
        victim, rank = "A0", 1
        injection = "injected"
        forbidden = ("candidate", "installed", "probe", "ready")
    injected = [r for r in rows if r["stage"] == injection]
    if (
        [(r["service"], r["rank"]) for r in injected] != [(victim, rank)]
        or injected[0]["pid"] not in before[victim]["workers"]
        or any(r["stage"] in forbidden for r in rows)
        or sorted(r["service"] for r in rows if r["stage"] == "cancel")
        != sorted(targets)
        or sorted(r["rank"] for r in rows if r["stage"] == "drained") != expected
        or services.identities() != before
    ):
        raise AssertionError("Missing single-rank injection or incomplete isolation")
    record["isolated"] = sorted(targets)
    return baseline


if __name__ == "__main__":
    scenario, env, preview = parse_case_environment(tuple(ROUNDS))
    profile = switch_profile(scenario)
    stage = Stage(profile, ROUNDS[scenario])
    with (
        patch.object(cases, "Services", SwitchServices),
        patch.object(
            cases, "execute", isolate if scenario in ("p4-t5", "p5-g6") else execute
        ),
    ):
        cases.run(scenario, (stage,), env, preview)
