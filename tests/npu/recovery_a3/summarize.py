# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Offline report; only the standard library is needed on the A3 host."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

STAGES = {
    "1.1 frontend": ("start", "spawn"),
    "1.2 engine": ("spawn", "executor"),
    "1.3 worker": ("executor", "worker_ready"),
    "2.1 device": ("worker_ready", "dist"),
    "2.2 native_groups": ("dist", "dist_done"),
    "2.3 runner": ("runner", "runner_done"),
    "3.1 construct": ("create", "create_done"),
    "3.2 weights": ("weights", "weights_done"),
    "3.3 postprocess": ("weights_done", "post_done"),
    "3.4 ffn_executor": ("ffn", "ffn_done"),
    "4.1 rendezvous": ("store", "store_done"),
    "4.2 negotiate": ("plan", "plan_done"),
    "4.3 cam_hccl": ("hccl", "hccl_done"),
    "4.4 session": ("session", "session_done"),
    "5.1 paired_warmup": ("pair", "pair_done"),
    "5.2 ffn_capture": ("ffn_capture", "ffn_capture_done"),
    "5.3 receiver": ("receiver", "receiver_loop"),
    "5.4 profile": ("profile", "profile_done"),
    "5.5 kv": ("kv", "kv_done"),
    "5.6 warmup": ("warm", "warm_done"),
    "6.1 engine_ready": ("handshake", "ready"),
    "6.2 http_ready": ("last_ready", "health"),
}
DETAILS = {
    "engine_dp": ("engine_dp", "engine_dp_done"),
    "set_device": ("set_device", "set_device_done"),
    "world": ("world", "world_done"),
    "tp": ("tp", "tp_done"),
    "dp": ("dp", "dp_done"),
    "ep": ("ep", "ep_done"),
    "ascend_groups": ("ascend_groups", "ascend_groups_done"),
    "weight_transform": ("process", "process_done"),
    "pg_helper": ("hccl", "pg_done"),
    "comm_name": ("comm_name", "hccl_done"),
    "sync_warmup": ("warm_sync", "warm_synced"),
    "sync_capture": ("graph_sync", "graph_synced"),
    "wait_receiver": ("service_wait", "service_done"),
    "jit": ("jit", "jit_done"),
    "target_capture": ("capture", "capture_done"),
}
A_ONLY = {"profile", "kv", "warm", "service_wait", "jit", "capture"}
F_ONLY = {"ffn", "ffn_capture", "receiver"}
GRAPH = {"ffn_capture", "warm_sync", "graph_sync", "service_wait", "capture"}


def seconds(end, start):
    if end < start:
        raise ValueError(f"reversed timestamps: {start} -> {end}")
    return round((end - start) / 1e9, 6)


def events(path):
    records: dict[tuple[str, int], dict] = defaultdict(dict)
    for file in (path / "events").glob("*.jsonl"):
        for line in file.read_text().splitlines():
            stamp, slot, pid, key, value = json.loads(line)
            if key == "spawn":
                key = f"spawn{value}"
            proc = records[slot, pid]
            if key in proc:
                raise ValueError(f"{file}: duplicate {key}")
            proc[key] = stamp
            if value is not None:
                proc[key + "_value"] = value
    return records


def timings(t, attention, graph):
    result = {}
    for name, (begin, end) in {**STAGES, **DETAILS}.items():
        if begin in (F_ONLY if attention else A_ONLY):
            continue
        if not graph and (begin in GRAPH or (begin == "pair" and not attention)):
            continue
        if begin == "receiver" and graph:
            end = "announced"
        result[name] = seconds(t[end], t[begin])
    if attention:
        result["warmup_excl_jit_capture"] = round(
            result["5.6 warmup"] - result["jit"] - result.get("target_capture", 0), 6
        )
    return result


def analyze(path, slots, case):
    if set(slots) != {"A0", "A1", "F0", "F1"}:
        raise ValueError("expected four services")
    records = events(path)
    graph = case != "S1"
    start = min(s["start"] for s in slots.values())
    rows = []
    for slot, service in slots.items():
        attention = slot.startswith("A")
        procs = {pid: data for (s, pid), data in records.items() if s == slot}
        [front] = [p for p in procs.values() if "spawn0" in p]
        engines = [p for p in procs.values() if "engine" in p]
        workers = [
            (p["store_value"], pid, p) for pid, p in procs.items() if "store" in p
        ]
        first = service["first_rank"]
        count = len(service["devices"])
        if sorted(e["engine_value"] for e in engines) != list(
            range(1 if attention else 2)
        ):
            raise ValueError(f"{slot}: missing or duplicate EngineCore")
        if sorted(r for r, _, _ in workers) != list(range(first, first + count)):
            raise ValueError(f"{slot}: missing or duplicate CAM rank")
        for rank, pid, worker in sorted(workers):
            dp = 0 if attention else rank - first
            [engine] = [e for e in engines if e["engine_value"] == dp]
            t = {
                **engine,
                **worker,
                "spawn": front[f"spawn{dp}"],
                "start": service["start"],
                "last_ready": max(e["ready"] for e in engines),
                "health": service["health"],
            }
            if worker["session_done_value"] != ("full" if graph else "eager"):
                raise ValueError(f"{slot}: unexpected negotiated FFN mode")
            if attention and graph and worker["warm_done_value"] != "FULL_DECODE_ONLY":
                raise ValueError(
                    f"{slot}: unexpected A mode {worker['warm_done_value']}"
                )
            if not graph and ("ffn_capture" in worker or "capture" in worker):
                raise ValueError(f"{slot}: unexpected graph capture")
            try:
                spans = timings(t, attention, graph)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{slot} rank={rank} pid={pid}: {exc}") from exc
            rows.append(
                dict(
                    slot=slot,
                    rank=rank,
                    pid=pid,
                    die=service["devices"][rank - first],
                    store_at=seconds(t["store"], start),
                    session_at=seconds(t["session_done"], start),
                    **spans,
                )
            )
    if sorted(row["rank"] for row in rows) != list(range(8 if case == "S3" else 6)):
        raise ValueError("incomplete CAM world")
    arrivals = [r["store_at"] for r in rows]
    latest = max(rows, key=lambda r: r["store_at"])
    http = max(slots, key=lambda s: slots[s]["health"])
    # 4.1 includes client retries and owner waits.
    last_session = max(
        p["session_done"] for p in records.values() if "session_done" in p
    )
    last_store = max(p["store"] for p in records.values() if "store" in p)
    critical = {
        "all_http_s": seconds(slots[http]["health"], start),
        "last_http": http,
        "last_store_rank": latest["rank"],
        "arrival_spread_s": round(max(arrivals) - min(arrivals), 6),
        "last_arrival_s": max(arrivals),
        "last_session_s": seconds(last_session, start),
        "after_last_arrival_s": seconds(last_session, last_store),
    }
    for name, s in slots.items():
        critical[name + "_health_s"] = seconds(s["health"], start)
        if name.startswith("A"):
            for field in ("first_text_s", "inference_s"):
                critical[name + "_" + field] = round(s[field], 6)
    return {"critical": critical, "ranks": rows}


def write_csv(path, rows):
    if not rows:
        return
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    ranks: list[dict] = []
    roles, critical, errors = [], [], {}
    for name in ["preflight"] + [f"S{i}-{j}" for i in range(1, 4) for j in range(1, 4)]:
        path = root / name
        try:
            if (path / "exit-code").read_text().strip() != "0":
                raise ValueError("nonzero exit code")
            if name == "preflight":
                continue
            if json.loads((path / "cleanup.json").read_text())["errors"]:
                raise ValueError("cleanup errors")
            result = analyze(
                path, json.loads((path / "launch.json").read_text()), name.split("-")[0]
            )
        except (OSError, KeyError, ValueError, TypeError) as exc:
            errors[name] = str(exc)
            print(name, "FAIL", exc)
            continue
        critical.append({"run": name, **result["critical"]})
        print(name, result["critical"])
        ranks.extend({"run": name, **row} for row in result["ranks"])
        for role in ("A", "F"):
            for key in [*STAGES, *DETAILS, "warmup_excl_jit_capture"]:
                group = [
                    r
                    for r in result["ranks"]
                    if r["slot"].startswith(role) and key in r
                ]
                if not group:
                    continue
                slow = max(group, key=lambda r: r[key])
                values = [r[key] for r in group]
                roles.append(
                    dict(
                        run=name,
                        role=role,
                        component=key,
                        min_s=min(values),
                        avg_s=round(mean(values), 6),
                        max_s=max(values),
                        slow_rank=slow["rank"],
                    )
                )
    for table, data in (("ranks", ranks), ("roles", roles), ("critical", critical)):
        write_csv(root / (table + ".csv"), data)
    (root / "summary.json").write_text(
        json.dumps({"errors": errors, "runs": critical}, indent=2) + "\n"
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
