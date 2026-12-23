# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One independent 2A2F cold start in a fresh A3 container."""

import asyncio
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx

from tests.e2e.case import (
    NPU_ASYNC_TERMINATION_TIMEOUT_S,
    NPU_ASYNC_VLLM_SHUTDOWN_TIMEOUT_S,
    NPU_ASYNC_WORKER_SHUTDOWN_TIMEOUT_S,
)
from tests.e2e.process_utils import (
    kill_processes_matching_environment,
    terminate_process_groups,
)
from tests.npu.recovery_a3.summarize import analyze

OUT = Path("/results")
POLL = 0.1
STARTUP_S = 1800
REQUEST_S = 180
REAP_S = 30


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


def deployment(case, devices, host):
    tp = 2 if case == "S3" else 1
    if (
        case not in ("S1", "S2", "S3")
        or len(set(devices)) != len(devices)
        or len(devices) != 2 * tp + 4
    ):
        raise ValueError((case, devices))
    for i, slot in enumerate(("A0", "A1", "F0", "F1")):
        attention = slot.startswith("A")
        width, dp = (tp, 1) if attention else (1, 2)
        start = i * tp if attention else 2 * tp + (i - 2) * 2
        cards = devices[start : start + width * dp]
        port = 7100 + i
        afd = {
            "host": host,
            "port": 12499,
            "role": "attention" if attention else "ffn",
            "num_attention_ranks": 2 * tp,
            "num_ffn_ranks": 4,
            "connector": "CAMAsyncAFDConnector",
            "async_dp": True,
            "compute_gate_on_attention": True,
            "connector_extra_config": {
                "dynamicQuant": 1,
                "attn_ranks_per_dp": tp,
                "ffn_mega_moe": False,
            },
        }
        if attention:
            afd["dp_rank_offset"] = i
        else:
            afd["ep_rank_offset"] = (i - 2) * 2
        config = {
            "afd": afd,
            "enable_cpu_binding": False,
            "enable_force_eplb": False,
            "multistream_dsv4_dsa_overlap": False,
        }
        backend = "allgather_reducescatter" if attention else "flashinfer_all2allv"
        cmd = shlex.split(f"""
            vllm serve /model --host 127.0.0.1 --port {port}
            --data-parallel-rpc-port {port + 10000}
            --served-model-name dsv4 --api-server-count 1
            --shutdown-timeout {NPU_ASYNC_VLLM_SHUTDOWN_TIMEOUT_S}
            --distributed-executor-backend {"mp" if width > 1 else "uni"}
            --tensor-parallel-size {width}
            --data-parallel-size {dp} --data-parallel-size-local {dp}
            --enable-expert-parallel --enable-ep-weight-filter
            --all2all-backend {backend} --seed 1024
            --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 4
            --block-size 128 --gpu-memory-utilization 0.85 --quantization ascend
            --attention_config.indexer_kv_dtype int8 --tokenizer-mode deepseek_v4
            --trust-remote-code --no-enable-prefix-caching --enable-chunked-prefill
            --no-disable-hybrid-kv-cache-manager
        """)
        if case == "S1":
            cmd.append("--enforce-eager")
        else:
            cmd.extend(
                [
                    "--compilation-config",
                    json.dumps(
                        {
                            "mode": 0,
                            "cudagraph_mode": "FULL_DECODE_ONLY"
                            if attention
                            else "FULL",
                            "cudagraph_capture_sizes": [1, 2, 4],
                        }
                    ),
                ]
            )
        cmd.extend(["--additional-config", json.dumps(config)])
        yield (
            slot,
            {
                "cmd": cmd,
                "url": f"http://127.0.0.1:{port}",
                "devices": cards,
                "first_rank": start,
            },
        )


def cache_state():
    return {
        "memory": [
            s
            for s in Path("/proc/meminfo").read_text().splitlines()
            if s.startswith(("Cached:", "MemAvailable:"))
        ],
        "cache_dirs": {
            str(p): p.exists()
            for p in (
                Path.home() / ".cache/vllm",
                Path.home() / ".triton/cache",
                Path.home() / ".cache/torch",
            )
        },
        "wall_ns": time.time_ns(),
    }


async def health(client, name, slot, proc):
    while proc.poll() is None:
        try:
            if (await client.get(slot["url"] + "/health")).status_code == 200:
                slot["health"] = time.monotonic_ns()
                print(
                    f"{name} HTTP ready {(slot['health'] - slot['start']) / 1e9:.3f}s"
                )
                return
        except httpx.TransportError:
            pass
        await asyncio.sleep(POLL)
    raise RuntimeError(f"{name} exited: {proc.returncode}, see {OUT}/{name}.log")


async def infer(client, name, slot):
    body = {
        "model": "dsv4",
        "prompt": "17 + 25 =",
        "max_tokens": 32,
        "temperature": 0,
        "seed": 7,
        "stream": True,
    }
    start = time.monotonic_ns()
    first = None
    answer = ""
    done = False
    async with client.stream(
        "POST", slot["url"] + "/v1/completions", json=body, timeout=REQUEST_S
    ) as response:
        response.raise_for_status()
        with (OUT / f"{name}.sse").open("w") as log:
            async for line in response.aiter_lines():
                log.write(line + "\n")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                for choice in json.loads(data)["choices"]:
                    if choice["text"]:
                        first = first or time.monotonic_ns()
                        answer += choice["text"]
    if not done or not first or not answer.lstrip().startswith("42"):
        raise RuntimeError(f"{name}: incomplete or unexpected answer: {answer!r}")
    slot["first_text_s"] = (first - start) / 1e9
    slot["inference_s"] = (time.monotonic_ns() - start) / 1e9
    print(
        f"{name} OK first text={slot['first_text_s']:.3f}s "
        f"total={slot['inference_s']:.3f}s"
    )


async def run(case):
    (OUT / "events").mkdir()
    slots = dict(
        deployment(
            case, os.environ["AFD_E2E_DEVICES"].split(","), os.environ["HCCL_IF_IP"]
        )
    )
    save("cache-before.json", cache_state())
    marker = {"AFD_TIMING_ID": uuid4().hex}
    processes = {}
    print(
        f"{case}: AsyncPush TP{2 if case == 'S3' else 1} "
        f"{'Eager/Eager' if case == 'S1' else 'FULL_DECODE_ONLY/FULL'}"
    )
    phase = "launch"
    try:
        for name, slot in slots.items():
            settings = dict(
                marker,
                AFD_TIMING_SLOT=name,
                PYTHONPATH=f"{Path(__file__).parent}:{os.environ['PYTHONPATH']}",
                ASCEND_RT_VISIBLE_DEVICES=",".join(slot["devices"]),
                VLLM_USE_V2_MODEL_RUNNER="1",
                TASK_QUEUE_ENABLE="1",
                VLLM_PLUGINS="ascend,afd",
                VLLM_LOGGING_LEVEL="INFO",
                VLLM_ASCEND_ENABLE_FLASHCOMM1="0",
                BATCH_SIZE_FACTOR="0.00390625",
                HCCL_BUFFSIZE="256",
                LCCL_BUFFER_SIZE="408",
                OMP_NUM_THREADS="4",
                VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=str(
                    NPU_ASYNC_WORKER_SHUTDOWN_TIMEOUT_S
                ),
            )
            slot["settings"] = settings
            print(f"{name} {slot['devices']} -> {OUT}/{name}.log")
            with (OUT / f"{name}.log").open("w") as log:
                slot["start"] = time.monotonic_ns()
                processes[name] = subprocess.Popen(
                    slot["cmd"],
                    env={**os.environ, **settings},
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        save("launch.json", slots)
        async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
            phase = "health"
            await asyncio.wait_for(
                asyncio.gather(
                    *(
                        health(client, name, slot, processes[name])
                        for name, slot in slots.items()
                    )
                ),
                STARTUP_S,
            )
            phase = "inference"
            await asyncio.wait_for(
                asyncio.gather(*(infer(client, n, slots[n]) for n in ("A0", "A1"))),
                REQUEST_S,
            )
            for n, proc in processes.items():
                if proc.poll() is not None:
                    raise RuntimeError(f"{n} exited before cleanup")
            phase = "timing"
            result = analyze(OUT, slots, case)
            print("Timing", result["critical"])
            save("timing.json", result)
    except BaseException:
        print(f"FAILED {phase}: see /results/*.log and /results/events/")
        raise
    finally:
        forced: list[int] = []
        errors = terminate_process_groups(
            [p for p in processes.values() if p.poll() is None],
            termination_timeout_s=NPU_ASYNC_TERMINATION_TIMEOUT_S,
            poll_interval_s=POLL,
            reap_timeout_s=REAP_S,
            deferred_sigkill_pgids=[
                p.pid for n, p in processes.items() if n.startswith("F")
            ],
            forced_pgids_out=forced,
        )
        for name in processes:
            killed: list[int] = []
            errors.extend(
                kill_processes_matching_environment(
                    {**marker, "AFD_TIMING_SLOT": name},
                    timeout_s=REAP_S,
                    poll_interval_s=POLL,
                    process_name=name,
                    killed_pids_out=killed,
                )
            )
            if killed and name.startswith("A"):
                errors.append(f"Forced Attention cleanup {killed}")
            forced.extend(killed)
        print("Cleanup", forced, errors)
        save("cleanup.json", {"forced": forced, "errors": errors})
        save("launch.json", slots)
        save("cache-after.json", cache_state())
        if errors:
            raise RuntimeError(errors)


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1].split("-")[0]))
