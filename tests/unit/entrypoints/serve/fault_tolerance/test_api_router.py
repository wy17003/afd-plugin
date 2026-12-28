# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
import asyncio
from argparse import Namespace
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient

from afd_plugin.entrypoints.serve.fault_tolerance.api_router import AFDTopologyEndpoints
from tests.unit.fakes.fault_tolerance import (
    CHANGE,
    PausedClient,
    UtilityClient,
    ft_wire,  # noqa: F401
    make_replacement_service,  # noqa: F401
    service_config,
    target,
)
from tests.unit.fakes.fault_tolerance import anyio_backend as anyio_backend

pytestmark = pytest.mark.anyio


@pytest.fixture
def tp_service():
    config = service_config()
    config.additional_config["afd"].update(
        num_attention_ranks=4, connector_extra_config={"attn_ranks_per_dp": 2}
    )
    config.parallel_config.tensor_parallel_size = 2
    config.parallel_config.nnodes_within_dp = 1
    config.parallel_config.distributed_executor_backend = "mp"
    return config


@pytest.mark.parametrize("role", ["attention", "ffn"])
async def test_tp_width_does_not_change_frontend_engine_count(tp_service, role):
    if role == "ffn":
        afd = tp_service.additional_config["afd"]
        del afd["dp_rank_offset"]
        afd.update(role=role, ep_rank_offset=0)
        tp_service.parallel_config.tensor_parallel_size = 1
    async with await client_for(tp_service) as client:
        assert (await client.get(f"/afd/changes/{CHANGE}")).status_code == 404


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("parallel_config", "distributed_executor_backend", "uni"),
        ("parallel_config", "nnodes_within_dp", 2),
        ("parallel_config", "use_sequence_parallel_moe", True),
        ("scheduler_config", "async_scheduling", True),
        ("connector_extra_config", "ffn_mega_moe", True),
    ],
)
async def test_tp_rejects_uncoordinated_execution(tp_service, section, key, value):
    if section == "connector_extra_config":
        tp_service.additional_config["afd"][section][key] = value
    else:
        setattr(getattr(tp_service, section), key, value)
    with pytest.raises(ValueError, match="multi-TP recovery"):
        await client_for(tp_service)


async def client_for(config, *, core=None):
    app = FastAPI()

    # Model only vLLM's HTTP mapping. FastAPI still validates the actual AFD
    # request schema; the A3 driver checks the native server's response.
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"error": {"message": str(exc)}}, status_code=400)

    @app.post("/v1/completions")
    async def infer():
        return {"result": "generated"}

    endpoints = AFDTopologyEndpoints()
    endpoints.attach_router(app)
    engine = (
        SimpleNamespace(vllm_config=config, engine_core=core or UtilityClient())
        if config
        else None
    )
    await endpoints.init_state(engine, app.state, Namespace())
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://a0")


async def test_survivor_gates_inference_while_control_routes_remain_available():
    core = PausedClient()
    path = f"/afd/changes/{CHANGE}"
    body = target().model_dump(mode="json")
    async with await client_for(service_config(), core=core) as client:
        assert (await client.get(path)).status_code == 404
        assert (
            await client.post("/afd/topology", json=body | {"old": 1})
        ).status_code == 400
        response = await client.post("/afd/topology", json=body)
        assert response.status_code == 202
        del body["pause"]
        assert (await client.post("/afd/topology", json=body)).status_code == 202
        assert response.json() == {"change_id": str(CHANGE), "status": "pending"}
        await asyncio.wait_for(core.started.wait(), 5)
        assert (await client.post("/v1/completions")).status_code == 503
        assert (await client.get(path)).json() == response.json()
        conflict = await client.post(
            "/afd/topology", json=target(port=12503).model_dump(mode="json")
        )
        assert conflict.status_code == 409
        core.release.set()
        await asyncio.wait_for(core.finished.wait(), 5)
        ready = (await client.get(path)).json()
        assert ready == {"change_id": str(CHANGE), "status": "ready"}
        replay = await client.post("/afd/topology", json=body)
        assert replay.status_code == 200 and replay.json() == ready
        assert (await client.post("/v1/completions")).status_code == 200

    assert [msg[0] for msg in core.messages] == [
        "afd_recovery_rank",
        "handle_fault_tolerance",
        "afd_barrier",
        "afd_rebuild",
        "afd_resume",
    ]


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, 400),
        ({"target": {}}, 400),
        ({"target": None}, 409),
        ({"ep_rank_offset": None}, 400),
        ({"ep_rank_offset": 0}, 400),
        ({"dp_rank_offset": False}, 400),
        ({"port": 65536}, 400),
        ({"num_ffn_ranks": 0}, 400),
        ({"num_attention_ranks": 4}, 409),
        ({"dp_rank_offset": 1}, 409),
    ],
)
async def test_rejected_topology_does_not_pause_or_record_a_change(fields, expected):
    body = {"change_id": str(CHANGE)}
    if fields and "target" not in fields:
        body["target"] = target().model_dump(mode="json")["target"] | fields
    else:
        body.update(fields)
    async with await client_for(service_config()) as client:
        assert (await client.post("/afd/topology", json=body)).status_code == expected
        assert (await client.get(f"/afd/changes/{CHANGE}")).status_code == 404
        assert (await client.post("/v1/completions")).status_code == 200


async def test_control_schema_distinguishes_invalid_requests_from_conflicts():
    async with await client_for(service_config()) as client:
        paths = (await client.get("/openapi.json")).json()["paths"]
        post = paths["/afd/topology"]["post"]["responses"]
        get = paths["/afd/changes/{change_id}"]["get"]["responses"]
        assert {"200", "202", "400", "409", "503"} <= post.keys()
        assert {"200", "400", "404", "503"} <= get.keys()
        assert "422" not in post and "422" not in get
        assert (await client.get("/afd/changes/not-a-uuid")).status_code == 400


async def test_pending_online_round_accepts_inference_until_candidate():
    core = PausedClient(pause_at="afd_prepare_candidate")
    core.online = True
    body = target().model_dump(mode="json")
    body["pause"] = False
    async with await client_for(service_config(), core=core) as client:
        assert (await client.post("/afd/topology", json=body)).status_code == 202
        await core.started.wait()
        assert (await client.post("/v1/completions")).status_code == 200
        assert (await client.post("/afd/topology", json=body)).status_code == 202
        del body["pause"]
        assert (await client.post("/afd/topology", json=body)).status_code == 409
        core.release.set()
        await core.finished.wait()
        assert (await client.get(f"/afd/changes/{CHANGE}")).json()["status"] == "ready"
    assert [m[0] for m in core.messages][1:] == [
        "afd_prepare_candidate",
        "handle_fault_tolerance",
        "afd_barrier",
        "afd_rebuild",
        "afd_resume",
    ]


@pytest.mark.parametrize(
    ("pause", "expected"), [(False, 409), (1, 400), ("false", 400), (None, 400)]
)
async def test_invalid_or_unsupported_pause_does_not_close_admission(pause, expected):
    body = target().model_dump(mode="json") | {"pause": pause}
    async with await client_for(service_config()) as client:
        assert (await client.post("/afd/topology", json=body)).status_code == expected
        assert (await client.post("/v1/completions")).status_code == 200


@pytest.mark.parametrize("failure", [None, "afd_verify_replacement"])
async def test_replacement_needs_worker_verification_before_inference(
    failure, replacement_service
):
    core = PausedClient(fail_at=failure)
    async with await client_for(replacement_service(), core=core) as client:
        await asyncio.wait_for(core.started.wait(), 5)
        assert (await client.post("/v1/completions")).status_code == 503
        core.release.set()
        await asyncio.wait_for(core.finished.wait(), 5)
        change = (await client.get(f"/afd/changes/{CHANGE}")).json()
        assert set(change) == {"change_id", "status"}
        assert change["status"] == ("failed" if failure else "ready")
        assert (await client.post("/v1/completions")).status_code == (
            503 if failure else 200
        )
    assert [msg[0] for msg in core.messages] == [
        "afd_recovery_rank",
        "afd_verify_replacement",
    ]


@pytest.mark.parametrize("replacement", [True, False])
async def test_failed_control_probe_rejects_startup(replacement, replacement_service):
    core = UtilityClient(fail_at="afd_recovery_rank")
    with pytest.raises(RuntimeError, match="mismatched"):
        await client_for(
            replacement_service() if replacement else service_config(), core=core
        )
    assert core.messages == [("afd_recovery_rank",)]


async def test_frontend_must_own_all_configured_engine_ranks():
    core = UtilityClient()
    core.engine_ranks_managed = [0]
    with pytest.raises(ValueError, match="all local"):
        await client_for(service_config(), core=core)


@pytest.mark.parametrize("config", [None, SimpleNamespace(additional_config={})])
async def test_unrelated_servers_do_not_activate_recovery(config):
    async with await client_for(config) as client:
        assert (await client.get(f"/afd/changes/{CHANGE}")).status_code == 503
        assert (await client.post("/v1/completions")).status_code == 200


@pytest.mark.parametrize(
    ("key", "value"),
    [("_api_process_count", 2), ("tensor_parallel_size", 2), ("enable_dbo", True)],
)
async def test_unsupported_frontend_or_parallelism_rejected(key, value):
    config = service_config()
    setattr(config.parallel_config, key, value)
    with pytest.raises(ValueError, match="single frontend"):
        await client_for(config)
