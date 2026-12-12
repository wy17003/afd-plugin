# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
from argparse import Namespace
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from afd_plugin.entrypoints.serve.fault_tolerance.api_router import RecoveryEndpoints
from tests.unit.fakes.fault_tolerance import CHANGE, Driver, service_config, target
from tests.unit.fakes.fault_tolerance import anyio_backend as anyio_backend

pytestmark = pytest.mark.anyio


async def client_for(config, *, driver=None):
    app = FastAPI()

    @app.post("/v1/completions")
    async def infer():
        return {"result": "generated"}

    endpoints = RecoveryEndpoints(driver=driver)
    endpoints.attach_router(app)
    engine = SimpleNamespace(vllm_config=config) if config else None
    await endpoints.init_state(engine, app.state, Namespace())
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://a0")


async def test_survivor_gates_inference_while_control_routes_remain_available():
    driver = Driver()
    path = f"/afd/changes/{CHANGE}"
    body = target().model_dump(mode="json")
    async with await client_for(service_config(), driver=driver) as client:
        assert (await client.get(path)).status_code == 404
        assert (
            await client.post("/afd/topology", json=body | {"old": 1})
        ).status_code == 422
        response = await client.post("/afd/topology", json=body)
        assert response.status_code == 202
        assert response.json()["status"] == "pending"
        await driver.started.wait()
        assert (await client.post("/v1/completions")).status_code == 503
        assert (await client.get(path)).json() == response.json()
        conflict = await client.post("/afd/topology", json=body | {"replacement": 11})
        assert conflict.status_code == 409
        driver.release.set()
        await driver.finished.wait()
        ready = (await client.get(path)).json()
        assert ready["status"] == "ready"
        assert (await client.post("/afd/topology", json=body)).json() == ready
        assert (await client.post("/v1/completions")).status_code == 200


async def test_no_driver_never_accepts_topology():
    async with await client_for(service_config()) as client:
        response = await client.post(
            "/afd/topology", json=target().model_dump(mode="json")
        )
        assert response.status_code == 503
        assert (
            await client.get(f"/afd/changes/{CHANGE}")
        ).status_code == response.status_code
        assert (await client.post("/v1/completions")).status_code == 200


async def test_replacement_without_driver_fails_closed():
    async with await client_for(service_config(replacement=True)) as client:
        response = await client.get(f"/afd/changes/{CHANGE}")
        assert response.json()["status"] == "failed"
        assert (await client.post("/v1/completions")).status_code == 503


@pytest.mark.parametrize("config", [None, SimpleNamespace(additional_config={})])
async def test_unrelated_servers_do_not_activate_recovery(config):
    async with await client_for(config, driver=Driver()) as client:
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
        await client_for(config, driver=Driver())
