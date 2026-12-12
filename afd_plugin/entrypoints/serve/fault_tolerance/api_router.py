# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Explicitly enabled recovery routes on the existing vLLM API server."""

from __future__ import annotations

import asyncio
from argparse import Namespace
from typing import TYPE_CHECKING, cast
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from starlette._utils import get_route_path
from starlette.datastructures import State
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from afd_plugin.config import parse_optional_afd_config, validate_recovery_runtime
from afd_plugin.v1.fault_tolerance.core_client import AFDRecoveryDriver
from afd_plugin.v1.fault_tolerance.manager import (
    AFDConnectManager,
    Change,
    RecoveryUnavailableError,
    TopologyConflictError,
)
from afd_plugin.v1.fault_tolerance.topology import TargetTopology

if TYPE_CHECKING:
    from vllm.engine.protocol import EngineClient
    from vllm.tasks import SupportedTask
    from vllm.v1.engine.async_llm import AsyncLLM


class _Admission:
    """Reject new work without buffering streams or dropping in-flight output."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            manager = scope["app"].state.afd_connect_manager
            if manager is not None and not manager.accepting_requests:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1013})
                    return
                path = get_route_path(scope)
                control = (scope["method"] == "POST" and path == "/afd/topology") or (
                    scope["method"] == "GET"
                    and (
                        path in ("/health", "/metrics")
                        or path.startswith("/afd/changes/")
                    )
                )
                if not control:
                    await JSONResponse(
                        {"detail": "AFD service paused"},
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    )(scope, receive, send)
                    return
        await self.app(scope, receive, send)


class RecoveryEndpoints:
    """Expose Motor control routes on explicitly enabled services."""

    name = "afd_recovery"
    required_tasks: tuple[SupportedTask, ...] | None = None

    async def _manager(self, request: Request) -> AFDConnectManager:
        manager = request.app.state.afd_connect_manager
        if manager is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Recovery disabled"
            )
        return manager

    def attach_router(self, app: FastAPI) -> None:
        app.state.afd_connect_manager = None
        app.add_middleware(_Admission)
        manager_dep = Depends(self._manager)

        @app.post("/afd/topology", status_code=status.HTTP_202_ACCEPTED)
        async def submit(
            target: TargetTopology,
            response: Response,
            manager: AFDConnectManager = manager_dep,
        ) -> Change:
            try:
                change = manager.on_topology(target)
            except TopologyConflictError as exc:
                raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
            except RecoveryUnavailableError as exc:
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)
                ) from exc
            if change.status != "pending":
                response.status_code = status.HTTP_200_OK
            return change

        @app.get("/afd/changes/{change_id}")
        async def query(
            change_id: UUID, manager: AFDConnectManager = manager_dep
        ) -> Change:
            change = manager.get_change(change_id)
            if change is None:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown AFD change")
            return change

    async def init_state(
        self, engine_client: EngineClient | None, state: State, args: Namespace
    ) -> None:
        if engine_client is None:
            return
        config = engine_client.vllm_config
        afd = parse_optional_afd_config(config)
        if afd is None or afd.role_rank_offset is None:
            return
        validate_recovery_runtime(config)
        # vLLM serve supplies AsyncLLM. Reuse its managed engine sockets.
        client = cast("AsyncLLM", engine_client).engine_core
        local_size = config.parallel_config.data_parallel_size
        if len(client.engine_ranks_managed) != local_size:
            raise ValueError("AFD recovery requires all local EngineCore ranks")
        async with asyncio.timeout(afd.control_timeout_s):
            driver = await AFDRecoveryDriver.connect(client)
        manager = AFDConnectManager(afd, local_size, driver)
        manager.engine_started()
        state.afd_connect_manager = manager
