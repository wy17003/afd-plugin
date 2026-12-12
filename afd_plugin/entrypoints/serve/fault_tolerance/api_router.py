# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Explicitly enabled recovery routes on the existing vLLM API server."""

from __future__ import annotations

from argparse import Namespace
from typing import TYPE_CHECKING
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from starlette._utils import get_route_path
from starlette.datastructures import State
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from afd_plugin.config import parse_optional_afd_config
from afd_plugin.v1.fault_tolerance.manager import (
    AFDConnectManager,
    Change,
    RecoveryDriver,
    RecoveryUnavailableError,
    TopologyConflictError,
)
from afd_plugin.v1.fault_tolerance.topology import TargetTopology

if TYPE_CHECKING:
    from vllm.engine.protocol import EngineClient
    from vllm.tasks import SupportedTask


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

    def __init__(self, *, driver: RecoveryDriver | None = None) -> None:
        self._driver = driver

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
        parallel = config.parallel_config
        if (
            parallel._api_process_count != 1
            or parallel.tensor_parallel_size != 1
            or parallel.data_parallel_size_local != parallel.data_parallel_size
            or parallel.enable_dbo
            or parallel.use_ubatching
            or not config.model_config.enforce_eager
        ):
            raise ValueError(
                "AFD recovery requires a single frontend and local TP1 eager "
                "without DBO or ubatching"
            )
        if self._driver is None and afd.change_id is None:
            return
        manager = AFDConnectManager(afd, parallel.data_parallel_size, self._driver)
        state.afd_connect_manager = manager
        manager.engine_started()
