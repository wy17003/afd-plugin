# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Apply Motor topologies to the local EngineCores on one API event loop."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from afd_plugin.config import AFDConfig, validate_recovery_config
from afd_plugin.v1.fault_tolerance import RECOVER
from afd_plugin.v1.fault_tolerance.topology import (
    Assignment,
    StoreEndpoint,
    TargetTopology,
)

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import AsyncMPClient
    from vllm.v1.fault_tolerance.utils import FaultToleranceRequest


class TopologyConflictError(ValueError):
    """A well-formed topology conflicts with this service or an earlier round."""


@dataclass(frozen=True)
class Change:
    change_id: UUID
    status: Literal["pending", "ready", "failed"]
    phase: Literal["prepare", "rebuild", "startup"]
    error: str | None = None


class AFDTopologyManager:
    """Own admission, topology changes and the local EngineCore protocol."""

    def __init__(
        self,
        config: AFDConfig,
        client: AsyncMPClient,
        clock: Callable[[], float],
    ) -> None:
        self._client = client
        self._generation = 0
        self._local_ranks = list(client.engine_ranks_managed)
        self._assignment = Assignment(
            role=config.role,
            dp_rank_offset=config.dp_rank_offset,
            ep_rank_offset=config.ep_rank_offset,
        )
        self._config = config
        self._stores = {StoreEndpoint(host=config.host, port=config.port)}
        self._clock = clock
        self._timeout = config.control_timeout_s
        self._targets: dict[UUID, TargetTopology] = {}
        self._changes: dict[UUID, Change] = {}
        self._current = UUID(config.change_id) if config.change_id else None
        self._task: asyncio.Task[None] | None = None
        self._deadline = 0.0

    @classmethod
    async def connect(
        cls,
        config: AFDConfig,
        local_size: int,
        client: AsyncMPClient,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> AFDTopologyManager:
        """Probe all local ranks before exposing the manager to HTTP requests."""
        validate_recovery_config(config)
        manager = cls(config, client, clock)
        if not manager._local_ranks or manager._local_ranks != list(range(local_size)):
            raise ValueError(
                "AFD recovery requires all local EngineCore ranks in order"
            )
        # vLLM dereferences the sentinel unconditionally for FT_UTILITY_METHOD.
        # Confirm each engine has the AFD binding using an ordinary utility first.
        async with asyncio.timeout(config.control_timeout_s):
            ranks = await client.call_utility_all_async("afd_recovery_rank")
        manager._check_ranks("afd_recovery_rank", ranks)
        if manager._current is not None:
            manager._start(Change(manager._current, "pending", "startup"))
        return manager

    @property
    def accepting_requests(self) -> bool:
        if self._current is None:
            return True
        change = self._changes.get(self._current)
        return change is not None and change.status == "ready"

    def get_change(self, change_id: UUID) -> Change | None:
        if change_id == self._current and self._clock() >= self._deadline:
            self._expire(change_id)
        return self._changes.get(change_id)

    def on_topology(self, target: TargetTopology) -> Change:
        # No await between deduplication, closing admission and scheduling work.
        change_id = target.change_id
        previous = self.get_change(change_id)
        if previous is not None:
            if self._targets.get(change_id) != target:
                raise TopologyConflictError("change_id already used for another target")
            return previous
        if not self.accepting_requests or target.previous_change_id != self._current:
            raise TopologyConflictError("previous change is not the latest ready round")
        if target.afd != self._assignment:
            raise TopologyConflictError("target changes the local slot assignment")
        try:
            local = target.local_member(self._config, len(self._local_ranks))
        except ValueError as exc:
            raise TopologyConflictError(str(exc)) from exc
        # Cold starts and replacements know only their own rank interval.
        # Once a round has succeeded, keep its ordered slots fixed.
        if self._current is not None and self._current in self._targets:
            current = self._targets[self._current]
            if target.attention != current.attention or target.ffn != current.ffn:
                raise TopologyConflictError("target changes the existing service slots")
        peers = target.attention + target.ffn
        if target.replacement not in {m.instance_id for m in peers if m != local}:
            raise TopologyConflictError("replacement must identify a different member")
        if target.store_endpoint in self._stores:
            raise TopologyConflictError("a new Store endpoint is required")
        self._stores.add(target.store_endpoint)
        self._targets[change_id] = target
        self._current = change_id
        return self._start(Change(change_id, "pending", "prepare"))

    def _start(self, change: Change) -> Change:
        self._changes[change.change_id] = change
        self._deadline = self._clock() + self._timeout
        loop = asyncio.get_running_loop()
        timer = loop.call_later(self._timeout, self._expire, change.change_id)
        self._task = loop.create_task(self._run(change))
        self._task.add_done_callback(lambda _: timer.cancel())
        return change

    def _expire(self, change_id: UUID) -> None:
        change = self._changes.get(change_id)
        if change is None or change.status != "pending":
            return
        # Publish failure *before* cancelling the task. An engine RPC
        # may be unable to return, or deliver stale success after cancellation.
        self._changes[change_id] = replace(
            change, status="failed", error="recovery deadline expired"
        )
        if self._task is not None:
            self._task.cancel()

    def _check_ranks(self, method: str, ranks: list[int]) -> None:
        # call_utility_all_async returns results in managed engine order.
        if any(type(rank) is not int for rank in ranks) or ranks != self._local_ranks:
            raise RuntimeError(f"incomplete or mismatched AFD replies for {method}")

    async def _call_all(
        self, method: str, *args: str | float | FaultToleranceRequest
    ) -> None:
        ranks = await self._client.call_utility_all_async(method, *args)
        # A late acknowledgement must not advance an expired round to resume.
        if self._clock() >= self._deadline or (
            self._current is not None
            and self._changes[self._current].status != "pending"
        ):
            raise TimeoutError
        self._check_ranks(method, ranks)

    async def _prepare(self, change_id: UUID) -> None:
        # Load vLLM only inside the engine frontend.
        from vllm.v1.fault_tolerance.engine_core_sentinel import FT_UTILITY_METHOD
        from vllm.v1.fault_tolerance.utils import FaultToleranceRequest

        request = FaultToleranceRequest(
            instruction=RECOVER,
            request_id=str(change_id),
            params={"generation": self._generation, "deadline": self._deadline},
        )
        await self._call_all(FT_UTILITY_METHOD, request)
        # RECOVER bypasses the busy loop. An ordinary utility confirms that
        # every loop is available again and has drained its old outputs.
        await self._call_all(
            "afd_barrier", str(change_id), self._generation, self._deadline
        )

    async def _run(self, change: Change) -> None:
        change_id = change.change_id
        args = (str(change_id), self._generation, self._deadline)
        try:
            if self._clock() >= self._deadline:
                raise TimeoutError
            if change.phase == "startup":
                await self._call_all("afd_verify_replacement", *args)
            else:
                await self._prepare(change_id)
                change = replace(change, phase="rebuild")
                self._changes[change_id] = change
                store = self._targets[change_id].store_endpoint
                await self._call_all("afd_rebuild", *args, store.host, store.port)
                await self._call_all("afd_resume", *args)
                self._generation += 1
        except TimeoutError:
            change = replace(change, status="failed", error="recovery deadline expired")
        except (asyncio.CancelledError, Exception) as exc:
            # Engine exceptions can contain model inputs or credentials.
            change = replace(change, status="failed", error=type(exc).__name__)
        else:
            change = replace(change, status="ready")
        if self._changes[change_id].status == "pending":
            self._changes[change_id] = change
