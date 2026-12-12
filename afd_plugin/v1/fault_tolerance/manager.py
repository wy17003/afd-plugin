# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One recovery manager per API frontend, confined to its asyncio loop."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, Protocol
from uuid import UUID

from afd_plugin.config import AFDConfig, validate_recovery_config
from afd_plugin.v1.fault_tolerance.topology import (
    Assignment,
    StoreEndpoint,
    TargetTopology,
)


class TopologyConflictError(ValueError):
    """A well-formed topology conflicts with this service or an earlier round."""


class RecoveryUnavailableError(RuntimeError):
    """The engine does not provide a recovery driver."""


class RecoveryDriver(Protocol):
    """Async engine boundary. Never block the frontend event loop.

    Return each local rank exactly once after its terminal acknowledgement, raising
    on the first failure. The executor filters stale generations and PIDs.
    """

    async def prepare(self, change_id: UUID, deadline: float) -> list[int]:
        """Wait for PREPARED and main-loop availability, never just ACCEPTED."""
        ...

    async def rebuild(self, target: TargetTopology, deadline: float) -> list[int]:
        """Return after old group retirement and new-group verification."""
        ...

    async def verify_replacement(self, change_id: UUID, deadline: float) -> list[int]:
        """Verify a restarted service without cancelling or retiring a group."""
        ...


@dataclass(frozen=True)
class Change:
    change_id: UUID
    status: Literal["pending", "ready", "failed"]
    phase: Literal["prepare", "rebuild", "startup"]
    error: str | None = None


class AFDConnectManager:
    """Own admission and the absolute deadline from acceptance to validation."""

    def __init__(
        self,
        config: AFDConfig,
        local_size: int,
        driver: RecoveryDriver | None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        validate_recovery_config(config)
        self._driver = driver
        self._local_ranks = list(range(local_size))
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

    @property
    def accepting_requests(self) -> bool:
        if self._current is None:
            return True
        change = self._changes.get(self._current)
        return change is not None and change.status == "ready"

    def engine_started(self) -> None:
        """Track a replacement's own startup. Ordinary startups have no round."""
        if self._current is not None and self._current not in self._changes:
            self._start(Change(self._current, "pending", "startup"))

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
        if self._driver is None:
            raise RecoveryUnavailableError("AFD recovery driver is unavailable")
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
        if self._driver is None:
            change = replace(
                change, status="failed", error="recovery driver unavailable"
            )
        self._changes[change.change_id] = change
        if self._driver is not None:
            self._deadline = self._clock() + self._timeout
            loop = asyncio.get_running_loop()
            timer = loop.call_later(self._timeout, self._expire, change.change_id)
            self._task = loop.create_task(self._run(change, self._deadline))
            self._task.add_done_callback(lambda _: timer.cancel())
        return change

    def _expire(self, change_id: UUID) -> None:
        change = self._changes.get(change_id)
        if change is None or change.status != "pending":
            return
        # Publish failure *before* asking the driver to stop. An engine RPC
        # may be unable to return, or deliver stale success after cancellation.
        self._changes[change_id] = replace(
            change, status="failed", error="recovery deadline expired"
        )
        if self._task is not None:
            self._task.cancel()

    async def leave_group(self, change_id: UUID, deadline: float) -> None:
        """Quiesce every rank. The old communication group remains live."""
        assert self._driver is not None
        prepared = await self._driver.prepare(change_id, deadline)
        self._check_result(prepared, deadline)

    async def rebuild_group(self, target: TargetTopology, deadline: float) -> None:
        assert self._driver is not None
        ready = await self._driver.rebuild(target, deadline)
        self._check_result(ready, deadline)

    def _check_result(self, ranks: list[int], deadline: float) -> None:
        if self._clock() >= deadline or (
            self._current is not None
            and self._changes[self._current].status != "pending"
        ):
            raise TimeoutError
        if (
            any(type(rank) is not int for rank in ranks)
            or sorted(ranks) != self._local_ranks
        ):
            raise RuntimeError("incomplete or duplicate local ranks")

    async def _run(self, change: Change, deadline: float) -> None:
        assert self._driver is not None
        change_id = change.change_id
        try:
            if self._clock() >= deadline:
                raise TimeoutError
            if change.phase == "startup":
                ready = await self._driver.verify_replacement(change_id, deadline)
                self._check_result(ready, deadline)
            else:
                await self.leave_group(change_id, deadline)
                change = replace(change, phase="rebuild")
                self._changes[change_id] = change
                await self.rebuild_group(self._targets[change_id], deadline)
        except TimeoutError:
            change = replace(change, status="failed", error="recovery deadline expired")
        except (asyncio.CancelledError, Exception) as exc:
            # Engine exceptions can contain model inputs or credentials.
            change = replace(change, status="failed", error=type(exc).__name__)
        else:
            change = replace(change, status="ready")
        if self._changes[change_id].status == "pending":
            self._changes[change_id] = change
