# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The AFDConnectManager driver for vLLM's asynchronous MP frontend."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import AsyncMPClient

    from afd_plugin.v1.fault_tolerance.topology import TargetTopology


RECOVER = "recover_afd"


class AFDRecoveryDriver:
    """Address all local TP1 EngineCores. Use connect at frontend startup."""

    def __init__(self, client: AsyncMPClient, startup_ranks: list[int]) -> None:
        self._client = client
        self._generation = 0
        self._ranks = list(client.engine_ranks_managed)
        if not self._ranks or self._ranks != list(range(len(self._ranks))):
            raise ValueError("AFD recovery requires contiguous local EngineCore ranks")
        self._check("afd_recovery_rank", startup_ranks)

    @classmethod
    async def connect(cls, client: AsyncMPClient) -> AFDRecoveryDriver:
        # The pin unconditionally dereferences ft_sentinel for FT_UTILITY_METHOD.
        # Probe with an ordinary utility before sending any such requests.
        ranks = await client.call_utility_all_async("afd_recovery_rank")
        return cls(client, ranks)

    def _check(self, method: str, ranks: list[int]) -> list[int]:
        if any(type(rank) is not int for rank in ranks) or ranks != self._ranks:
            raise RuntimeError(f"incomplete or mismatched AFD replies for {method}")
        return ranks

    async def _all(
        self, method: str, change_id: UUID, deadline: float, *args: str | int
    ) -> list[int]:
        ranks = await self._client.call_utility_all_async(
            method, str(change_id), self._generation, deadline, *args
        )
        return self._check(method, ranks)

    async def prepare(self, change_id: UUID, deadline: float) -> list[int]:
        # Load vLLM only inside the engine frontend.
        from vllm.v1.fault_tolerance.engine_core_sentinel import FT_UTILITY_METHOD
        from vllm.v1.fault_tolerance.utils import FaultToleranceRequest

        request = FaultToleranceRequest(
            instruction=RECOVER,
            request_id=str(change_id),
            params={"generation": self._generation, "deadline": deadline},
        )
        ranks = await self._client.call_utility_all_async(FT_UTILITY_METHOD, request)
        self._check(RECOVER, ranks)
        # RECOVER bypasses the busy loop. Only a subsequent ordinary utility
        # can establish that the loop is back and all old outputs are drained.
        return await self._all("afd_barrier", change_id, deadline)

    async def rebuild(self, target: TargetTopology, deadline: float) -> list[int]:
        endpoint = target.store_endpoint
        await self._all(
            "afd_rebuild", target.change_id, deadline, endpoint.host, endpoint.port
        )
        ranks = await self._all("afd_resume", target.change_id, deadline)
        self._generation += 1
        return ranks

    async def verify_replacement(self, change_id: UUID, deadline: float) -> list[int]:
        return await self._all("afd_verify_replacement", change_id, deadline)
