# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A controlled engine boundary for frontend tests."""

import asyncio
import sys
from types import SimpleNamespace
from uuid import UUID

import pytest

from afd_plugin.v1.fault_tolerance.topology import Membership, TargetTopology
from tests.unit.fakes.vllm_config import npu_vllm_config

CHANGE = UUID("4ff3de0f-c22f-495e-9470-432cf18bf696")
NEXT = UUID("bcfd1ced-2d6d-431a-9284-a49214cd9740")
MEMBERS = Membership.model_validate(
    {
        "attention": [{"instance_id": 10, "ranks": 2}, {"instance_id": 11, "ranks": 1}],
        "ffn": [{"instance_id": 16, "ranks": 1}, {"instance_id": 17, "ranks": 2}],
    }
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def service_config(*, replacement=False):
    config = npu_vllm_config(
        role="ffn" if replacement else "attention",
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        data_parallel_size=2,
        data_parallel_size_local=2,
        _api_process_count=1,
        num_attention_ranks=3,
        num_ffn_ranks=3,
    )
    afd = config.additional_config["afd"]
    afd.update(host="a0", port=12501, dp_rank_offset=0)
    if replacement:
        del afd["dp_rank_offset"]
        afd.update(port=12502, ep_rank_offset=1, change_id=str(CHANGE))
    return config


def target(**fields):
    return TargetTopology.model_validate(
        MEMBERS.model_dump()
        | {
            "change_id": CHANGE,
            "replacement": 17,
            "store_endpoint": {"host": "a0", "port": 12502},
            "afd": {"role": "attention", "dp_rank_offset": 0},
        }
        | fields
    )


@pytest.fixture(autouse=True)
def ft_wire(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.fault_tolerance.engine_core_sentinel",
        SimpleNamespace(FT_UTILITY_METHOD="handle_fault_tolerance"),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.fault_tolerance.utils",
        SimpleNamespace(FaultToleranceRequest=SimpleNamespace),
    )


class UtilityClient:
    engine_ranks_managed = [0, 1]

    def __init__(self, fail_at=None, *, failure=None):
        self.fail_at = fail_at
        self.failure = [0, 0] if failure is None else failure
        self.messages = []

    async def call_utility_all_async(self, method, *args):
        if method == "handle_fault_tolerance":
            (request,) = args
            args = (request.instruction, request.request_id, request.params)
        self.messages.append((method, *args))
        if self.fail_at == method:
            if isinstance(self.failure, BaseException):
                raise self.failure
            return self.failure
        return [0, 1]


class PausedClient(UtilityClient):
    """Hold a local engine reply until the frontend test releases it."""

    def __init__(
        self, fail_at=None, *, failure=None, pause_at="handle_fault_tolerance"
    ):
        super().__init__(fail_at, failure=failure)
        self.pause_at = pause_at
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()

    async def call_utility_all_async(self, method, *args):
        try:
            result = await super().call_utility_all_async(method, *args)
            if method in (self.pause_at, "afd_verify_replacement"):
                self.started.set()
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    # Model an RPC that delivers a late reply despite cancellation.
                    self.cancelled.set()
                    await self.release.wait()
            return result
        finally:
            if (
                method in ("afd_resume", "afd_verify_replacement", self.fail_at)
                or self.cancelled.is_set()
            ):
                self.finished.set()
