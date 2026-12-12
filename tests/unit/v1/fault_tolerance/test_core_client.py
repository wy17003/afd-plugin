# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

import pytest

from afd_plugin.v1.fault_tolerance.core_client import AFDRecoveryDriver
from tests.unit.fakes.fault_tolerance import (
    CHANGE,
    NEXT,
    anyio_backend,  # noqa: F401
    ft_wire,  # noqa: F401
    target,
)
from tests.unit.fakes.fault_tolerance import (
    UtilityClient as Client,
)


@pytest.mark.anyio
async def test_prepare_checks_loop_availability_and_rebuild_advances_generation():
    client = Client()
    driver = await AFDRecoveryDriver.connect(client)
    assert await driver.prepare(CHANGE, 100) == [0, 1]
    assert await driver.rebuild(target(), 100) == [0, 1]
    assert await driver.prepare(NEXT, 200) == [0, 1]
    assert client.messages == [
        ("afd_recovery_rank",),
        (
            "handle_fault_tolerance",
            "recover_afd",
            str(CHANGE),
            {"generation": 0, "deadline": 100},
        ),
        ("afd_barrier", str(CHANGE), 0, 100),
        ("afd_rebuild", str(CHANGE), 0, 100, "a0", 12502),
        ("afd_resume", str(CHANGE), 0, 100),
        (
            "handle_fault_tolerance",
            "recover_afd",
            str(NEXT),
            {"generation": 1, "deadline": 200},
        ),
        ("afd_barrier", str(NEXT), 1, 200),
    ]


@pytest.mark.anyio
async def test_one_mismatched_worker_prevents_resume_for_the_entire_service():
    client = Client(fail_at="afd_rebuild")
    driver = await AFDRecoveryDriver.connect(client)
    await driver.prepare(CHANGE, 100)
    with pytest.raises(RuntimeError, match="mismatched"):
        await driver.rebuild(target(), 100)
    assert "afd_resume" not in {message[0] for message in client.messages}


@pytest.mark.anyio
async def test_replacement_only_verifies_its_own_startup():
    client = Client()
    driver = await AFDRecoveryDriver.connect(client)
    assert await driver.verify_replacement(CHANGE, 100) == [0, 1]
    assert client.messages == [
        ("afd_recovery_rank",),
        ("afd_verify_replacement", str(CHANGE), 0, 100),
    ]


@pytest.mark.anyio
async def test_unconfirmed_rank_cannot_receive_reserved_ft_commands():
    client = Client(fail_at="afd_recovery_rank")
    with pytest.raises(RuntimeError, match="mismatched"):
        await AFDRecoveryDriver.connect(client)
    assert client.messages == [("afd_recovery_rank",)]
