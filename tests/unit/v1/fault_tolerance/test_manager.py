# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
import asyncio

import pytest

from afd_plugin.config import parse_afd_config
from afd_plugin.v1.fault_tolerance.manager import (
    AFDConnectManager,
    TopologyConflictError,
)
from tests.unit.fakes.fault_tolerance import (
    CHANGE,
    NEXT,
    Driver,
    service_config,
    target,
)
from tests.unit.fakes.fault_tolerance import anyio_backend as anyio_backend

pytestmark = pytest.mark.anyio


@pytest.fixture
def driver():
    return Driver()


@pytest.fixture
def manager(driver):
    return AFDConnectManager(parse_afd_config(service_config()), 2, driver)


async def test_retries_share_one_deadline_and_never_replay_retired_changes(driver):
    now = 1.0
    config = parse_afd_config(service_config())
    manager = AFDConnectManager(config, 2, driver, clock=lambda: now)
    change = manager.on_topology(target())
    await driver.started.wait()
    assert change.status == "pending"
    assert not manager.accepting_requests
    now += 10
    assert manager.on_topology(target()) == change
    with pytest.raises(TopologyConflictError):
        manager.on_topology(target(replacement=11))
    with pytest.raises(TopologyConflictError):
        manager.on_topology(target(change_id=NEXT, previous_change_id=CHANGE))
    driver.release.set()
    await driver.finished.wait()
    assert manager.accepting_requests
    assert manager.get_change(CHANGE).status == "ready"
    with pytest.raises(TopologyConflictError):
        manager.on_topology(target(change_id=NEXT))
    with pytest.raises(TopologyConflictError):
        manager.on_topology(target(change_id=NEXT, previous_change_id=CHANGE))
    driver.finished.clear()
    manager.on_topology(
        target(
            change_id=NEXT,
            previous_change_id=CHANGE,
            store_endpoint={"host": "a0", "port": 12503},
        )
    )
    assert manager.on_topology(target()).status == "ready"
    assert not manager.accepting_requests
    await driver.finished.wait()
    assert driver.messages == [
        ("prepare", CHANGE, 31),
        ("rebuild", CHANGE, 31),
        ("prepare", NEXT, 41),
        ("rebuild", NEXT, 41),
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"replacement": 10},
        {"replacement": 42},
        {"afd": {"role": "attention", "dp_rank_offset": 2}},
        {"ffn": [{"instance_id": 16, "ranks": 2}, {"instance_id": 17, "ranks": 2}]},
        {"ffn": [{"instance_id": 10, "ranks": 1}, {"instance_id": 17, "ranks": 2}]},
        {
            "attention": [
                {"instance_id": 11, "ranks": 1},
                {"instance_id": 10, "ranks": 2},
            ]
        },
        {"store_endpoint": {"host": "a0", "port": 12501}},
    ],
)
async def test_conflicts_leave_admission_open(manager, fields):
    with pytest.raises(TopologyConflictError):
        manager.on_topology(target(**fields))
    assert manager.accepting_requests
    assert manager.get_change(CHANGE) is None


async def test_motor_supplies_remote_slots_on_first_recovery(manager, driver):
    driver.release.set()
    remote = [{"instance_id": 30, "ranks": 2}, {"instance_id": 31, "ranks": 1}]
    manager.on_topology(target(ffn=remote, replacement=31))
    await driver.finished.wait()
    assert manager.get_change(CHANGE).status == "ready"
    with pytest.raises(TopologyConflictError, match="service slots"):
        manager.on_topology(
            target(
                change_id=NEXT,
                previous_change_id=CHANGE,
                store_endpoint={"host": "a0", "port": 12503},
            )
        )
    assert manager.accepting_requests


async def test_expiry_closes_admission_before_unresponsive_driver_returns(driver):
    now = 10.0
    config = parse_afd_config(service_config())
    manager = AFDConnectManager(config, 2, driver, clock=lambda: now)
    manager.on_topology(target())
    await driver.started.wait()
    now += config.control_timeout_s
    failure = manager.get_change(CHANGE)
    assert failure.status == "failed"
    await driver.cancelled.wait()
    driver.release.set()
    await driver.finished.wait()
    assert manager.on_topology(target()) == failure
    assert driver.messages == [("prepare", CHANGE, now)]
    assert not manager.accepting_requests


@pytest.mark.parametrize(
    ("prepared", "failure"),
    [
        ([0], None),
        ([0, 0], None),
        ([False, 1], None),
        ([0, 1], RuntimeError("private")),
        ([0, 1], asyncio.CancelledError()),
    ],
)
async def test_prepare_failure_never_rebuilds(manager, driver, prepared, failure):
    driver.prepared = prepared
    driver.failure = failure
    driver.release.set()
    manager.on_topology(target())
    await driver.finished.wait()
    result = manager.get_change(CHANGE)
    assert result.status == "failed" and result.phase == "prepare"
    assert "private" not in result.error
    assert [name for name, _, _ in driver.messages] == ["prepare"]
    assert not manager.accepting_requests


@pytest.mark.parametrize("replacement", [True, False])
async def test_missing_verification_keeps_service_paused(driver, replacement):
    config = parse_afd_config(service_config(replacement=replacement))
    manager = AFDConnectManager(config, 2, driver)
    driver.ready = [0]
    driver.release.set()
    manager.engine_started()
    if not replacement:
        manager.on_topology(target())
    await driver.finished.wait()
    assert manager.get_change(CHANGE).status == "failed"
    assert not manager.accepting_requests


async def test_replacement_only_verifies_startup(driver):
    config = parse_afd_config(service_config(replacement=True))
    manager = AFDConnectManager(config, 2, driver, clock=lambda: 0)
    manager.engine_started()
    manager.engine_started()
    await driver.started.wait()
    assert manager.get_change(CHANGE).status == "pending"
    assert not manager.accepting_requests
    driver.release.set()
    await driver.finished.wait()
    assert manager.get_change(CHANGE).status == "ready"
    assert manager.accepting_requests
    assert driver.messages == [("startup", CHANGE, config.control_timeout_s)]
