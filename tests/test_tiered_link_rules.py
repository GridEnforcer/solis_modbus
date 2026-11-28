"""The tiered loop follows the batch poller's link rules (ge-3gq1 on 4.6.0).

The tiered poller reads outside get_modbus_updates, so DataRetrieval wraps its
read and can_poll callbacks: exception 5 starts the same backoff (#584), a link
found down requests check_connection at once (#556), and a good read ends an
exception-5 episode.
"""

import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from custom_components.solis_modbus.const import MODBUS_ACKNOWLEDGE
from custom_components.solis_modbus.data.enums import PollSpeed
from custom_components.solis_modbus.data_retrieval import _NOT_READY_BACKOFF_INITIAL_S, DataRetrieval


class _Clock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def module(self) -> SimpleNamespace:
        return SimpleNamespace(monotonic=lambda: self.now, perf_counter=time.perf_counter)


def _rig():
    clock = _Clock()
    calls: list[int] = []
    result = {"value": ([1, 2], None)}

    async def read(start: int, count: int):
        calls.append(start)
        vals, exc = result["value"]
        if vals is None:
            return None, exc
        return [vals[0]] * count, None

    controller = MagicMock()
    controller.host = "10.0.0.113"
    controller.slave = 1
    controller.enabled = True
    controller.connected = MagicMock(return_value=True)
    controller.connection_count = 1
    controller.last_read_unanswered = False
    controller.last_modbus_success = datetime.now(UTC)
    controller.poll_speed = {PollSpeed.FAST: 10, PollSpeed.NORMAL: 15, PollSpeed.SLOW: 30}
    controller.async_read_input_registers_with_exception = AsyncMock(side_effect=read)
    controller.async_read_holding_registers_with_exception = AsyncMock(side_effect=read)
    controller.sensor_groups = []

    hass = MagicMock()
    hass.is_running = False
    hass.async_create_background_task = MagicMock(side_effect=lambda coro, name: coro.close())
    retrieval = DataRetrieval(hass, controller)
    retrieval.first_poll = False
    return SimpleNamespace(clock=clock, calls=calls, result=result, controller=controller, hass=hass, retrieval=retrieval)


async def _read(rig, start: int = 33116, count: int = 1):
    with patch("custom_components.solis_modbus.data_retrieval.time", rig.clock.module()):
        return await rig.retrieval._tiered_read(start, count, False)


def _can_poll(rig) -> bool:
    with patch("custom_components.solis_modbus.data_retrieval.time", rig.clock.module()):
        return rig.retrieval._tiered_can_poll()


async def test_exception_5_pauses_the_tiered_loop_until_backoff_expires():
    rig = _rig()
    rig.result["value"] = (None, MODBUS_ACKNOWLEDGE)

    assert await _read(rig) == (None, MODBUS_ACKNOWLEDGE)
    assert not _can_poll(rig)  # paused: the 1 s loop sends nothing

    rig.clock.now += _NOT_READY_BACKOFF_INITIAL_S - 1
    assert not _can_poll(rig)
    rig.clock.now += 1
    assert _can_poll(rig)  # backoff over: one more try is allowed
    rig.controller.force_close.assert_not_called()


async def test_good_read_ends_the_exception_5_episode():
    rig = _rig()
    rig.result["value"] = (None, MODBUS_ACKNOWLEDGE)
    await _read(rig)
    rig.clock.now += _NOT_READY_BACKOFF_INITIAL_S
    rig.result["value"] = ([7], None)

    assert await _read(rig) == ([7], None)
    assert rig.retrieval._not_ready_since is None
    assert rig.retrieval._not_ready_delay == _NOT_READY_BACKOFF_INITIAL_S
    assert _can_poll(rig)


async def test_link_found_down_requests_reconnect_now():
    rig = _rig()
    rig.controller.connected.return_value = False

    assert not _can_poll(rig)
    rig.hass.async_create_background_task.assert_called_once()


async def test_read_that_drops_the_link_requests_reconnect():
    rig = _rig()

    async def drop(start: int, count: int):
        rig.controller.connected.return_value = False
        return None, None

    rig.controller.async_read_input_registers_with_exception = AsyncMock(side_effect=drop)
    assert await _read(rig) == (None, None)
    rig.hass.async_create_background_task.assert_called_once()


async def test_plain_failed_read_on_a_live_link_does_not_reconnect_or_pause():
    rig = _rig()
    rig.result["value"] = (None, 2)  # illegal data address: frame-level, link fine

    assert await _read(rig) == (None, 2)
    rig.hass.async_create_background_task.assert_not_called()
    assert _can_poll(rig)
