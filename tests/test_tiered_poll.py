"""Tiered poll profile (tiered_poll.py): plan, schedule and the tick loop.

Uses the real hybrid sensor map for the plan and a fake link with a
simulated clock for the loop. The latency model and the 310 ms gap are the
ones measured on an S6-EH3P20K-H behind an S2-WL-ST (2026-11-17/18).
"""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest

from custom_components.solis_modbus.data.enums import InverterFeature, PollSpeed
from custom_components.solis_modbus.sensor_data.hybrid_sensors import hybrid_sensors
from custom_components.solis_modbus.tiered_poll import (
    CONTROL_FRAME,
    FLAG_FRAME,
    GRID_EVERY_TICKS,
    HOURLY,
    INTER_FRAME_S,
    ISLAND_EXTRA,
    ISLAND_EXTRA_SKIP_EVERY,
    ISLAND_MAX_FRAME_REGS,
    MAX_SIDE_FRAME_REGS,
    METER_FRAME,
    ONCE,
    PORT_FRAME,
    Frame,
    TieredPoller,
    TierSchedule,
    build_island_frames,
    build_plan,
    est_latency,
    meter_frame,
    port_frame,
)


def _group(definition: dict) -> SimpleNamespace:
    """A SolisSensorGroup-like object from a sensor_data definition."""
    sensors = [SimpleNamespace(registrars=[int(r) for r in e["register"]]) for e in definition.get("entities", [])]
    regs = [r for s in sensors for r in s.registrars]
    poll_speed = definition.get("poll_speed", PollSpeed.NORMAL)
    return SimpleNamespace(sensors=sensors, start_register=min(regs), poll_speed=poll_speed)


# The groups a single-battery hybrid without a parallel stack polls (the bench S6-EH3P):
# 4.6.0 added BAT2 and parallel groups that are only created when those features are on.
# The bench has no second meter and no AC coupling either (entity registry 2026-11-29).
_NOT_ON_BENCH = {
    InverterFeature.BATTERY2,
    InverterFeature.PARALLEL,
    InverterFeature.PARALLEL_READINGS,
    InverterFeature.DUAL_METER,
    InverterFeature.AC_COUPLING,
}


def _hybrid_groups() -> list[SimpleNamespace]:
    return [_group(d) for d in hybrid_sensors if d.get("entities") and not _NOT_ON_BENCH & set(d.get("feature_requirement", []))]


def _polled(groups) -> set[int]:
    return {r for g in groups for s in g.sensors for r in s.registrars}


class TestBuildPlan:
    def test_control_frame_is_used_for_a_hybrid_map(self):
        control, _frames = build_plan(_hybrid_groups())
        assert control == CONTROL_FRAME

    def test_every_polled_register_is_read_exactly_once_per_plan(self):
        groups = _hybrid_groups()
        control, frames = build_plan(groups)
        covered = set(range(control[0], control[0] + control[1]))
        for f in frames:
            frame_regs = set(range(f.start, f.start + f.count))
            assert not frame_regs & covered, f"frame {f.start}+{f.count} overlaps the control frame"
        for reg in _polled(groups):
            in_ctrl = control[0] <= reg < control[0] + control[1]
            in_frames = [f for f in frames if f.covers(reg)]
            assert in_ctrl or in_frames, f"register {reg} is never read"

    def test_frames_fit_beside_the_control_frame(self):
        _control, frames = build_plan(_hybrid_groups())
        for f in frames:
            assert f.count <= MAX_SIDE_FRAME_REGS
            # a frame never mixes input and holding registers
            assert (f.start >= 40000) == (f.end >= 40000)

    @pytest.mark.parametrize(
        ("register", "tier"),
        [
            (43137, 1),  # off-grid floor: 10 s
            (33217, 1),  # Battery Current Fast (mirror frame): 10 s on grid
            (43024, 1),  # backup SoC and every other SoC level: 10 s (2026-11-29)
            (43010, 1),  # max charge SoC: 10 s
            (43677, 1),  # whether the off-grid floor applies: 10 s
            (33022, 3),  # clock and PV energy: 5 min
            (33161, 3),  # battery/grid energy: 5 min
            (43141, HOURLY),  # time-charging, unused: 1 h
            (43707, HOURLY),  # grid time of use V2, unused: 1 h
            (43117, 2),  # battery max currents: 60 s
            (44100, 2),  # dispatch block: 60 s
        ],
    )
    def test_agreed_tiers(self, register, tier):
        _control, frames = build_plan(_hybrid_groups())
        owners = [f for f in frames if f.covers(register)]
        if not owners:
            pytest.skip(f"register {register} is not in this sensor map")
        assert owners[0].tier == tier

    def test_no_control_frame_when_nothing_is_polled_there(self):
        groups = [SimpleNamespace(sensors=[SimpleNamespace(registrars=[3000, 3001])], start_register=3000, poll_speed=PollSpeed.FAST)]
        control, frames = build_plan(groups)
        assert control is None
        assert [(f.start, f.count) for f in frames] == [(3000, 2)]


class TestSchedule:
    @staticmethod
    def _always(_frame):
        return True

    def test_once_frame_is_read_once(self):
        f = Frame(33000, 4, ONCE)
        s = TierSchedule([f])
        assert s.pick(0.0, self._always) is f
        s.done(f, 0.0)
        assert s.pick(10_000.0, self._always) is None

    def test_latest_relative_to_its_interval_goes_first(self):
        fast = Frame(33049, 10, 1, last=0.0)  # 10 s tier, 12 s old -> 1.2
        slow = Frame(33161, 20, 2, last=0.0)  # 60 s tier, 12 s old -> 0.2
        s = TierSchedule([slow, fast])
        assert s.pick(12.0, self._always) is fast

    def test_not_due_before_its_interval(self):
        f = Frame(33049, 10, 1, last=0.0)
        s = TierSchedule([f])
        assert s.pick(5.0, self._always) is None
        assert s.pick(9.6, self._always) is f  # due half a tick early

    def test_trigger_queues_the_setting_frame_and_gets_every_other_slot(self):
        setting = Frame(43110, 9, 2, last=0.0)
        live = Frame(33049, 10, 1, last=0.0)
        s = TierSchedule([setting, live])
        s.watch({33132: 49})  # first value: no trigger
        s.watch({33132: 51})  # change -> 43110 frame
        assert s.trigger_count == 1
        first = s.pick(20.0, self._always)
        assert first is setting
        s.done(first, 20.0)
        # live is due; the trigger queue is empty again
        assert s.pick(20.0, self._always) is live

    def test_split_replaces_a_refused_merged_frame(self):
        merged = Frame(43070, 12, 3, parts=((43070, 1), (43073, 2), (43081, 1)))
        s = TierSchedule([merged])
        s.split(merged)
        assert [(f.start, f.count) for f in s.frames] == [(43070, 1), (43073, 2), (43081, 1)]

    def test_frames_that_do_not_fit_are_skipped_for_ones_that_do(self):
        big = Frame(43707, 37, 3)
        small = Frame(43483, 6, 3)
        s = TierSchedule([big, small])
        assert s.pick(0.0, lambda f: f.count <= 10) is small


class FakeLink:
    """Simulated datalogger: clock, gap and latency as measured on the bench."""

    def __init__(self, island: bool = False, refuse: set[tuple[int, int]] | None = None):
        self.t = 0.0
        self.last_end = -1.0
        self.reads: list[tuple[float, int, int]] = []
        self.cache: dict[int, int] = {33116: 1 if island else 0}
        self.refuse = refuse or set()
        self.writes_pending = False

    def clock(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)

    async def read(self, start: int, count: int, _holding: bool):
        self.t = max(self.t, self.last_end + INTER_FRAME_S)
        self.reads.append((self.t, start, count))
        self.t += est_latency(count) - 0.03  # actual latency, without the planning margin
        self.last_end = self.t
        if (start, count) in self.refuse:
            return None, 2
        return [start % 100] * count, None

    def apply(self, start: int, values: list[int]) -> None:
        for i, v in enumerate(values):
            if start + i != 33116:  # keep the island flag under test control
                self.cache[start + i] = v


def _poller(link: FakeLink, frames=None, control=CONTROL_FRAME, **kw) -> TieredPoller:
    if frames is None:
        control, frames = build_plan(_hybrid_groups())
        kw.setdefault("island_frames", build_island_frames(_hybrid_groups(), control))
    return TieredPoller(
        control,
        frames,
        read=link.read,
        apply=link.apply,
        can_poll=lambda: True,
        writes_pending=lambda: link.writes_pending,
        cached=link.cache.get,
        clock=link.clock,
        sleep=link.sleep,
        **kw,
    )


async def _run_for(poller: TieredPoller, link: FakeLink, seconds: float) -> None:
    def stop_when_done():
        if link.t >= seconds:
            poller.stopped = True

    poller._on_tick = stop_when_done
    await asyncio.wait_for(poller.run(), timeout=30)


class TestPoller:
    async def test_control_frame_every_second(self):
        link = FakeLink()
        poller = _poller(link)
        await _run_for(poller, link, 120)
        starts = [t for t, s, c in link.reads if (s, c) == CONTROL_FRAME]
        periods = [b - a for a, b in zip(starts, starts[1:], strict=False)]
        assert len(starts) >= 119
        assert max(periods) <= 1.0 + 1e-6

    async def test_tier_1_refreshes_within_about_its_interval(self):
        link = FakeLink()
        poller = _poller(link)
        await _run_for(poller, link, 180)
        tier1 = [f for f in poller.schedule.frames if f.tier == 1]
        assert tier1
        for f in tier1:
            times = [t for t, s, c in link.reads if (s, c) == (f.start, f.count)]
            gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
            assert gaps, f"tier-1 frame {f.start} read once or never"
            assert max(gaps[1:] or gaps) <= 20.0  # 10 s target; first pass excluded

    async def test_island_reads_33217_every_tick_but_every_tenth(self):
        link = FakeLink(island=True)
        poller = _poller(link)
        await _run_for(poller, link, 60)
        extra = [t for t, s, c in link.reads if (s, c) == ISLAND_EXTRA]
        control = [t for t, s, c in link.reads if (s, c) == CONTROL_FRAME]
        expected = len(control) - len(control) // ISLAND_EXTRA_SKIP_EVERY
        assert abs(len(extra) - expected) <= 1
        gaps = [b - a for a, b in zip(extra, extra[1:], strict=False)]
        assert max(gaps) <= 2.0 + 1e-6

    async def test_island_reads_only_the_island_set_and_keeps_its_tiers(self):
        link = FakeLink(island=True)
        poller = _poller(link)
        await _run_for(poller, link, 900)
        island = poller.island_schedule.frames
        allowed = {(f.start, f.count) for f in island} | {CONTROL_FRAME, ISLAND_EXTRA}
        assert {(s, c) for _t, s, c in link.reads} <= allowed
        for f in island:
            times = [t for t, s, c in link.reads if (s, c) == (f.start, f.count)]
            gaps = [b - a for a, b in zip(times, times[1:], strict=False)][1:]
            # One island frame per ISLAND_EXTRA_SKIP_EVERY ticks, shared by the set:
            # tier 1 rotates through its frames, tier 2 gets a slot about every 5 min.
            n_tier1 = len([x for x in island if x.tier == 1])
            limit = ISLAND_EXTRA_SKIP_EVERY * (n_tier1 + 1) + 10.0 if f.tier == 1 else 400.0
            assert gaps and max(gaps) <= limit, f"island frame {f.start}+{f.count} ages {gaps}"

    async def test_no_island_extra_on_grid(self):
        link = FakeLink(island=False)
        poller = _poller(link)
        await _run_for(poller, link, 30)
        assert not [r for r in link.reads if (r[1], r[2]) == ISLAND_EXTRA and r[1] != 33200]

    async def test_pending_writes_hold_back_tier_frames(self):
        link = FakeLink()
        link.writes_pending = True
        poller = _poller(link)
        await _run_for(poller, link, 20)
        assert {(s, c) for _t, s, c in link.reads} == {CONTROL_FRAME}

    async def test_refused_merged_frame_is_split_and_read_in_parts(self):
        merged = Frame(43070, 12, 1, parts=((43070, 1), (43073, 2), (43081, 1)))
        link = FakeLink(refuse={(43070, 12)})
        poller = _poller(link, frames=[merged], control=CONTROL_FRAME)
        await _run_for(poller, link, 15)
        read = {(s, c) for _t, s, c in link.reads}
        assert {(43070, 1), (43073, 2), (43081, 1)} <= read

    async def test_every_frame_ends_before_the_next_tick(self):
        link = FakeLink()
        poller = _poller(link)
        await _run_for(poller, link, 120)
        control_starts = [t for t, s, c in link.reads if (s, c) == CONTROL_FRAME]
        ends = {t: t + est_latency(c) - 0.03 for t, s, c in link.reads if (s, c) != CONTROL_FRAME}
        for start, end in ends.items():
            nxt = next((c for c in control_starts if c > start), math.inf)
            assert end + INTER_FRAME_S <= nxt + 1e-6


def _retrieval(profile: str):
    """A DataRetrieval with a mocked hass/controller, as in test_data_retrieval."""
    from unittest.mock import AsyncMock, MagicMock

    from custom_components.solis_modbus.data_retrieval import DataRetrieval

    hass = MagicMock()
    hass.is_running = False

    def _bg(coro, _name):
        coro.close()  # never run in this test
        return MagicMock()

    hass.async_create_background_task = MagicMock(side_effect=_bg)
    controller = MagicMock()
    controller.host, controller.slave, controller.device_id = "192.168.1.122", 1, 1
    controller.poll_speed = {PollSpeed.FAST: 10, PollSpeed.NORMAL: 15, PollSpeed.SLOW: 30}
    controller.sensor_groups = _hybrid_groups()
    controller.write_queue = asyncio.Queue()
    retrieval = DataRetrieval(hass, controller, poll_profile=profile)
    retrieval.check_connection = AsyncMock()
    return retrieval, hass, controller


class TestDataRetrievalWiring:
    async def test_tiered_profile_replaces_the_interval_timers(self):
        from unittest.mock import patch

        from custom_components.solis_modbus.const import POLL_PROFILE_TIERED

        retrieval, hass, _controller = _retrieval(POLL_PROFILE_TIERED)
        with patch("custom_components.solis_modbus.data_retrieval.async_track_time_interval") as track:
            await retrieval.poll_controller()
        assert track.call_count == 1  # only the connection watchdog
        assert hass.async_create_background_task.call_count == 2  # tiered loop + write queue
        assert retrieval._tiered is not None
        assert retrieval._tiered.control == CONTROL_FRAME

    async def test_full_profile_keeps_the_interval_timers(self):
        from unittest.mock import patch

        from custom_components.solis_modbus.const import POLL_PROFILE_FULL

        retrieval, hass, _controller = _retrieval(POLL_PROFILE_FULL)
        with patch("custom_components.solis_modbus.data_retrieval.async_track_time_interval") as track:
            await retrieval.poll_controller()
        assert track.call_count == 4  # watchdog + fast/normal/slow
        assert hass.async_create_background_task.call_count == 1
        assert retrieval._tiered is None

    async def test_writes_pending_follows_the_write_queue(self):
        from custom_components.solis_modbus.const import POLL_PROFILE_TIERED

        retrieval, _hass, controller = _retrieval(POLL_PROFILE_TIERED)
        assert retrieval._writes_pending() is False
        await controller.write_queue.put(((44100, [1], True),))
        assert retrieval._writes_pending() is True
        controller.write_queue.get_nowait()
        assert retrieval._writes_pending() is True  # taken but not done: still sending
        controller.write_queue.task_done()
        assert retrieval._writes_pending() is False


class TestIslandFrames:
    def test_island_frames_are_small_and_hold_the_floor(self):
        control, _frames = build_plan(_hybrid_groups())
        island = build_island_frames(_hybrid_groups(), control)
        assert island
        assert all(f.count <= ISLAND_MAX_FRAME_REGS for f in island)
        floor = [f for f in island if f.covers(43137)]
        assert floor and floor[0].tier == 1


def _meter_poller(link: FakeLink, with_port: bool = True) -> TieredPoller:
    groups = _hybrid_groups()
    meter = meter_frame(groups)
    port = port_frame(groups) if with_port else None
    control, frames = build_plan(groups, meter=meter, port=port)
    return TieredPoller(
        control,
        frames,
        island_frames=build_island_frames(groups, control),
        meter=meter,
        port=port,
        grid_every=GRID_EVERY_TICKS,
        flag=FLAG_FRAME,
        read=link.read,
        apply=link.apply,
        can_poll=lambda: True,
        writes_pending=lambda: link.writes_pending,
        cached=link.cache.get,
        clock=link.clock,
        sleep=link.sleep,
    )


def _starts(link: FakeLink, frame) -> list[float]:
    return [t for t, s, c in link.reads if (s, c) == tuple(frame)]


class TestGridMeterFrame:
    """Lars 2026-11-20: on grid the control frame and the meter's three-phase block every 2 s."""

    def test_meter_frame_is_used_and_left_out_of_the_tiers(self):
        groups = _hybrid_groups()
        meter = meter_frame(groups)
        assert meter == METER_FRAME
        control, frames = build_plan(groups, meter=meter)
        for f in frames:
            assert not (f.start < meter[0] + meter[1] and meter[0] < f.end), f"{f.start}+{f.count} overlaps the meter frame"
        polled = _polled(groups)
        for reg in polled:
            fast = control[0] <= reg < control[0] + control[1] or meter[0] <= reg < meter[0] + meter[1]
            assert fast or any(f.covers(reg) for f in frames), f"register {reg} is never read"

    async def test_control_and_meter_every_2_s_on_grid(self):
        link = FakeLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 300)
        for frame in (CONTROL_FRAME, METER_FRAME):
            starts = _starts(link, frame)
            periods = [b - a for a, b in zip(starts, starts[1:], strict=False)]
            assert len(starts) >= 148, (frame, len(starts))
            assert max(periods) <= 2.0 + 1e-6, (frame, max(periods))

    async def test_tiers_keep_their_pace_beside_the_meter(self):
        link = FakeLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 900)
        for f in poller.schedule.frames:
            if f.tier not in (1, 2):
                continue
            times = _starts(link, (f.start, f.count))
            gaps = [b - a for a, b in zip(times, times[1:], strict=False)][1:]
            limit = 15.0 if f.tier == 1 else 70.0  # 10 s / 60 s targets; 43677 is a frame of its own in the 10 s tier
            assert gaps and max(gaps) <= limit, f"tier {f.tier} frame {f.start}+{f.count} gaps {max(gaps or [0])}"

    async def test_island_keeps_the_control_frame_every_second_and_no_meter(self):
        link = FakeLink(island=True)
        poller = _meter_poller(link)
        await _run_for(poller, link, 60)
        starts = _starts(link, CONTROL_FRAME)
        assert max(b - a for a, b in zip(starts, starts[1:], strict=False)) <= 1.0 + 1e-6
        assert not _starts(link, METER_FRAME)

    async def test_every_frame_ends_before_the_next_fast_tick(self):
        link = FakeLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 120)
        fast = sorted(_starts(link, CONTROL_FRAME))
        for t, s, c in link.reads:
            if (s, c) in (CONTROL_FRAME, METER_FRAME):
                continue
            nxt = next((x for x in fast if x > t), math.inf)
            assert t + est_latency(c) - 0.03 + INTER_FRAME_S <= nxt + 1e-6


class TestGridFlagEverySecond:
    """Lars 2026-11-20: "läs 33116 varje sekund" also on grid."""

    async def test_33116_is_read_every_second_on_grid(self):
        link = FakeLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 300)
        reads = sorted(t for t, s, c in link.reads if s <= 33116 < s + c and (s, c) in (CONTROL_FRAME, FLAG_FRAME))
        gaps = [b - a for a, b in zip(reads, reads[1:], strict=False)]
        assert max(gaps) <= 1.0 + 1e-6, max(gaps)

    async def test_a_grid_loss_seen_by_the_flag_reads_the_control_frame_at_once(self):
        link = FakeLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 10.5)
        link.cache[33116] = 1  # the next flag read sees the island
        flag_after = [t for t, s, c in link.reads if (s, c) == FLAG_FRAME]
        before = len(link.reads)
        poller.stopped = False
        await _run_for(poller, link, 14)
        new = link.reads[before:]
        first_ctrl = next(t for t, s, c in new if (s, c) == CONTROL_FRAME)
        assert first_ctrl - link.reads[before][0] <= 1.0 + 1e-6
        assert flag_after


class QuickLink(FakeLink):
    """A datalogger quick enough that the smart port fits right after the meter."""

    async def read(self, start: int, count: int, holding: bool):
        values = await super().read(start, count, holding)
        self.t = max(self.reads[-1][0] + 0.01, self.t - 0.08)
        self.last_end = self.t
        return values


class TestSmartPortWithTheGridFrames:
    """Lars 2026-11-29: grid, backup and smart port read together, as often as possible."""

    def test_port_frame_is_used_and_left_out_of_the_tiers(self):
        groups = _hybrid_groups()
        port = port_frame(groups)
        assert port == PORT_FRAME
        _control, frames = build_plan(groups, meter=meter_frame(groups), port=port)
        for f in frames:
            assert not (f.start <= port[0] + port[1] - 1 and port[0] <= f.end), f"{f.start}+{f.count} overlaps the port"

    def test_no_port_frame_when_no_group_polls_the_smart_port(self):
        groups = [g for g in _hybrid_groups() if g.start_register != PORT_FRAME[0]]
        assert port_frame(groups) is None

    async def test_port_every_2_s_within_a_second_of_the_meter_on_grid(self):
        link = FakeLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 300)
        port = _starts(link, PORT_FRAME)
        meter = _starts(link, METER_FRAME)
        periods = [b - a for a, b in zip(port, port[1:], strict=False)]
        assert len(port) >= 148, len(port)
        assert max(periods) <= 2.0 + 1e-6, max(periods)
        # Each port read follows a meter read within the same second.
        for t in port[1:]:
            last_meter = max(m for m in meter if m <= t)
            assert t - last_meter < 1.0, t - last_meter

    async def test_port_goes_right_after_33116_when_it_does_not_fit_after_the_meter(self):
        # With the bench latencies the control frame, the meter and the port do
        # not fit in one second: the port goes on the tick between.
        link = FakeLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 120)
        flags = _starts(link, FLAG_FRAME)
        port = _starts(link, PORT_FRAME)
        assert all(any(0 < t - f < 0.3 for f in flags) for t in port[1:])
        reads = sorted(t for t, s, c in link.reads if s <= 33116 < s + c and (s, c) in (CONTROL_FRAME, FLAG_FRAME))
        assert max(b - a for a, b in zip(reads, reads[1:], strict=False)) <= 1.0 + 1e-6

    async def test_port_goes_right_after_the_meter_when_it_fits(self):
        link = QuickLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 120)
        meter = _starts(link, METER_FRAME)
        port = _starts(link, PORT_FRAME)
        assert len(port) >= 58
        assert all(any(0 < t - m < 0.5 for m in meter) for t in port)
        reads = sorted(t for t, s, c in link.reads if s <= 33116 < s + c and (s, c) in (CONTROL_FRAME, FLAG_FRAME))
        assert max(b - a for a, b in zip(reads, reads[1:], strict=False)) <= 1.0 + 1e-6

    async def test_island_reads_no_port_frame_but_keeps_it_in_the_island_set(self):
        link = FakeLink(island=True)
        poller = _meter_poller(link)
        await _run_for(poller, link, 120)
        assert poller.port_reads == 0  # only the island set reads it, at its own pace
        island = poller.island_schedule.frames
        assert any(f.covers(34391) for f in island)
        assert any(f.covers(34391) and _starts(link, (f.start, f.count)) for f in island)

    async def test_tiers_still_keep_their_pace_with_the_port(self):
        link = FakeLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 900)
        for f in poller.schedule.frames:
            if f.tier not in (1, 2):
                continue
            times = _starts(link, (f.start, f.count))
            gaps = [b - a for a, b in zip(times, times[1:], strict=False)][1:]
            limit = 15.0 if f.tier == 1 else 70.0  # 10 s / 60 s targets; 43677 is a frame of its own in the 10 s tier
            assert gaps and max(gaps) <= limit, f"tier {f.tier} frame {f.start}+{f.count} gaps {max(gaps or [0])}"


class TestRegisterMapTiers:
    """The tiers from the register map (Lars 2026-11-29)."""

    async def test_hourly_settings_are_read_at_start_and_then_once_an_hour(self):
        link = FakeLink()
        poller = _meter_poller(link)
        await _run_for(poller, link, 4000)
        hourly = [f for f in poller.schedule.frames if f.tier == HOURLY]
        assert hourly
        for f in hourly:
            times = _starts(link, (f.start, f.count))
            assert len(times) == 2, (f.start, times)
            assert 3600.0 - 2 <= times[1] - times[0] <= 3600.0 + 300, (f.start, times)  # within minutes of the hour

    def test_island_set_holds_max_charge_soc_and_the_off_grid_floor_switch(self):
        control, _frames = build_plan(_hybrid_groups())
        island = build_island_frames(_hybrid_groups(), control)
        for reg in (43010, 43011, 43024, 43137, 43677):
            assert any(f.covers(reg) for f in island), reg
        assert all(f.count <= ISLAND_MAX_FRAME_REGS for f in island)

    def test_pv_is_in_the_control_frame(self):
        control, frames = build_plan(_hybrid_groups())
        assert control[0] <= 33057 and 33058 < control[0] + control[1]
        assert not any(f.covers(33057) for f in frames)
