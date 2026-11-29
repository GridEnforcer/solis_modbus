"""Tiered polling: a 1 s control frame plus the rest of the map in tiers.

Opt-in poll profile ``tiered``. Built for control loops on hybrid inverters
behind an S2-WL-ST datalogger, where every Modbus frame costs its latency plus
the inter-frame gap (200 ms, measured clean 2026-11-20), so the cost is frames, not
registers. Measured on an S6-EH3P20K-H (2026-11-17/18):

* one 85-register frame 33073-33157 every 1 s: 0 errors, period 1.000 s,
  p95 228 ms;
* beside it about 0.8 further frames per second fit, each of at most about 37
  registers;
* the whole map then refreshes in tiers: about 10 s / 60 s / 5 min.

Plan:

* **Control frame** (every 1 s, fixed tick): 33057-33157: total PV power,
  PV bus voltages, phase V/I, AC power, frequency, status, fault and operating
  bits, meter, battery V/I, SoC, BMS limits, loads, battery and grid-port
  power, backup per-phase V/I. It started at 33073 until 2026-11-29; total PV
  went in so the house load (meter + PV + battery - smart port) is one moment
  and the charger guard sees PV every second in island. The PV strings
  (33049-33056, display only) stay out: from 33049 the frame (109 registers)
  left no room for an island frame after 33217, and the island set aged
  from 10 s to 40 s in simulation.
* **Grid** (Lars 2026-11-20: "2 sekunder som snabbast", "använd bara
  trefasvärden"): the control frame and the meter's three-phase block
  33250-33286 (``METER_FRAME``: per-phase V/I/P, total P, import/export
  energy) are read together on every ``GRID_EVERY_TICKS``-th tick. On the
  ticks between, 33116 (grid fault bits) is read alone (``FLAG_FRAME``), so a
  grid loss is still seen within 1 s (Lars: "läs 33116 varje sekund"); if it
  shows an island, the control frame is read in the same tick. The rest of
  those ticks is free for the tiers. The meter's single-phase block 33126-33131
  stays inside the control frame because splitting the frame costs an extra
  frame (about +346 ms/s), but nothing may use its values.
* **Smart port** (Lars 2026-11-29: grid, backup and smart port "skall väl läsas
  samtidigt så ofta som det går"): 34391-34393, the smart port's power per
  phase (``PORT_FRAME``), goes with the grid frames, so the house load computed
  from the meter, the DC side and the port comes from one moment. It is read
  right after the meter frame when it fits before the next tick, otherwise
  right after 33116 on the next tick, about 1 s later. In island it stays in
  the island set: the island tick is full.
* **Island extra**: while 33116 (grid fault bits) is non-zero, also 33217
  Battery Current Fast every tick (33134/33149 are smoothed inside the
  inverter). Control frame + 33217 fill the second (each frame costs its
  latency plus the inter-frame gap), so on every ``ISLAND_EXTRA_SKIP_EVERY``-th
  tick the 33217 slot reads one frame of the small island set
  (``ISLAND_REGISTERS``: floors, mirrors, PV, GEN/smart port); the other
  frames wait until the grid is back.
* **Tiers** for every other register the configured sensor groups poll:
  FAST groups every 10 s, NORMAL 60 s, SLOW 300 s, ONCE once. Groups are
  moved by ``TIER_OVERRIDES``, following the register map (who reads and who
  writes each group, and what a stale value costs; Lars 2026-11-29,
  solis-registerkarta-lastider-2026-11-29): settings nobody uses go to
  ``HOURLY``. Neighbouring groups of one tier and one
  function code are merged, and every frame is cut to at most
  ``MAX_SIDE_FRAME_REGS`` registers so it fits in the gap before the next
  tick.
* Between two ticks only frames that end at least the inter-frame gap before
  the next tick are started; the most late relative to its own interval goes
  first.
* **Triggers**: a change in a register that mirrors a setting queues a read
  of the setting's frame; a triggered frame gets at most every other slot.
* **Writes first**: while a write is queued or running, no tier frame is
  started, so a control write never waits for a slow frame.

The plan is pure and built from the controller's sensor groups, so it is unit
tested without Home Assistant (``build_plan`` / ``TierSchedule``).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field

from .data.enums import PollSpeed

_LOGGER = logging.getLogger(__name__)

TICK_S = 1.0
INTER_FRAME_S = 0.20  # client_manager.MIN_INTER_FRAME_MS (200 ms, bench-measured 2026-11-20)
# Latency model from the bench: 0.06 s at 6 regs, 0.19 s at 69, 0.30 s at 121; plus margin.
LAT_BASE_S = 0.045
LAT_PER_REG_S = 0.0021
LAT_MARGIN_S = 0.03

CONTROL_FRAME = (33057, 101)  # 33057-33157
METER_FRAME = (33250, 37)  # 33250-33286, the meter's three-phase block
# On grid the control and meter frames are read every GRID_EVERY_TICKS ticks
# (2 s); in island the control frame stays every tick and the meter is not read.
GRID_EVERY_TICKS = 2
FLAG_FRAME = (33116, 1)  # the grid fault bits alone, on the ticks between
PORT_FRAME = (34391, 3)  # smart port active power per phase, with the grid frames
ISLAND_FLAG_REGISTER = 33116  # grid fault status bits, != 0 in island
ISLAND_EXTRA = (33217, 1)  # Battery Current Fast
# In island only these registers are read beside the control frame (Lars:
# "fewer registers in island"); everything else (meter per phase, energy
# counters, TOU and other settings) waits until the grid is back. Register ->
# tier. Frames are cut to ISLAND_MAX_FRAME_REGS so one fits in every tick next
# to the control frame and 33217.
ISLAND_REGISTERS: dict[int, int] = {
    33057: 1, 33058: 1,  # total PV power
    33203: 1, 33204: 1,  # charge/discharge enabled, direction (mirrors)
    33206: 1, 33207: 1,  # battery max charge/discharge current (mirrors)
    33213: 1,  # overdischarge SoC (mirror)
    43137: 1,  # off-grid overdischarge SoC (the island floor)
    33530: 1, 33531: 1, 33532: 1, 33533: 1, 33534: 1, 33535: 1,  # generator / GEN port power
    34391: 1, 34392: 1, 34393: 1,  # smart port power
    43010: 2,  # max charge SoC: the charger guard's "Solis full" (2026-11-29)
    43011: 2, 43024: 2,  # overdischarge SoC, backup SoC (floors)
    43677: 2,  # whether 43137 applies (1 off, 2 on) (2026-11-29)
    43117: 2, 43118: 2,  # battery max charge/discharge current
    33043: 2,  # battery temperature (BMS)
}  # fmt: skip
# Small enough that one island frame fits after the control frame and 33217
# in the same second (control 101 registers since 2026-11-29).
ISLAND_MAX_FRAME_REGS = 10
# The control frame (about 0.22 s) and 33217 (about 0.05 s) with their
# gaps already fill the second: no third frame fits. So on every
# ISLAND_EXTRA_SKIP_EVERY-th tick the 33217 slot is given to one island frame.
ISLAND_EXTRA_SKIP_EVERY = 10

MAX_SIDE_FRAME_REGS = 37
MERGE_MAX_GAP = 40

ONCE = 0
HOURLY = 4
TIER_INTERVALS: dict[int, float] = {1: 10.0, 2: 60.0, 3: 300.0, HOURLY: 3600.0, ONCE: math.inf}
TIER_BY_SPEED = {
    PollSpeed.FAST: 1,
    PollSpeed.NORMAL: 2,
    PollSpeed.SLOW: 3,
    PollSpeed.ONCE: ONCE,
    PollSpeed.STARTUP: ONCE,
}
# Group start register -> tier. Agreed for the S6-EH3P bench 2026-11-17 and
# redone from the register map 2026-11-29 (Lars: "Bygg enligt förslaget"):
# what Core, the adapters, the charger guard and the dashboards read, who
# writes it, and what a stale value costs. Groups not listed keep their
# upstream poll speed.
TIER_OVERRIDES: dict[int, int] = {
    # 10 s
    33200: 1,  # setting mirrors + 33217 Battery Current Fast
    43128: 1,  # RC block incl. 43137 off-grid overdischarge SoC (a floor)
    43007: 1,  # battery settings: every SoC level (43010, 43011, 43018, 43024); a change must show quickly
    43677: 1,  # whether the off-grid floor 43137 applies (Solis adapter's floor)
    # 60 s
    43110: 2,  # storage mode
    43117: 2,  # battery max charge/discharge current (Solis adapter: rated kW)
    44100: 2,  # remote dispatch block (Solis adapter: release a dispatch left running)
    33041: 2,  # max inverter current (fixed), BMS battery temperature: display only
    33049: 2,  # PV string V/I: display only (total PV is in the control frame)
    33512: 2,  # AC grid port per phase: display only
    33530: 2,  # generator power: an adapter attribute nobody reads
    # 5 min: energy counters (the energy dashboard sums per hour) and display only
    33243: 3,  # parallel inverter readings
    33247: 3,  # EPM
    34328: 3,  # smart port V/I
    34348: 3,  # BMS cell voltages and temperatures
    34504: 3,  # remote dispatch running status
    # Clock and the energy counters 33022, 33029, 33161 and 33580 are SLOW
    # upstream (5 min); they were moved to 60 s here 2026-11-17 and back 2026-11-29.
    # 1 h: settings nobody in GridEnforcer uses (time-of-use, export limits,
    # generator, peak shaving); a change in the Solis app shows within the hour.
    33289: HOURLY,  # TOU function version
    43070: HOURLY,  # output limit gate
    43073: HOURLY,  # grid feed-in switch, backflow power
    43081: HOURLY,  # output power clamp
    43141: HOURLY,  # time-charging slots 1-3
    43173: HOURLY,  # time-charging slots 4-5
    43195: HOURLY,  # export calibration
    43249: HOURLY,  # special settings
    43282: HOURLY,  # RC timeout
    43291: HOURLY,  # flexible export
    43302: HOURLY,  # hybrid auxiliary control flags
    43340: HOURLY,  # generator set enable switch
    43361: HOURLY,  # generator settings
    43483: HOURLY,  # hybrid function control
    43487: HOURLY,  # peak shaving
    43707: HOURLY,  # grid time of use V2, charge
    43750: HOURLY,  # grid time of use V2, discharge
    43815: HOURLY,  # generator charging switch
    44280: HOURLY,  # remote active power control command
}
# Mirror register (read fast) -> registers of the settings it mirrors.
TRIGGERS: dict[int, tuple[int, ...]] = {
    33132: (43110,),
    33203: (43110, 43128),
    33204: (43110, 43128),
    33206: (43117,),
    33207: (43118,),
    33200: (43007,),
    33213: (43011,),
    33214: (43018,),
    33121: (43110, 43128, 44100),
    33122: (43110, 43128, 44100),
}


def est_latency(count: int) -> float:
    """Expected frame latency in seconds, with margin."""
    return LAT_BASE_S + LAT_PER_REG_S * count + LAT_MARGIN_S


@dataclass
class Frame:
    """One Modbus read: a register range and the tier it belongs to."""

    start: int
    count: int
    tier: int
    # Register ranges of the original groups, for splitting a refused merge.
    parts: tuple[tuple[int, int], ...] = ()
    due: float = 0.0
    last: float | None = None

    @property
    def end(self) -> int:
        """Last register of the frame."""
        return self.start + self.count - 1

    @property
    def is_holding(self) -> bool:
        """Holding (FC03) when in the 4xxxx range, else input (FC04)."""
        return self.start >= 40000

    def covers(self, register: int) -> bool:
        """True when the frame reads `register`."""
        return self.start <= register <= self.end


def _ranges(registers: Iterable[int]) -> list[tuple[int, int]]:
    """Sorted registers -> contiguous (start, count) runs."""
    out: list[tuple[int, int]] = []
    for reg in sorted(set(registers)):
        if out and reg == out[-1][0] + out[-1][1]:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((reg, 1))
    return out


def _chunk(start: int, count: int, limit: int) -> list[tuple[int, int]]:
    """Cut a range into pieces of at most `limit` registers."""
    return [(s, min(limit, start + count - s)) for s in range(start, start + count, limit)]


def build_plan(
    groups: Iterable,
    *,
    control: tuple[int, int] | None = CONTROL_FRAME,
    meter: tuple[int, int] | None = None,
    port: tuple[int, int] | None = None,
    max_regs: int = MAX_SIDE_FRAME_REGS,
    max_gap: int = MERGE_MAX_GAP,
) -> tuple[tuple[int, int] | None, list[Frame]]:
    """Split the configured sensor groups into the control frame and tier frames.

    `groups` are SolisSensorGroup-like objects (``sensors[].registrars``,
    ``start_register``, ``poll_speed``). The control frame is used only when
    at least one polled register lies inside it; registers it covers are left
    out of the tiers. Registers inside `meter` (the fast meter frame, see
    ``meter_frame``) and inside `port` (``port_frame``) are left out of the
    tiers too.
    """
    group_regs: list[tuple[int, int, list[int]]] = []  # (start, tier, registers)
    all_regs: set[int] = set()
    for g in groups:
        regs = sorted({int(r) for s in g.sensors for r in s.registrars})
        if not regs:
            continue
        tier = TIER_OVERRIDES.get(g.start_register, TIER_BY_SPEED.get(g.poll_speed, 2))
        group_regs.append((g.start_register, tier, regs))
        all_regs.update(regs)

    ctrl = None
    if control is not None and any(control[0] <= r < control[0] + control[1] for r in all_regs):
        ctrl = control

    def outside_control(reg: int) -> bool:
        for fast in (meter, port):
            if fast is not None and fast[0] <= reg < fast[0] + fast[1]:
                return False
        return ctrl is None or not (ctrl[0] <= reg < ctrl[0] + ctrl[1])

    # Per tier: contiguous runs of the groups, outside the control frame.
    runs_by_tier: dict[int, list[tuple[int, int]]] = {}
    for _start, tier, regs in group_regs:
        for run in _ranges(r for r in regs if outside_control(r)):
            runs_by_tier.setdefault(tier, []).append(run)

    frames: list[Frame] = []
    for tier, runs in runs_by_tier.items():
        merged: list[list[tuple[int, int]]] = []
        for start, count in sorted(runs):
            if merged:
                first_start = merged[-1][0][0]
                last_start, last_count = merged[-1][-1]
                last_end = last_start + last_count
                same_fc = (first_start >= 40000) == (start >= 40000)
                if same_fc and start - last_end <= max_gap and start + count - first_start <= max_regs:
                    merged[-1].append((start, count))
                    continue
            merged.append([(start, count)])
        for parts in merged:
            span_start = parts[0][0]
            span_end = max(s + c for s, c in parts)
            if len(parts) == 1 and parts[0][1] > max_regs:
                for s, c in _chunk(parts[0][0], parts[0][1], max_regs):
                    frames.append(Frame(s, c, tier, ((s, c),)))
            else:
                frames.append(Frame(span_start, span_end - span_start, tier, tuple(parts)))
    frames.sort(key=lambda f: (f.tier, f.start))
    return ctrl, frames


def meter_frame(groups: Iterable, frame: tuple[int, int] = METER_FRAME) -> tuple[int, int] | None:
    """The fast meter frame if any configured group polls a register in it."""
    polled = {int(r) for g in groups for s in g.sensors for r in s.registrars}
    return frame if any(frame[0] <= r < frame[0] + frame[1] for r in polled) else None


def port_frame(groups: Iterable, frame: tuple[int, int] = PORT_FRAME) -> tuple[int, int] | None:
    """The smart port frame if any configured group polls a register in it."""
    return meter_frame(groups, frame)


def build_island_frames(groups: Iterable, control: tuple[int, int] | None) -> list[Frame]:
    """The small frame set read in island, from the registers the groups poll."""
    polled = {int(r) for g in groups for s in g.sensors for r in s.registrars}
    regs_by_tier: dict[int, list[int]] = {}
    for reg, tier in ISLAND_REGISTERS.items():
        if reg not in polled:
            continue
        if control is not None and control[0] <= reg < control[0] + control[1]:
            continue
        regs_by_tier.setdefault(tier, []).append(reg)
    frames: list[Frame] = []
    for tier, regs in regs_by_tier.items():
        run: list[int] = []
        for reg in sorted(regs):
            if run and (reg - run[0] + 1 > ISLAND_MAX_FRAME_REGS or (reg >= 40000) != (run[0] >= 40000)):
                frames.append(Frame(run[0], run[-1] - run[0] + 1, tier, ((run[0], run[-1] - run[0] + 1),)))
                run = []
            run.append(reg)
        if run:
            frames.append(Frame(run[0], run[-1] - run[0] + 1, tier, ((run[0], run[-1] - run[0] + 1),)))
    frames.sort(key=lambda f: (f.tier, f.start))
    return frames


@dataclass
class TierSchedule:
    """Which tier frame to read next. Pure; the clock is passed in."""

    frames: list[Frame]
    triggered: list[Frame] = field(default_factory=list)
    trigger_count: int = 0
    _mirror_values: dict[int, int] = field(default_factory=dict)
    _last_was_trigger: bool = False

    def pick(self, now: float, fits: Callable[[Frame], bool]) -> Frame | None:
        """The frame to read now, or None.

        A triggered frame gets every other slot. Otherwise the due frame that
        is latest relative to its own interval and fits goes first.
        """
        due = [f for f in self.frames if f.due <= now and (f.last is None or f.tier == ONCE or now - f.last >= TIER_INTERVALS[f.tier] - TICK_S / 2)]
        due = [f for f in due if not (f.tier == ONCE and f.last is not None)]
        if self.triggered and (not self._last_was_trigger or not due):
            for f in self.triggered:
                if fits(f):
                    return f
        candidates = [f for f in due if fits(f)]
        if not candidates:
            return None

        def lateness(f: Frame) -> float:
            if f.last is None:
                return math.inf
            interval = TIER_INTERVALS[f.tier]
            return (now - f.last) / interval if math.isfinite(interval) else math.inf

        return max(candidates, key=lateness)

    def done(self, frame: Frame, now: float) -> None:
        """Record a successful read of `frame`."""
        frame.last = now
        self._last_was_trigger = frame in self.triggered
        if frame in self.triggered:
            self.triggered.remove(frame)

    def failed(self, frame: Frame, now: float) -> None:
        """Back off a failed frame by its interval (or 60 s for once/control)."""
        interval = TIER_INTERVALS[frame.tier]
        frame.due = now + (interval if math.isfinite(interval) else 60.0)
        if frame in self.triggered:
            self.triggered.remove(frame)

    def watch(self, values: dict[int, int]) -> None:
        """Queue the setting frames whose mirror register changed."""
        for reg, targets in TRIGGERS.items():
            if reg not in values:
                continue
            value = values[reg]
            old = self._mirror_values.get(reg)
            self._mirror_values[reg] = value
            if old is None or old == value:
                continue
            self.trigger_count += 1
            _LOGGER.debug("Tiered poll: %s changed %s -> %s, re-reading %s", reg, old, value, targets)
            for target in targets:
                for f in self.frames:
                    if f.covers(target) and f not in self.triggered:
                        self.triggered.append(f)

    def split(self, frame: Frame) -> None:
        """Replace a merged frame the inverter refused by its original parts."""
        if len(frame.parts) <= 1 or frame not in self.frames:
            return
        idx = self.frames.index(frame)
        parts = [Frame(s, c, frame.tier, ((s, c),)) for s, c in frame.parts]
        self.frames[idx : idx + 1] = parts
        if frame in self.triggered:
            self.triggered.remove(frame)


ReadFn = Callable[[int, int, bool], Awaitable[tuple[list[int] | None, int | None]]]
ApplyFn = Callable[[int, list[int]], None]


class TieredPoller:
    """Runs the plan against a controller: one tick per second.

    The integration hooks are injected so the loop is testable with a fake
    clock and a fake link:

    * ``read(start, count, is_holding)`` -> (values, exception code);
    * ``apply(start, values)`` stores values in the register cache;
    * ``can_poll()`` -> bool (link up, entry enabled, not stopping);
    * ``writes_pending()`` -> bool (queued or running writes);
    * ``cached(register)`` -> the last cached value or None.
    """

    def __init__(
        self,
        control: tuple[int, int] | None,
        frames: list[Frame],
        *,
        read: ReadFn,
        apply: ApplyFn,
        can_poll: Callable[[], bool],
        writes_pending: Callable[[], bool],
        cached: Callable[[int], int | None],
        island_extra: tuple[int, int] | None = ISLAND_EXTRA,
        island_frames: list[Frame] | None = None,
        meter: tuple[int, int] | None = None,
        port: tuple[int, int] | None = None,
        grid_every: int = 1,
        flag: tuple[int, int] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        on_tick: Callable[[], None] | None = None,
        before_tick: Callable[[], Awaitable[bool]] | None = None,
        recoverable: Iterable[int] = (2,),
    ) -> None:
        """Store the plan and the hooks."""
        self.control = control
        self.schedule = TierSchedule(frames)
        self.island_schedule = TierSchedule(island_frames or [])
        self._read = read
        self._apply = apply
        self._can_poll = can_poll
        self._writes_pending = writes_pending
        self._cached = cached
        self.island_extra = island_extra
        self.meter = meter
        self.port = port
        self.port_reads = 0
        self._port_due = False
        self.grid_every = max(1, int(grid_every))
        self.flag = flag
        self.flag_reads = 0
        self.meter_reads = 0
        self.meter_errors = 0
        self._clock = clock
        self._sleep = sleep
        self._on_tick = on_tick
        self._before_tick = before_tick
        self._recoverable = set(recoverable)
        self._last_end = 0.0
        self._tick = 0
        self.control_reads = 0
        self.control_errors = 0
        self.stopped = False

    def _fits(self, next_tick: float) -> Callable[[Frame], bool]:
        def fits(frame: Frame) -> bool:
            start = max(self._clock(), self._last_end + INTER_FRAME_S)
            return start + est_latency(frame.count) + INTER_FRAME_S <= next_tick

        return fits

    async def _do_read(self, start: int, count: int) -> tuple[list[int] | None, int | None]:
        values, exc = await self._read(start, count, start >= 40000)
        self._last_end = self._clock()
        if values is not None and len(values) == count:
            self._apply(start, values)
            return values, None
        return None, exc

    async def _read_port(self) -> None:
        """Read the smart port frame (see PORT_FRAME)."""
        self._port_due = False
        await self._do_read(*self.port)
        self.port_reads += 1

    def island(self) -> bool:
        """True while the grid fault bits say the inverter runs an island."""
        value = self._cached(ISLAND_FLAG_REGISTER)
        return bool(value)

    async def tick(self, next_tick: float) -> None:
        """The fast frames, the island extra, then whatever tier frames fit.

        On grid the control and meter frames are read on every
        ``grid_every``-th tick only; in island the control frame every tick.
        """
        self._tick += 1
        fast = self.island() or self.grid_every <= 1 or self._tick % self.grid_every == 1
        if self.control is not None and not fast and self.flag is not None:
            await self._do_read(*self.flag)
            self.flag_reads += 1
            fast = self.island()  # grid lost: read the control frame now
            if self._port_due and not fast and self._can_poll():
                # The port did not fit after the meter on the last tick.
                await self._read_port()
        if self.control is not None and fast:
            values, _exc = await self._do_read(*self.control)
            self.control_reads += 1
            if values is None:
                self.control_errors += 1
            else:
                start = self.control[0]
                changed = {start + i: v for i, v in enumerate(values)}
                self.schedule.watch(changed)
                self.island_schedule.watch(changed)
        if not self._can_poll():
            return
        island = self.island()
        schedule = self.schedule
        if self.meter is not None and fast and not island:
            values, _exc = await self._do_read(*self.meter)
            self.meter_reads += 1
            if values is None:
                self.meter_errors += 1
        if self.port is not None and fast and not island:
            self._port_due = True
            if self._fits(next_tick)(Frame(self.port[0], self.port[1], 0)):
                await self._read_port()
        elif island:
            self._port_due = False
        if island:
            if self.island_extra and (self._tick % ISLAND_EXTRA_SKIP_EVERY != 0 or not self.island_schedule.frames):
                await self._do_read(*self.island_extra)
            if self.island_schedule.frames:
                schedule = self.island_schedule
        fits = self._fits(next_tick)
        while self._can_poll() and not self._writes_pending():
            frame = schedule.pick(self._clock(), fits)
            if frame is None:
                break
            values, exc = await self._do_read(frame.start, frame.count)
            now = self._clock()
            if values is None:
                if exc in self._recoverable and len(frame.parts) > 1:
                    _LOGGER.debug("Tiered poll: merged frame %s+%s refused (%s), splitting", frame.start, frame.count, exc)
                    schedule.split(frame)
                else:
                    schedule.failed(frame, now)
                continue
            schedule.done(frame, now)
            schedule.watch({frame.start + i: v for i, v in enumerate(values)})

    async def run(self) -> None:
        """Tick every second until stopped."""
        next_tick = self._clock()
        while not self.stopped:
            now = self._clock()
            if now < next_tick:
                await self._sleep(next_tick - now)
            t0 = self._clock()
            next_tick = t0 + TICK_S
            if not self._can_poll():
                continue
            try:
                # e.g. the blank-register-image guard: skip the tick while the
                # datalogger serves zeros after a reboot (issue #540).
                if self._before_tick is not None and not await self._before_tick():
                    continue
                await self.tick(next_tick)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - one bad tick must not end polling
                _LOGGER.warning("Tiered poll: unexpected error in a tick", exc_info=True)
            if self._on_tick is not None:
                self._on_tick()
