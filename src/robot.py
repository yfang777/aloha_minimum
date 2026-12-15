"""Seven logical joints on nine X-series motors. Public positions are radians."""

import struct
import time
from dataclasses import dataclass
from math import isfinite, pi

from .bus import GOAL, HOMING_OFFSET, TORQUE, Bus
from .config import (
    IDS,
    JOINTS,
    PRIMARY,
    RAD_PER_TICK,
    SECONDARY_TO_PRIMARY,
    ArmConfig,
    ticks,
)

MAX_AGE = 0.1
PAIR_TOLERANCE = 0.05
TRACKING_TOLERANCE = 0.15
RAD_PER_SECOND = 0.229 * 2 * pi / 60


@dataclass(frozen=True)
class State:
    time_ns: int
    position: tuple[float, ...]
    velocity: tuple[float, ...]
    effort: tuple[float, ...]  # mA, except XC430 gripper load (%)
    counts: dict[int, int]

    def check_fresh(self):
        if time.monotonic_ns() - self.time_ns > MAX_AGE * 1e9:
            raise RuntimeError("Stale arm feedback")


def register(row, address, size=4, signed=False):
    return int.from_bytes(row[address : address + size], "little", signed=signed)


class Robot:
    def __init__(self, config: ArmConfig, bus: Bus):
        self.config = config
        self.name = config.name
        self.bus = bus
        self.goals = {}
        self.expected_torque = {}
        self.next_health = 0.0

    def motor_checks(self, i, row):
        """Shared control table checks for inspection and torque-off calibration."""
        cfg = self.config
        return {
            "model": (register(row, 0, 2), cfg.models[i - 1]),
            "direction/profile": (row[10], cfg.drive[i - 1]),
            "operating mode": (row[11], 5 if i == 9 and not cfg.master else 3),
            "secondary ID": (row[12], SECONDARY_TO_PRIMARY.get(i, 255)),
            "velocity limit": (register(row, 44), 131),
            "lower limit": (register(row, 52), cfg.min_ticks[i - 1]),
            "upper limit": (register(row, 48), cfg.max_ticks[i - 1]),
            "hardware error": (row[70], 0),
        }

    def inspect(self, verbose=False):
        """Read a snapshot of the control table. Never change EEPROM or offsets."""
        stamp = time.monotonic_ns()
        rows = self.bus.read(0, 136, allow_alert=verbose)
        mismatches = {}
        cfg = self.config
        for i, row in rows.items():
            checks = self.motor_checks(i, row)
            if verbose:
                print(
                    f"{self.name} ID {i}  model={register(row, 0, 2)}  mode={row[11]}  torque={row[64]}  "
                    f"fault={row[70]:#04x}  offset={register(row, HOMING_OFFSET, signed=True)}  "
                    f"ticks={register(row, 132, signed=True)}  "
                    f"limits=[{register(row, 52)}, {register(row, 48)}]"
                )
            checks["profile acceleration"] = (register(row, 108), 0)
            checks["profile velocity"] = (register(row, 112), 0)
            for field, (actual, expected) in checks.items():
                if actual != expected:
                    message = f"{field} is {actual}, expected {expected}"
                    mismatches.setdefault(message, []).append(str(i))
        errors = [
            f"{'ID' if len(ids) == 1 else 'IDs'} {','.join(ids)}: {message}"
            for message, ids in mismatches.items()
        ]
        if not cfg.master:
            current = register(rows[9], 102, 2, signed=True)
            limit = register(rows[9], 38, 2)
            if not 0 < current <= limit <= 100:
                errors.append(f"ID 9 unexpected gripper current goal/limit {current}/{limit}")
        # The table already contains Goal Position through Present Position.
        # Decode these same bytes so the report and checks cannot disagree.
        return self._decode(stamp, {i: row[GOAL:] for i, row in rows.items()}, errors)

    def read(self) -> State:
        if self.expected_torque and time.monotonic() >= self.next_health:
            for i, row in self.bus.read(TORQUE, 7).items():
                if row[6] or row[0] != self.expected_torque[i]:
                    raise RuntimeError(f"{self.name} ID {i}: fault {row[6]:#x}, torque {row[0]}")
            self.next_health = time.monotonic() + 0.1

        stamp = time.monotonic_ns()
        return self._decode(stamp, self.bus.read(GOAL, 20), [])

    def _decode(self, stamp: int, rows: dict[int, bytes], errors: list[str]) -> State:
        counts, velocity, effort = {}, [], []
        for i in IDS:
            goal, raw_effort, raw_speed, count = struct.unpack("<i6xhii", rows[i])
            primary = SECONDARY_TO_PRIMARY.get(i, i)
            if primary in self.goals and self.goals[primary] != goal:
                errors.append(f"ID {i}: goal {goal}, expected {self.goals[primary]}")
            lo, hi = self.config.min_ticks[i - 1], self.config.max_ticks[i - 1]
            if not lo <= count <= hi:
                joint = JOINTS[PRIMARY.index(primary)] + (
                    "_secondary" if i in SECONDARY_TO_PRIMARY else ""
                )
                errors.append(f"ID {i} ({joint}): position {count} outside [{lo}, {hi}] ticks")
            counts[i] = count
            if i in PRIMARY:
                velocity.append(raw_speed * RAD_PER_SECOND)
                effort.append(raw_effort * (0.1 if self.config.models[i - 1] == 1070 else 2.69))
        for secondary, primary in SECONDARY_TO_PRIMARY.items():
            if abs(counts[secondary] - counts[primary]) * RAD_PER_TICK > PAIR_TOLERANCE:
                errors.append(f"ID {secondary}: secondary motor misaligned with ID {primary}")
        if errors:
            raise RuntimeError(f"{self.name}: " + ", ".join(errors))
        # Drive direction and homing offsets are already applied by the motors.
        position = tuple((counts[i] - 2048) * RAD_PER_TICK for i in PRIMARY)
        self.validate(position, tolerance=RAD_PER_TICK)
        state = State(stamp, position, tuple(velocity), tuple(effort), counts)
        state.check_fresh()
        return state

    def validate(self, position, tolerance=0.0):
        if len(position) != 7 or not all(map(isfinite, position)):
            raise ValueError(f"{self.name}: expected seven finite joint positions")
        for joint, q, lo, hi in zip(JOINTS, position, self.config.lower, self.config.upper):
            if not lo - tolerance <= q <= hi + tolerance:
                raise ValueError(f"{self.name}/{joint}: {q:.5f} outside [{lo}, {hi}]")

    def enable(self):
        """Seed measured goals and verify both motors of each pair before torque-on."""
        state = self.read()
        self.goals = {i: state.counts[i] for i in PRIMARY}
        self.bus.goals(self.goals)
        verified = self.read()
        if any(abs(verified.counts[i] - goal) * RAD_PER_TICK > 0.05 for i, goal in self.goals.items()):
            raise RuntimeError(f"{self.name}: arm moved before torque-on")
        self.bus.torque(IDS, True)
        self.expected_torque = dict.fromkeys(IDS, True)
        self.check_tracking(self.read())

    def release(self, motors=IDS):
        self.bus.torque(motors, False)
        self.expected_torque.update(dict.fromkeys(motors, False))
        for i in motors:
            self.goals.pop(i, None)

    def check_tracking(self, state):
        for i in PRIMARY[:-1]:
            if (
                i in self.goals
                and abs(self.goals[i] - state.counts[i]) * RAD_PER_TICK > TRACKING_TOLERANCE
            ):
                raise RuntimeError(f"{self.name} ID {i}: arm tracking error")

    def command(self, target, state: State, period: float, *, startup=False):
        """Bound each step from the last verified goal, including gripper handoff."""
        self.validate(target)
        if not all(self.expected_torque.get(i) for i in IDS):
            raise RuntimeError(f"{self.name}: torque has not been enabled")
        lo, hi = self.config.gripper
        if not lo <= target[-1] <= hi:
            raise ValueError(f"{self.name}: gripper target outside calibration")
        goals = {}
        if not 0.01 <= period <= 0.1:
            raise ValueError("Invalid control period")
        for i, q in zip(PRIMARY, target):
            previous = self.goals[i]
            speed = pi
            if startup:
                speed = 1.0 if i == 9 else 0.5
            step = int(speed * period / RAD_PER_TICK)
            goal = min(previous + step, max(previous - step, ticks(q)))
            if not self.config.min_ticks[i - 1] <= goal <= self.config.max_ticks[i - 1]:
                raise ValueError(f"{self.name} ID {i}: invalid goal {goal}")
            goals[i] = goal
        self.check_tracking(state)
        state.check_fresh()
        self.bus.goals(goals)
        self.goals = goals
        return tuple((goals[i] - 2048) * RAD_PER_TICK for i in PRIMARY)
