"""Calibrate paired offsets and motion profiles from one supported, torque-off pose."""

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from src.bus import HOMING_OFFSET, MAX_OFFSET, PROFILE_REGISTERS, TORQUE
from src.config import JOINTS, PRIMARY, RAD_PER_TICK, SECONDARY_TO_PRIMARY
from src.robot import ALIGNMENT_TICKS, PAIR_TOLERANCE, PROFILE_TARGETS, Robot, register

PAIR_IDS = sorted((*SECONDARY_TO_PRIMARY, *SECONDARY_TO_PRIMARY.values()))
MAX_PAIR_GAP = int(PAIR_TOLERANCE / RAD_PER_TICK)
SAMPLE_COUNT = 5
STILL_TICKS = 2


@dataclass
class Pose:
    positions: dict[int, int]
    offsets: dict[int, int]
    profiles: dict[str, dict[int, int]]

    def gap(self, motor):
        return self.positions[SECONDARY_TO_PRIMARY[motor]] - self.positions[motor]

    def aligned(self, motor, offset):
        primary = SECONDARY_TO_PRIMARY[motor]
        return replace(
            self,
            positions=self.positions | {motor: self.positions[primary]},
            offsets=self.offsets | {motor: offset},
        )


def read_pose(robot: Robot, *, preview=False) -> Pose:
    rows = robot.bus.read(0, 136)
    for i, row in rows.items():
        checks = robot.motor_checks(i, row)
        checks["motor ID"] = (row[7], i)
        checks["torque"] = (row[TORQUE], 0)
        if i in SECONDARY_TO_PRIMARY and not preview:
            checks["status return level"] = (row[68], 2)
        for field, (actual, expected) in checks.items():
            if actual != expected:
                raise RuntimeError(f"{robot.name} ID {i}: {field} is {actual}, expected {expected}")
    offsets = {i: register(rows[i], HOMING_OFFSET, signed=True) for i in PAIR_IDS}
    for i in PAIR_IDS:
        if abs(offsets[i]) > MAX_OFFSET:
            raise RuntimeError(f"{robot.name} ID {i}: invalid stored offset {offsets[i]}")
        if rows[i][122] or abs(register(rows[i], 128, signed=True)) > 1:
            raise RuntimeError(f"{robot.name} ID {i}: arm is moving")
    profiles = {
        field: {i: register(row, address) for i, row in rows.items()}
        for field, address in PROFILE_REGISTERS.items()
    }
    return Pose({i: register(rows[i], 132, signed=True) for i in PAIR_IDS}, offsets, profiles)


def check_limits(robot: Robot, readings, *, preview=False):
    for i in PAIR_IDS:
        low, high = robot.config.min_ticks[i - 1], robot.config.max_ticks[i - 1]
        for reading in readings:
            ticks = reading.positions[i]
            if low <= ticks <= high:
                continue
            message = f"{robot.name} ID {i}: position {ticks} outside [{low}, {high}] ticks"
            if not preview:
                raise RuntimeError(message)
            print(f"Warning: {message}")
            break


def check_stability(robot: Robot, samples: list[Pose], *, restoring=False):
    offsets = samples[0].offsets
    for s in samples[1:]:
        if s.offsets != offsets:
            raise RuntimeError(f"{robot.name}: offset readback {s.offsets}, expected {offsets}")
        for field, expected in samples[0].profiles.items():
            for i, value in expected.items():
                actual = s.profiles[field][i]
                if actual != value:
                    raise RuntimeError(
                        f"{robot.name} ID {i}: {field} readback {actual}, expected {value}"
                    )
    for i in PAIR_IDS:
        values = [s.positions[i] for s in samples]
        if max(values) - min(values) > STILL_TICKS:
            raise RuntimeError(
                f"{robot.name} ID {i}: unstable position [{min(values)}, {max(values)}] ticks"
            )
    for motor, primary in SECONDARY_TO_PRIMARY.items():
        gaps = [s.gap(motor) for s in samples]
        if not restoring and max(map(abs, gaps)) > MAX_PAIR_GAP:
            raise RuntimeError(
                f"{robot.name} IDs {primary}/{motor}: excessive misalignment "
                f"{min(gaps)}..{max(gaps)} ticks, inspect the assembly"
            )
        if max(gaps) - min(gaps) > STILL_TICKS:
            raise RuntimeError(
                f"{robot.name} IDs {primary}/{motor}: differences [{min(gaps)}, {max(gaps)}] "
                f"span more than {STILL_TICKS} ticks"
            )


def sample(robot: Robot, *, preview=False) -> list[Pose]:
    """Read both motors together so each difference comes from the same snapshot."""
    samples = [read_pose(robot, preview=preview)]
    for _ in range(SAMPLE_COUNT - 1):
        time.sleep(0.04)
        samples.append(read_pose(robot, preview=preview))
    check_limits(robot, samples, preview=preview)
    check_stability(robot, samples)
    return samples


def propose(robot: Robot, samples: list[Pose]) -> dict[int, int]:
    """Estimate a persistent paired offset at one supported pose."""
    last = samples[-1]
    changes = {}
    for motor, primary in SECONDARY_TO_PRIMARY.items():
        label = f"{robot.name} {JOINTS[PRIMARY.index(primary)]} IDs {primary}/{motor}"
        gaps = [s.gap(motor) for s in samples]
        center = median(gaps)
        # Correct only differences that consistently point in the same direction.
        gap = 0 if min(gaps) <= 0 <= max(gaps) else center
        # Interbotix robot_init_operating_modes() first zeros the secondary offset.
        # Adding the signed gap to the stored offset avoids that intermediate write.
        old = last.offsets[motor]
        new = old - gap if robot.config.drive[motor - 1] & 1 else old + gap
        if abs(new) > MAX_OFFSET:
            raise RuntimeError(f"{label}: proposed offset {new} outside single-turn range")
        print(
            f"{label}  last ticks={last.positions[primary]}/{last.positions[motor]}  "
            f"median difference={center:g}  range=[{min(gaps)}, {max(gaps)}]  ID {motor} offset={old} -> {new}"
        )
        if new != old:
            changes[motor] = new
    return changes


def propose_profiles(robot: Robot, pose: Pose) -> dict[str, dict[int, int]]:
    changes = {}
    for field, values in pose.profiles.items():
        target = PROFILE_TARGETS[field]
        mismatches = set(values.values()) - {target}
        if not mismatches:
            continue
        for old in sorted(mismatches):
            ids = [str(i) for i, value in values.items() if value == old]
            label = "ID" if len(ids) == 1 else "IDs"
            print(f"{robot.name} {label} {','.join(ids)}: {field}={old} -> {target}")
        changes[field] = dict.fromkeys(values, target)
    return changes


def save_backup(directory: Path, robots, samples, changes, profiles) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ.json")
    data = {
        r.name: {
            "serial": r.config.serial,
            "poses": [asdict(samples[r.name][-1])],
            "samples": [s.positions for s in samples[r.name]],
            "original_offsets": samples[r.name][-1].offsets,
            "proposed_offsets": changes[r.name],
            "proposed_profiles": profiles[r.name],
        }
        for r in robots
    }
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    print(f"Calibration backup saved to {path}", flush=True)
    return path


def checked_readback(robot: Robot, expected: list[Pose]) -> Pose:
    """Check one fresh snapshot against the expected range without sampling again."""
    current = read_pose(robot)
    check_limits(robot, [current])
    check_stability(robot, [*expected, current])
    return current


def restore_profiles(attempted):
    """A sync write can reach only some motors. Restore the ones that changed."""
    for robot, field, old, target in reversed(attempted):
        try:
            current = read_pose(robot)
            values = current.profiles[field]
            if values == old:
                continue
            for i, value in values.items():
                if value not in (old[i], target[i]):
                    raise RuntimeError(f"unexpected ID {i} value {value}")
            time.sleep(0.05)
            check_stability(robot, [current, read_pose(robot)], restoring=True)
            robot.bus.write_profile(field, values, old)
            if read_pose(robot).profiles[field] != old:
                raise RuntimeError("profile readback failed")
            print(f"{robot.name}: restored original {field}")
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"{robot.name}: could not verify restoration of {field}: {exc}", flush=True)


def restore_offsets(attempted):
    """Restore only known changes on responsive, stationary, torque-off arms."""
    for robot, motor, old, new in reversed(attempted):
        try:
            current = read_pose(robot)
            if current.offsets[motor] == old:
                continue
            if current.offsets[motor] != new:
                raise RuntimeError(f"unexpected offset {current.offsets[motor]}")
            time.sleep(0.05)
            check_stability(robot, [current, read_pose(robot)], restoring=True)
            robot.bus.write_homing_offset(motor, old)
            if read_pose(robot).offsets[motor] != old:
                raise RuntimeError("offset readback failed")
            print(f"{robot.name} ID {motor}: restored original offset {old}")
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"{robot.name} ID {motor}: could not verify restoration of {old}: {exc}", flush=True)


def calibrate(robots: list[Robot], *, apply: bool, directory: Path):
    print("Selected arms:", *(r.name for r in robots))
    print(
        f"Taking {SAMPLE_COUNT} readings per arm. Keep the arms supported, unloaded and still with torque off."
    )
    samples = {r.name: sample(r, preview=not apply) for r in robots}
    changes = {r.name: propose(r, samples[r.name]) for r in robots}
    profiles = {r.name: propose_profiles(r, samples[r.name][-1]) for r in robots}
    if not apply:
        print("Single-pose preview only. No registers written.")
        return
    if not any(changes.values()) and not any(profiles.values()):
        print("No consistent correction needed. No registers written.")
        return
    path = save_backup(directory, robots, samples, changes, profiles)
    attempted_offsets = []
    attempted_profiles = []
    try:
        for robot in robots:
            expected = samples[robot.name]
            for motor, new in changes[robot.name].items():
                current = checked_readback(robot, expected)
                gap = current.gap(motor)
                if gap == 0:
                    print(
                        f"{robot.name} ID {motor}: already aligned, keeping offset {current.offsets[motor]}"
                    )
                    continue
                correction = median(s.gap(motor) for s in expected)
                if gap * correction < 0:
                    raise RuntimeError(
                        f"{robot.name} ID {motor}: difference reversed from {correction} to {gap} ticks"
                    )
                # Do not write a correction that would already fail the alignment readback.
                residual = gap - correction
                if abs(residual) > ALIGNMENT_TICKS:
                    raise RuntimeError(f"{robot.name} ID {motor}: alignment changed by {residual} ticks")
                attempted_offsets.append((robot, motor, current.offsets[motor], new))
                robot.bus.write_homing_offset(motor, new)
                expected = [s.aligned(motor, new) for s in expected]
                time.sleep(0.05)
                gap = checked_readback(robot, expected).gap(motor)
                if abs(gap) > ALIGNMENT_TICKS:
                    raise RuntimeError(f"{robot.name} ID {motor}: residual difference {gap} ticks")
                print(f"{robot.name} ID {motor}: verified offset {new}, difference {gap} ticks")
            for field, target in profiles[robot.name].items():
                current = checked_readback(robot, expected)
                old = current.profiles[field]
                attempted_profiles.append((robot, field, old, target))
                robot.bus.write_profile(field, old, target)
                expected = [replace(s, profiles=s.profiles | {field: target}) for s in expected]
                checked_readback(robot, expected)
                print(f"{robot.name}: verified {field}={PROFILE_TARGETS[field]} on all motors")
    except (Exception, KeyboardInterrupt):
        if attempted_offsets or attempted_profiles:
            print(
                f"Calibration interrupted. Check offsets and profiles against {path} before motion.",
                flush=True,
            )
            restore_profiles(attempted_profiles)
            restore_offsets(attempted_offsets)
        raise
    print("Calibration complete. Run status before teleoperation.")
