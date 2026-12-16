"""Apply operating modes, profiles, limits and offsets from a supported, torque-off pose."""

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from src.bus import (
    HOMING_OFFSET,
    LIMIT_REGISTERS,
    MAX_OFFSET,
    OPERATING_MODE,
    PROFILE_REGISTERS,
    TORQUE,
    supported_modes,
)
from src.config import IDS, JOINTS, PRIMARY, RAD_PER_TICK, SECONDARY_TO_PRIMARY
from src.robot import (
    ALIGNMENT_TICKS,
    PAIR_TOLERANCE,
    Robot,
    check_gripper_current,
    gripper_current,
    register,
)

PAIR_IDS = sorted((*SECONDARY_TO_PRIMARY, *SECONDARY_TO_PRIMARY.values()))
MAX_PAIR_GAP = int(PAIR_TOLERANCE / RAD_PER_TICK)
SAMPLE_COUNT = 5
STILL_TICKS = 2


@dataclass
class Pose:
    positions: dict[int, int]
    offsets: dict[int, int]
    profiles: dict[str, dict[int, int]]
    limits: dict[str, dict[int, int]]
    modes: dict[int, int]
    gripper_current: tuple[int, int] | None
    mode_backup: dict[int, dict[str, int]]

    def gap(self, motor):
        return self.positions[SECONDARY_TO_PRIMARY[motor]] - self.positions[motor]

    @property
    def settings(self):
        return {"operating mode": self.modes} | self.profiles | self.limits

    def with_mode(self, motor, mode, readback):
        # Firmware can zero only this motor's profiles during a mode change.
        profiles = {}
        for field, values in self.profiles.items():
            actual = readback.profiles[field][motor]
            if actual not in (0, values[motor]):
                raise RuntimeError(f"ID {motor}: unexpected {field}={actual} after mode change")
            profiles[field] = values | {motor: actual}
        return replace(self, modes=self.modes | {motor: mode}, profiles=profiles)

    def with_limit(self, motor, field, value):
        limits = self.limits | {field: self.limits[field] | {motor: value}}
        return replace(self, limits=limits)

    def aligned(self, motor, offset):
        primary = SECONDARY_TO_PRIMARY[motor]
        return replace(
            self,
            positions=self.positions | {motor: self.positions[primary]},
            offsets=self.offsets | {motor: offset},
        )


def read_pose(robot: Robot, *, preview=False) -> Pose:
    rows = robot.bus.read(0, 136)
    modes = {i: row[OPERATING_MODE] for i, row in rows.items()}
    mode_backup = {}
    limits = {
        field: {i: register(row, address) for i, row in rows.items()}
        for field, address in LIMIT_REGISTERS.items()
    }
    profiles = {
        field: {i: register(row, address) for i, row in rows.items()}
        for field, address in PROFILE_REGISTERS.items()
    }
    for i, row in rows.items():
        checks = robot.motor_checks(i, row)
        checks["motor ID"] = (row[7], i)
        checks["torque"] = (row[TORQUE], 0)
        lo, hi = limits["min_ticks"][i], limits["max_ticks"][i]
        if not 0 <= lo < hi <= 4095:
            raise RuntimeError(f"{robot.name} ID {i}: invalid stored limits [{lo}, {hi}]")
        for field, values in profiles.items():
            if values[i] > 32767:
                raise RuntimeError(f"{robot.name} ID {i}: invalid stored {field}={values[i]}")
        target = robot.config.min_ticks[i - 1], robot.config.max_ticks[i - 1]
        mode = robot.config.operating_mode(i)
        supported = supported_modes(robot.config.models[i - 1])
        if modes[i] not in supported or mode not in supported:
            raise RuntimeError(f"{robot.name} ID {i}: unsupported operating mode {modes[i]} -> {mode}")
        if modes[i] != mode:
            # Record firmware-managed gains and output settings before they can reset.
            mode_backup[i] = {
                "pwm_limit": register(row, 36, 2),
                "goal_pwm": register(row, 100, 2, signed=True),
                "velocity_i": register(row, 76, 2),
                "velocity_p": register(row, 78, 2),
                "position_d": register(row, 80, 2),
                "position_i": register(row, 82, 2),
                "position_p": register(row, 84, 2),
                "feedforward_2": register(row, 88, 2),
                "feedforward_1": register(row, 90, 2),
            }
        if not preview and (i in SECONDARY_TO_PRIMARY or (lo, hi) != target or modes[i] != mode):
            checks["status return level"] = (row[68], 2)
        for field, (actual, expected) in checks.items():
            if actual != expected:
                raise RuntimeError(f"{robot.name} ID {i}: {field} is {actual}, expected {expected}")
        if row[122] or abs(register(row, 128, signed=True)) > 1:
            raise RuntimeError(f"{robot.name} ID {i}: arm is moving")
    offsets = {i: register(rows[i], HOMING_OFFSET, signed=True) for i in PAIR_IDS}
    for i in PAIR_IDS:
        if abs(offsets[i]) > MAX_OFFSET:
            raise RuntimeError(f"{robot.name} ID {i}: invalid stored offset {offsets[i]}")
    positions = {i: register(rows[i], 132, signed=True) for i in IDS}
    current = None if robot.config.master else gripper_current(rows[9])
    return Pose(positions, offsets, profiles, limits, modes, current, mode_backup)


def check_limits(robot: Robot, readings, *, preview=False, corrections=None):
    motors = IDS if corrections is None else corrections
    for i in motors:
        low, high = robot.config.min_ticks[i - 1], robot.config.max_ticks[i - 1]
        for reading in readings:
            ticks = reading.positions[i]
            if corrections is not None:
                delta = corrections[i] - reading.offsets[i]
                ticks += -delta if robot.config.drive[i - 1] & 1 else delta
            if low <= ticks <= high:
                continue
            label = "projected position" if corrections else "position"
            message = f"{robot.name} ID {i}: {label} {ticks} outside [{low}, {high}] ticks"
            if not preview:
                raise RuntimeError(message)
            print(f"Warning: {message}")
            break


def check_stability(robot: Robot, samples: list[Pose], *, restoring=False):
    offsets = samples[0].offsets
    settings = samples[0].settings
    for s in samples[1:]:
        if s.gripper_current != samples[0].gripper_current:
            raise RuntimeError(
                f"{robot.name} ID 9: gripper current goal/limit readback {s.gripper_current}, "
                f"expected {samples[0].gripper_current}"
            )
        if s.offsets != offsets:
            raise RuntimeError(f"{robot.name}: offset readback {s.offsets}, expected {offsets}")
        for field, values in s.settings.items():
            expected = settings[field]
            for i, value in expected.items():
                actual = values[i]
                if actual != value:
                    raise RuntimeError(
                        f"{robot.name} ID {i}: {field} readback {actual}, expected {value}"
                    )
    for i in IDS:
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
    if samples[0].gripper_current is not None:
        try:
            check_gripper_current(*samples[0].gripper_current)
        except RuntimeError as exc:
            raise RuntimeError(f"{robot.name} {exc}") from exc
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


def propose_modes(robot: Robot, pose: Pose) -> dict[int, int]:
    changes = {}
    for motor, old in pose.modes.items():
        mode = robot.config.operating_mode(motor)
        if old != mode:
            print(f"{robot.name} ID {motor}: EEPROM operating mode={old} -> {mode}")
            changes[motor] = mode
    if pose.gripper_current is not None:
        goal, limit = pose.gripper_current
        print(f"{robot.name} ID 9: preserve gripper current goal/limit {goal}/{limit}")
    return changes


def propose_profiles(robot: Robot, pose: Pose) -> dict[str, dict[int, int]]:
    changes = {}
    for field, values in pose.profiles.items():
        target = getattr(robot.config, field)
        mismatches = set(values.values()) - {target}
        print(f"{robot.name} all motors: write {field}={target} to RAM")
        for old in sorted(mismatches):
            ids = [str(i) for i, value in values.items() if value == old]
            label = "ID" if len(ids) == 1 else "IDs"
            print(f"{robot.name} {label} {','.join(ids)}: {field}={old} -> {target}")
        changes[field] = dict.fromkeys(values, target)
    return changes


def propose_limits(robot: Robot, pose: Pose) -> dict[str, dict[int, int]]:
    changes = {}
    for field, values in pose.limits.items():
        targets = getattr(robot.config, field)
        changes[field] = {}
        for i, old in values.items():
            new = targets[i - 1]
            if old != new:
                print(f"{robot.name} ID {i}: EEPROM {field}={old} -> {new}")
                changes[field][i] = new
    return changes


def save_backup(directory: Path, robots, samples, changes, profiles, limits, modes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ.json")
    data = {
        r.name: {
            "serial": r.config.serial,
            "poses": [asdict(samples[r.name][-1])],
            "samples": [s.positions for s in samples[r.name]],
            "original_modes": samples[r.name][-1].modes,
            "proposed_modes": modes[r.name],
            "original_offsets": samples[r.name][-1].offsets,
            "proposed_offsets": changes[r.name],
            "proposed_profiles": profiles[r.name],
            "original_limits": samples[r.name][-1].limits,
            "proposed_limits": limits[r.name],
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


def restore_profiles(attempted, attempted_modes, samples):
    """Mode changes can reset both profiles even before the first RAM write."""
    reset = {}
    for robot, motor, _, _ in attempted_modes:
        reset.setdefault(robot, set()).add(motor)
        for field in PROFILE_REGISTERS:
            attempted.setdefault((robot, field), {})
    for (robot, field), target in reversed(attempted.items()):
        old = samples[robot.name][0].profiles[field]
        try:
            current = read_pose(robot)
            values = current.profiles[field]
            if values == old:
                continue
            for i, value in values.items():
                if value == 0 and i in reset.get(robot, ()):
                    continue
                if value not in (old[i], target.get(i)):
                    raise RuntimeError(f"unexpected ID {i} value {value}")
            time.sleep(0.05)
            check_stability(robot, [current, read_pose(robot)], restoring=True)
            robot.bus.write_profile(field, values, old)
            if read_pose(robot).profiles[field] != old:
                raise RuntimeError("profile readback failed")
            print(f"{robot.name}: restored original {field}")
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"{robot.name}: could not verify restoration of {field}: {exc}", flush=True)


def restore_eeprom(attempted):
    """Restore only known changes on responsive, stationary, torque-off arms."""
    for robot, motor, field, old, new in reversed(attempted):
        try:
            current = read_pose(robot)
            value = current.offsets[motor] if field == "offset" else current.limits[field][motor]
            if value == old:
                continue
            if value != new:
                raise RuntimeError(f"unexpected {field} {value}")
            time.sleep(0.05)
            check_stability(robot, [current, read_pose(robot)], restoring=True)
            if field == "offset":
                robot.bus.write_homing_offset(motor, old)
                restored = read_pose(robot).offsets[motor]
            else:
                robot.bus.write_position_limit(motor, field, old)
                restored = read_pose(robot).limits[field][motor]
            if restored != old:
                raise RuntimeError(f"{field} readback {restored}, expected {old}")
            print(f"{robot.name} ID {motor}: restored original {field} {old}")
        except (OSError, RuntimeError, ValueError) as exc:
            print(
                f"{robot.name} ID {motor}: could not verify restoration of {field}={old}: {exc}",
                flush=True,
            )


def preserve_gripper_current(robot, original, current):
    """A mode change can replace a lower current goal with the EEPROM limit."""
    if original == current.gripper_current:
        return current
    goal, limit = original
    if current.gripper_current == (limit, limit) and goal < limit:
        robot.bus.restore_gripper_current(goal, limit)
        current = read_pose(robot)
    if current.gripper_current != original:
        raise RuntimeError(
            f"{robot.name} ID 9: unexpected gripper current goal/limit {current.gripper_current}, "
            f"expected {original}"
        )
    return current


def restore_modes(attempted, samples):
    """Revert known mode changes before restoring any RAM profiles."""
    for robot, motor, old, new in reversed(attempted):
        try:
            current = read_pose(robot)
            mode = current.modes[motor]
            if mode == old:
                continue
            if mode != new:
                raise RuntimeError(f"unexpected mode {mode}")
            time.sleep(0.05)
            check_stability(robot, [current, read_pose(robot)], restoring=True)
            robot.bus.write_operating_mode(motor, old)
            restored = read_pose(robot)
            if restored.modes[motor] != old:
                raise RuntimeError(f"operating mode readback {restored.modes[motor]}, expected {old}")
            if motor == 9 and not robot.config.master:
                restored = preserve_gripper_current(
                    robot, samples[robot.name][0].gripper_current, restored
                )
            if restored.mode_backup.get(motor) != samples[robot.name][0].mode_backup[motor]:
                raise RuntimeError("firmware reset gains or PWM settings, compare with the backup")
            print(f"{robot.name} ID {motor}: restored original operating mode {old}")
        except (OSError, RuntimeError, ValueError) as exc:
            print(
                f"{robot.name} ID {motor}: could not verify restoration of operating mode {old}: {exc}",
                flush=True,
            )


def apply_modes(robot, expected, modes, attempted):
    for motor, new in modes.items():
        before = checked_readback(robot, expected)
        attempted.append((robot, motor, before.modes[motor], new))
        robot.bus.write_operating_mode(motor, new)
        current = read_pose(robot)
        if current.modes[motor] != new:
            raise RuntimeError(
                f"{robot.name} ID {motor}: operating mode readback {current.modes[motor]}, expected {new}"
            )
        expected = [s.with_mode(motor, new, current) for s in expected]
        check_limits(robot, [current])
        if motor == 9 and not robot.config.master:
            # Verify every other field before restoring a firmware-reset current goal.
            unchanged = replace(current, gripper_current=before.gripper_current)
            check_stability(robot, [*expected, unchanged])
            current = preserve_gripper_current(robot, before.gripper_current, current)
            check_limits(robot, [current])
        check_stability(robot, [*expected, current])
        print(f"{robot.name} ID {motor}: verified operating mode={new}")
    return expected


def apply_profiles(robot, expected, profiles, attempted):
    for field, target in profiles.items():
        current = checked_readback(robot, expected)
        old = current.profiles[field]
        attempted[robot, field] = target
        robot.bus.write_profile(field, old, target, force=True)
        expected = [replace(s, profiles=s.profiles | {field: target}) for s in expected]
        checked_readback(robot, expected)
        print(f"{robot.name}: verified {field}={getattr(robot.config, field)} on all motors")
    return expected


def apply_limits(robot, expected, limits, attempted):
    for motor in IDS:
        # Raise the upper endpoint first if the new minimum would cross it.
        fields = ("min_ticks", "max_ticks")
        if robot.config.min_ticks[motor - 1] >= expected[0].limits["max_ticks"][motor]:
            fields = fields[::-1]
        for field in fields:
            if motor not in limits[field]:
                continue
            new = limits[field][motor]
            current = checked_readback(robot, expected)
            old = current.limits[field][motor]
            expected = [s.with_limit(motor, field, new) for s in expected]
            attempted.append((robot, motor, field, old, new))
            robot.bus.write_position_limit(motor, field, new)
            checked_readback(robot, expected)
            print(f"{robot.name} ID {motor}: verified {field}={new}")
    return expected


def check_correction(robot, expected, current, motor, new):
    gap = current.gap(motor)
    if gap == 0:
        return
    correction = median(s.gap(motor) for s in expected)
    if gap * correction < 0:
        raise RuntimeError(
            f"{robot.name} ID {motor}: difference reversed from {correction} to {gap} ticks"
        )
    residual = gap - correction
    if abs(residual) > ALIGNMENT_TICKS:
        raise RuntimeError(f"{robot.name} ID {motor}: alignment changed by {residual} ticks")
    check_limits(robot, [current], corrections={motor: new})


def apply_offsets(robot, expected, changes, attempted):
    for motor, new in changes.items():
        current = checked_readback(robot, expected)
        if current.gap(motor) == 0:
            print(f"{robot.name} ID {motor}: already aligned, keeping offset {current.offsets[motor]}")
            continue
        check_correction(robot, expected, current, motor, new)
        attempted.append((robot, motor, "offset", current.offsets[motor], new))
        robot.bus.write_homing_offset(motor, new)
        expected = [s.aligned(motor, new) for s in expected]
        time.sleep(0.05)
        gap = checked_readback(robot, expected).gap(motor)
        if abs(gap) > ALIGNMENT_TICKS:
            raise RuntimeError(f"{robot.name} ID {motor}: residual difference {gap} ticks")
        print(f"{robot.name} ID {motor}: verified offset {new}, difference {gap} ticks")
    return expected


def calibrate(robots: list[Robot], *, apply: bool, directory: Path):
    print("Selected arms:", *(r.name for r in robots))
    print(
        f"Taking {SAMPLE_COUNT} readings per arm. Keep the arms supported, unloaded and still with torque off."
    )
    samples = {r.name: sample(r, preview=not apply) for r in robots}
    modes = {r.name: propose_modes(r, samples[r.name][-1]) for r in robots}
    changes = {r.name: propose(r, samples[r.name]) for r in robots}
    profiles = {r.name: propose_profiles(r, samples[r.name][-1]) for r in robots}
    limits = {r.name: propose_limits(r, samples[r.name][-1]) for r in robots}
    for robot in robots:
        name = robot.name
        if changes[name]:
            check_limits(robot, samples[name], preview=not apply, corrections=changes[name])
        if apply:
            current = checked_readback(robot, samples[name])
            for motor, new in changes[name].items():
                check_correction(robot, samples[name], current, motor, new)
    if not apply:
        print("Single-pose preview only. No registers written.")
        return
    path = save_backup(directory, robots, samples, changes, profiles, limits, modes)
    attempted_modes = []
    attempted_profiles = {}
    attempted_eeprom = []
    expected = samples.copy()
    try:
        for robot in robots:
            name = robot.name
            expected[name] = apply_modes(robot, expected[name], modes[name], attempted_modes)
        for robot in robots:
            name = robot.name
            expected[name] = apply_profiles(robot, expected[name], profiles[name], attempted_profiles)
        for robot in robots:
            name = robot.name
            expected[name] = apply_limits(robot, expected[name], limits[name], attempted_eeprom)
        for robot in robots:
            name = robot.name
            expected[name] = apply_offsets(robot, expected[name], changes[name], attempted_eeprom)
        for robot in robots:
            current = checked_readback(robot, expected[robot.name])
            for motor in SECONDARY_TO_PRIMARY:
                gap = current.gap(motor)
                if abs(gap) > ALIGNMENT_TICKS:
                    raise RuntimeError(f"{robot.name} ID {motor}: residual difference {gap} ticks")
    except (Exception, KeyboardInterrupt):
        if attempted_eeprom or attempted_profiles or attempted_modes:
            print(f"Calibration interrupted. Check settings against {path} before motion.", flush=True)
            restore_eeprom(attempted_eeprom)
            restore_modes(attempted_modes, samples)
            restore_profiles(attempted_profiles, attempted_modes, samples)
        raise
    print("Calibration complete. Run status before teleoperation.")
