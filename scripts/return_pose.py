"""Return selected pairs to the saved ALOHA poses and verify torque-off."""

import json
import math
import sys
import termios
import time
from pathlib import Path

from src.config import JOINTS, LEGACY_ROLE, PRIMARY, SIDES, ArmConfig
from src.robot import MAX_AGE, Robot

POSE_FILE = Path(__file__).resolve().parents[2] / "aloha_simple_script" / "put_back_pose.json"
PERIOD = 0.02
MIN_DURATION = 5.0
MAX_SPEED = 0.10
ALIGNMENT_TICKS = 5
TRACKING_TOLERANCE = 0.10
ARRIVAL_TOLERANCE = 0.05
SETTLE_DRIFT = 0.01
SETTLE_TIME = 0.3
ARRIVAL_TIMEOUT = 5.0


def load_targets(arms: list[ArmConfig], duration: float) -> dict[str, tuple[float, ...]]:
    """Read the same versioned six-joint pose file as aloha_ROS/scripts/return_pose.py."""
    if not math.isfinite(duration) or duration < MIN_DURATION:
        raise ValueError("--duration must be finite and at least 5 seconds")
    data = json.loads(POSE_FILE.read_text())
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or data.get("units") != "radians"
        or data.get("joint_names") != list(JOINTS[:6])
    ):
        raise ValueError(f"{POSE_FILE}: expected version 1, six arm joints in order, and radians")
    poses = data.get("arms")
    names = {f"{role}_{side}" for role in LEGACY_ROLE.values() for side in SIDES}
    if not isinstance(poses, dict) or not poses or set(poses) - names:
        raise ValueError(f"{POSE_FILE}: missing or unknown arms")
    targets = {}
    for arm in arms:
        role, side = arm.name.split("_")
        values = poses.get(f"{LEGACY_ROLE[role]}_{side}")
        if not isinstance(values, list) or len(values) != 6:
            raise ValueError(f"{arm.name}: expected six saved arm angles")
        for joint, q, lo, hi in zip(JOINTS, values, arm.lower, arm.upper):
            if type(q) not in (int, float) or not lo <= q <= hi:
                raise ValueError(f"{arm.name}/{joint}: invalid saved angle {q}, expected [{lo}, {hi}]")
        targets[arm.name] = tuple(values)
    return targets


def preview(targets, duration):
    print(f"Saved poses in radians from {POSE_FILE}")
    for name, target in targets.items():
        print(f"{name} -> {target}")
    if "master_right" in targets:
        print("Verify the right supports before moving. The original file copied the left poses.")
    print(f"Return takes at least {duration:g} s. Planned peak speed {MAX_SPEED:g} rad/s.")
    print("Keep the path clear. Grippers hold their current settings until RELEASE.", flush=True)


def plan_duration(starts, targets, minimum):
    distance = max(abs(a - b) for name, start in starts.items() for a, b in zip(start, targets[name]))
    # Peak slope of the quintic blend. 0.10 rad/s is below 1/4 of either arm's pi rad/s limit.
    return max(minimum, 1.875 * distance / MAX_SPEED)


def interpolate(start, target, u):
    if u >= 1:
        return target
    blend = u**3 * (10 + u * (-15 + 6 * u))
    return tuple(a + (b - a) * blend for a, b in zip(start, target))


def feedback(robots, *, check_health=False):
    states = {name: arm.read(check_health=check_health) for name, arm in robots.items()}
    for name, state in states.items():
        state.check_fresh()
        robots[name].check_tracking(state, TRACKING_TOLERANCE)
    return states


def move(robots, targets, minimum):
    initial = feedback(robots, check_health=True)
    starts = {name: state.position[:6] for name, state in initial.items()}
    for name, arm in robots.items():
        arm.validate(starts[name])
    steps = math.ceil(plan_duration(starts, targets, minimum) / PERIOD)
    print(f"Returning all selected arms together over {steps * PERIOD:.2f} s.", flush=True)
    for name, arm in robots.items():
        arm.seed(initial[name], gripper=False, alignment_ticks=ALIGNMENT_TICKS)
    time.sleep(0.1)
    # Check every starting goal before enabling any arm, then recheck each at torque-on.
    for arm in robots.values():
        arm.verify_seed()
    for arm in robots.values():
        arm.enable_seeded()

    tick = time.monotonic()
    for step in range(1, steps + 1):
        states = feedback(robots)
        time.sleep(max(0, tick + PERIOD - time.monotonic()))
        now = time.monotonic()
        if now - tick > MAX_AGE:
            raise RuntimeError("Return control loop stalled")
        tick = now
        for name, arm in robots.items():
            target = interpolate(starts[name], targets[name], step / steps)
            arm.command(target, states[name], PERIOD, motors=PRIMARY[:-1])


def wait_for_settle(robots, targets, *, confirmed=False):
    deadline = time.monotonic() + ARRIVAL_TIMEOUT
    first = None
    while time.monotonic() < deadline:
        states = feedback(robots, check_health=True)
        pose = tuple(q for state in states.values() for q in state.position[:6])
        now = time.monotonic()
        if any(
            abs(q - t) > ARRIVAL_TOLERANCE
            for name, state in states.items()
            for q, t in zip(state.position, targets[name])
        ):
            if confirmed:
                raise RuntimeError("Arm moved away from its saved pose before release")
            first = None
        elif first is None or any(abs(q - a) > SETTLE_DRIFT for q, a in zip(pose, first)):
            first, since = pose, now
        elif now - since >= SETTLE_TIME:
            return
        time.sleep(PERIOD)
    raise RuntimeError("Saved poses did not settle on all selected arms")


def run(robots: dict[str, Robot], targets, duration):
    if not sys.stdin.isatty():
        raise RuntimeError("Use an interactive terminal to confirm support after the return")
    try:
        move(robots, targets, duration)
        wait_for_settle(robots, targets)
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        print("Saved poses reached. Mechanically support all selected arms.")
        answer = input("Type RELEASE to disable torque including grippers, or Enter to hold: ")
        if answer.strip() != "RELEASE":
            raise RuntimeError("Torque-off cancelled")
        wait_for_settle(robots, targets, confirmed=True)
    except (Exception, KeyboardInterrupt):
        print("Torque-off skipped. Keep the arms supported. Torque may remain on.", file=sys.stderr)
        raise

    failures = []
    for name, arm in robots.items():
        try:
            arm.bus.release_all(arm.config.models)
            print(f"{name}: verified all nine motors off.")
        except (OSError, RuntimeError) as exc:
            failures.append(f"{name}: {exc}")
    if failures:
        raise RuntimeError("Keep arms supported. " + " | ".join(failures))
