"""One independent tracking loop per pair, supervised by the main thread."""

import math
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Event

from src.config import PRIMARY, Config, ticks
from src.robot import MAX_AGE, Robot, State, max_step_ticks

ARRIVAL_TIMEOUT = 5.0
ARRIVAL_SETTLE = 0.3


def map_gripper(value, source, destination):
    if not math.isfinite(value):
        raise ValueError("Invalid master gripper reading")
    closed, opened = source
    lo, hi = destination
    if value <= closed:
        return lo
    if value >= opened:
        return hi
    return lo + (value - closed) / (opened - closed) * (hi - lo)


def arrived(state: State, target):
    return (
        all(abs(q - goal) <= 0.05 for q, goal in zip(state.position[:6], target))
        and abs(state.position[6] - target[6]) <= 0.15
    )


def ramp_start(robot: Robot, state: State):
    """Keep the first interpolated command inside the calibrated endpoints."""
    cfg = robot.config
    lower = (*cfg.lower, cfg.gripper[0])
    upper = (*cfg.upper, cfg.gripper[1])
    return tuple(min(hi, max(lo, q)) for q, lo, hi in zip(state.position, lower, upper))


def move_to_start(robots, targets, samples, hz):
    """Match ALOHA move_arms (1 s), then move_grippers (0.5 s), including both endpoints."""
    period = 1 / hz
    for motors, frames in ((PRIMARY[:-1], hz), (PRIMARY[-1:], hz // 2)):
        # Stretch only a move that would otherwise be clipped by the per-command speed limit.
        travel = max(
            abs(ticks(q) - robot.goals[i])
            for robot, target in zip(robots, targets)
            for i, q in zip(PRIMARY, target)
            if i in motors
        )
        steps = max(frames, 1 + math.ceil(travel / max_step_ticks(period)))
        for step, (_, *states) in zip(range(steps), samples):
            if step == 0:
                starts = [ramp_start(robot, state) for robot, state in zip(robots, states)]
            fraction = step / (steps - 1)
            for robot, state, start, target in zip(robots, states, starts, targets):
                pose = (
                    target
                    if step == steps - 1
                    else tuple(a + (b - a) * fraction for a, b in zip(start, target))
                )
                robot.command(pose, state, period, motors=motors)


def feedback(master: Robot, shadow: Robot, period: float, stop: Event):
    """Use one fresh measurement per arm per cycle. Never rush to catch up."""
    last = time.monotonic()
    while not stop.is_set():
        now = time.monotonic()
        if now - last > max(MAX_AGE, 2 * period):
            raise RuntimeError(f"{master.name}: control loop stalled")
        last = now
        master_state, shadow_state = master.read(), shadow.read()
        master_state.check_fresh()
        if stop.is_set():
            return
        yield now, master_state, shadow_state
        stop.wait(max(0, now + period - time.monotonic()))


def track(side: str, master: Robot, shadow: Robot, cfg: Config, stop: Event, record=None):
    period = 1 / cfg.hz
    source, destination = master.config.gripper, shadow.config.gripper
    master_target = (*cfg.start, sum(source) / 2)
    shadow_target = (*cfg.start, destination[0])
    settled = None
    commands = 0
    samples = iter(feedback(master, shadow, period, stop))
    try:
        move_to_start((master, shadow), (master_target, shadow_target), samples, cfg.hz)
        deadline = time.monotonic() + ARRIVAL_TIMEOUT
        for now, master_state, shadow_state in samples:
            if now > deadline:
                raise RuntimeError(f"{side}: startup targets did not settle")
            master.check_tracking(master_state)
            shadow.check_tracking(shadow_state)
            if not (
                arrived(master_state, master_target)
                and arrived(shadow_state, shadow_target)
                and master_state.position[6] > cfg.trigger
            ):
                settled = None
            elif settled is None:
                settled = now
            elif now - settled >= ARRIVAL_SETTLE:
                master.release((9,))
                print(f"{side}: hold the master and close its gripper to start.", flush=True)
                break

        for _, master_state, shadow_state in samples:
            master.check_tracking(master_state)
            shadow.check_tracking(shadow_state)
            if master_state.position[6] < cfg.trigger:
                master.release()
                print(f"{side}: tracking.", flush=True)
                break

        began = time.monotonic()
        for _, master_state, shadow_state in samples:
            gripper = map_gripper(master_state.position[6], source, destination)
            sent = shadow.command((*master_state.position[:6], gripper), shadow_state, period)
            commands += 1
            if record:
                record(side, commands, sent, master_state, shadow_state)
    finally:
        stop.set()
        if commands:
            rate = commands / (time.monotonic() - began)
            print(f"{side}: {commands} commands, {rate:.1f} Hz average.", flush=True)


def run(pairs, config, recorder=None):
    # Recheck all arms after camera startup, before any write.
    arms = [arm for pair in pairs.values() for arm in pair]
    for arm in arms:
        arm.inspect()
    for master, shadow in pairs.values():
        shadow.enable()
        master.enable()

    stop = Event()
    with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
        try:
            workers = [
                pool.submit(
                    track, side, master, shadow, config, stop, recorder.sample if recorder else None
                )
                for side, (master, shadow) in pairs.items()
            ]
            while not wait(workers, timeout=0.02, return_when=FIRST_COMPLETED).done:
                if recorder:
                    recorder.poll()
            for worker in workers:
                worker.result()
        finally:
            stop.set()
