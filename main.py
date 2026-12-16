"""Standalone ALOHA control. Running without a command never opens a port."""

import argparse
import signal
import sys
from contextlib import ExitStack, nullcontext
from pathlib import Path

import yaml

from scripts import return_pose
from scripts.calibrate import calibrate
from scripts.teleop import run
from src.bus import connect
from src.config import ROLES, SIDES, load_config, release_devices
from src.robot import Robot

ROOT = Path(__file__).resolve().parent


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(side="both", role=None, dry_run=False, record=False, task=None)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Validate configuration and hardware")
    doctor.add_argument("--offline", dest="dry_run", action="store_true", help="Skip hardware checks")

    def side_command(name, description):
        cmd = commands.add_parser(name, help=description)
        cmd.add_argument("side", choices=(*SIDES, "both"))
        cmd.add_argument("--dry-run", action="store_true", help="Check settings without devices")
        return cmd

    side_command("status", "Read arm positions and motor settings without writes")
    side_command("release", "Disable torque on supported arms and verify all motors")
    returning = side_command("return", "Return to saved poses, then confirm torque-off with RELEASE")
    returning.add_argument(
        "--duration",
        type=float,
        default=return_pose.MIN_DURATION,
        help="Minimum return time in seconds (at least 5)",
    )
    calibration = commands.add_parser(
        "calibrate",
        help="Apply operating modes, profiles and position limits, then calibrate paired offsets",
        description="Support the unloaded arms, keep them still and turn torque off. "
        "Updates changed EEPROM operating modes, writes RAM profiles every time, updates position limits "
        "and corrects paired homing offsets without prompting. Use --dry-run to preview.",
    )
    calibration.add_argument("side", choices=(*SIDES, "both"))
    calibration.add_argument(
        "--role", choices=ROLES, help="Limit calibration to one role (default both)"
    )
    mode = calibration.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview modes, profiles, limits and offsets without writes",
    )
    # Older scripts explicitly selected the behavior that is now the default.
    mode.add_argument("--apply", dest="dry_run", action="store_false", help=argparse.SUPPRESS)
    teleop = side_command("teleop", "Move to the starting pose without prompting and follow the master")
    teleop.add_argument("--record", action="store_true", help="Record RGB and joint data")
    teleop.add_argument("--task", help="Episode folder under datasets/ (default: teleop)")
    args = parser.parse_args(argv)
    if args.task is not None and not args.record:
        parser.error("--task requires --record")
    return args


def release(arms):
    if input("Support all selected arms. Type RELEASE to disable torque: ") != "RELEASE":
        raise RuntimeError("Release cancelled")
    failures = []
    for arm in arms:
        try:
            with connect(arm) as bus:
                bus.release_all(arm.models)
                print(f"{arm.name}: verified all nine motors off.")
        except (OSError, RuntimeError) as exc:
            failures.append(f"{arm.name}: {exc}")
    if failures:
        raise RuntimeError("Keep arms supported. " + " | ".join(failures))


def status(arms):
    """Report each arm even when an earlier one failed inspection."""
    failures = []
    for arm in arms:
        try:
            with connect(arm) as bus:
                state = Robot(arm, bus).inspect(verbose=True)
                print(f"{arm.name} radians:", *(f"{q:.4f}" for q in state.position))
        except (OSError, RuntimeError, ValueError) as exc:
            failures.append(str(exc) if str(exc).startswith(arm.name) else f"{arm.name}: {exc}")
    if failures:
        raise RuntimeError("Status checks failed\n" + "\n".join(failures))


def main(argv=None):
    args = arguments(argv)
    sides = SIDES if args.side == "both" else (args.side,)
    if args.command == "release":
        devices = release_devices(sides)
        if args.dry_run:
            print("Would disable torque on", *(d.name for d in devices), "— no devices opened.")
            return
        return release(devices)

    cfg = load_config()
    roles = (args.role,) if args.role else ROLES
    arms = [cfg.arms[f"{role}_{side}"] for side in sides for role in roles]
    if args.command == "return":
        targets = return_pose.load_targets(arms, args.duration)
        return_pose.preview(targets, args.duration)
        if args.dry_run:
            print("No devices opened.")
            return
    if args.command == "calibrate":
        with ExitStack() as stack:
            robots = [Robot(arm, stack.enter_context(connect(arm))) for arm in arms]
            return calibrate(robots, apply=not args.dry_run, directory=ROOT / "calibrations")

    recording = nullcontext()
    if args.record:
        from src.recording.session import Recorder

        recording = Recorder(ROOT / "datasets", args.task or "teleop", cfg, sides)
    if args.dry_run:
        for arm in arms:
            print(f"{arm.name}  {arm.serial}  gripper={arm.gripper}")
        print(f"OK. {cfg.hz} Hz, start={cfg.start}. No devices opened.")
        return
    if args.command == "status":
        return status(arms)

    with ExitStack() as stack:
        robots = {}
        for arm in arms:
            robot = Robot(arm, stack.enter_context(connect(arm)))
            state = robot.inspect()
            print(f"{robot.name} radians:", *(f"{q:.4f}" for q in state.position))
            robots[robot.name] = robot
        if args.command == "return":
            return return_pose.run(robots, targets, args.duration)
        if args.command != "teleop":
            return
        pairs = {s: (robots[f"master_{s}"], robots[f"shadow_{s}"]) for s in sides}
        print("Keep clear. Starting arms (~1 s), then grippers (~0.5 s).", flush=True)
        with recording as recorder:
            try:
                run(pairs, cfg, recorder)
            finally:
                print("Commands stopped. Torque may remain on. Support arms before release.", flush=True)


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (
        OSError,
        EOFError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        yaml.YAMLError,
    ) as exc:
        sys.exit(f"Error: {exc}")
