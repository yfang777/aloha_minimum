import math
import struct
import time
import unittest
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import main
from scripts.teleop import map_gripper, move_to_start, run
from src.bus import GOAL, TORQUE
from src.config import (
    CONFIG_PATH,
    PRIMARY,
    RAD_PER_TICK,
    SIDES,
    load_config,
    release_devices,
    ticks,
)
from tests.motors import Motors


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.devices = {name: Motors(self.cfg, name) for name in self.cfg.arms}
        self.shadow = self.devices["shadow_left"]
        self.arm = self.shadow.robot

    def test_original_arm_names_load_as_shadow(self):
        with TemporaryDirectory() as directory:
            legacy = Path(directory) / "config.yaml"
            legacy.write_text(CONFIG_PATH.read_text().replace("shadow", "puppet"))
            self.assertEqual(load_config(legacy), self.cfg)
            self.assertEqual(release_devices(SIDES, legacy), release_devices(SIDES))

    def test_offline_commands_do_not_connect(self):
        with patch("main.connect", side_effect=AssertionError), redirect_stdout(StringIO()):
            main.main(["doctor", "--offline"])
            for cmd in ("teleop", "status", "release"):
                main.main([cmd, "both", "--dry-run"])

    def test_status_reads_all_arms_without_writes(self):
        with patch("main.connect", self.connect), redirect_stdout(StringIO()) as out:
            main.main(["status", "both"])
        self.assertEqual(out.getvalue().count("model="), 36)
        for side in SIDES:
            self.assertIn(f"shadow_{side} ID 1 ", out.getvalue())
        self.assertFalse(any(d.writes for d in self.devices.values()))

    def test_status_uses_one_sample_at_elbow_limit(self):
        master = self.devices["master_left"]
        struct.pack_into("<i", master.rows[4], 132, 3093)
        struct.pack_into("<i", master.rows[5], 132, 3094)
        read = master.robot.bus.read

        def drift_after_sample(*args, **kwargs):
            rows = read(*args, **kwargs)
            struct.pack_into("<i", master.rows[5], 132, 3095)
            return rows

        with (
            patch("main.connect", self.connect),
            patch.object(master.robot.bus, "read", side_effect=drift_after_sample) as sample,
            redirect_stdout(StringIO()) as out,
        ):
            main.main(["status", "left"])
        sample.assert_called_once()
        self.assertIn("ticks=3094  limits=[648, 3094]", out.getvalue())
        with self.assertRaisesRegex(RuntimeError, "elbow_secondary.*3095"):
            master.robot.read()
        self.assertFalse(master.writes)

    def test_status_reports_all_arms_but_teleop_rejects_over_limit_secondary(self):
        master = self.devices["master_left"]
        struct.pack_into("<i", master.rows[4], 132, 3093)
        struct.pack_into("<i", master.rows[5], 132, 3095)
        for i in range(1, 9):
            struct.pack_into("<II", self.devices["shadow_right"].rows[i], 108, 300, 2000)
        with (
            patch("main.connect", self.connect),
            redirect_stdout(StringIO()) as out,
            self.assertRaisesRegex(
                RuntimeError, r"master_left: ID 5 .*3095 outside \[648, 3094\]"
            ) as error,
        ):
            main.main(["status", "both"])
        self.assertEqual(out.getvalue().count("model="), 36)
        self.assertIn("ticks=3095  limits=[648, 3094]", out.getvalue())
        summary = str(error.exception)
        self.assertIn("shadow_right: IDs 1,2,3,4,5,6,7,8: profile acceleration is 300", summary)
        self.assertEqual(summary.count("profile velocity is 2000, expected 0"), 1)
        with (
            patch("main.connect", self.connect),
            patch("builtins.input", side_effect=AssertionError("prompted for motion")),
            self.assertRaisesRegex(RuntimeError, "elbow_secondary.*3095"),
        ):
            main.main(["teleop", "both"])
        self.assertFalse(any(d.writes for d in self.devices.values()))

    def connect(self, arm):
        return nullcontext(self.devices[arm.name].robot.bus)

    def test_last_arm_fails_before_any_write(self):
        self.devices["shadow_right"].rows[9][11] = 3
        with (
            patch("main.connect", self.connect),
            redirect_stdout(StringIO()),
            self.assertRaisesRegex(RuntimeError, "operating mode"),
        ):
            main.main(["teleop", "both"])
        self.assertFalse(any(d.writes for d in self.devices.values()))

    def test_release_makes_best_effort_despite_failure_or_alert(self):
        self.devices["master_left"].drop = 1
        self.shadow.alert[1] = 0x80
        for device in self.devices.values():
            for row in device.rows.values():
                row[TORQUE] = 1
        with (
            patch("main.connect", self.connect),
            patch("builtins.input", return_value="RELEASE"),
            self.assertRaisesRegex(RuntimeError, "master_left"),
        ):
            main.main(["release", "both"])
        for name in ("shadow_left", "master_right", "shadow_right"):
            self.assertTrue(all(row[TORQUE] == 0 for row in self.devices[name].rows.values()))

    def test_conversion_and_joint_limits(self):
        self.assertEqual((ticks(-1.97), ticks(1.64)), (763, 3117))
        for count in range(4096):
            self.assertEqual(ticks((count - 2048) * RAD_PER_TICK), count)
        self.arm.validate([0, -1.97, 1.64, 0, 0, 0, 0.1])
        for bad in (-1.9701, math.inf, math.nan):
            with self.assertRaises(ValueError):
                self.arm.validate([0, bad, 1, 0, 0, 0, 0.1])

    def test_signed_feedback(self):
        struct.pack_into("<hi", self.shadow.rows[2], 126, -10, -40)
        state = self.arm.inspect()
        self.assertAlmostEqual(state.effort[1], -26.9)
        self.assertAlmostEqual(state.velocity[1], -40 * 0.229 * math.tau / 60)
        self.assertAlmostEqual(state.position[1], -0.96, delta=RAD_PER_TICK)

    def test_gripper_does_not_extrapolate(self):
        source = self.cfg.arms["master_left"].gripper
        dest = self.cfg.arms["shadow_left"].gripper
        for q, expected in [(-0.11, dest[0]), (sum(source) / 2, sum(dest) / 2), (0.88, dest[1])]:
            self.assertAlmostEqual(map_gripper(q, source, dest), expected)

    def test_secondary_alignment_checked_before_motion(self):
        self.shadow.pose(3, -0.8)
        with self.assertRaisesRegex(RuntimeError, "secondary motor misaligned"):
            self.arm.enable()
        self.assertEqual(self.shadow.writes, [])

    def test_seed_checks_secondary_before_enabling_torque(self):
        self.shadow.ignore = 3
        with self.assertRaisesRegex(RuntimeError, "ID 3: goal"):
            self.arm.enable()
        self.assertEqual(self.shadow.writes, [(GOAL, bytes(PRIMARY))])

    def test_wrist_goal_tolerance_before_and_after_torque_on(self):
        for stage in ("goals", "torque"):
            for delta in (-3, -2, -1, 1, 2, 3):
                with self.subTest(stage=stage, delta=delta):
                    master = Motors(self.cfg, "master_left")
                    row = master.rows[7]
                    struct.pack_into("<i", row, 132, 2533)
                    bus = master.robot.bus
                    write = getattr(bus, stage)

                    def shifted_register(*args, write=write, row=row, delta=delta):
                        write(*args)
                        struct.pack_into("<i", row, GOAL, 2533 + delta)

                    with patch.object(bus, stage, shifted_register):
                        if abs(delta) <= 2:
                            master.robot.enable()
                            self.assertEqual(master.robot.goals[7], 2533)
                            self.assertEqual(row[TORQUE], 1)
                        else:
                            with self.assertRaisesRegex(RuntimeError, "ID 7: goal .*expected 2533"):
                                master.robot.enable()
                            self.assertEqual(row[TORQUE], int(stage == "torque"))

    def test_goal_tolerance_does_not_expand_motor_limits(self):
        row = self.shadow.rows[7]
        low = self.arm.config.min_ticks[6]
        struct.pack_into("<i", row, 132, low)
        self.arm.enable()
        struct.pack_into("<i", row, GOAL, low - 1)
        with self.assertRaisesRegex(RuntimeError, "ID 7: goal"):
            self.arm.read()

    def test_secondary_goal_readback_during_tracking(self):
        self.arm.enable()
        state = self.arm.read()
        self.arm.command(state.position, state, 0.02)
        for delta in (-2, 2, -3, 3):
            struct.pack_into("<i", self.shadow.rows[3], GOAL, self.arm.goals[2] + delta)
            if abs(delta) <= 2:
                self.arm.read()
            else:
                with self.assertRaisesRegex(RuntimeError, "ID 3: goal"):
                    self.arm.read()

    def test_fault_and_lost_reply_are_fatal(self):
        self.shadow.alert[8] = 0x80
        with self.assertRaisesRegex(OSError, "ID 8"):
            self.arm.read()
        self.shadow.drop = 8
        with self.assertRaisesRegex(OSError, "ID 8"):
            self.arm.read()

    def test_stale_state_and_out_of_bounds_commands_do_not_write(self):
        self.arm.enable()
        state = self.arm.read()
        before = self.shadow.writes.copy()
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            self.arm.command(state.position, replace(state, time_ns=0), 0.02)
        with self.assertRaisesRegex(ValueError, "gripper"):
            self.arm.command((*state.position[:6], 3.98), state, 0.02)
        self.assertEqual(self.shadow.writes, before)

    def test_teleop_both_and_failure_propagation(self):
        pairs = {
            s: (self.devices["master_" + s].robot, self.devices["shadow_" + s].robot) for s in SIDES
        }
        samples = {s: [] for s in SIDES}
        deadline = time.monotonic() + 3
        devices = self.devices

        class Operator:
            def poll(self):
                if time.monotonic() >= deadline:
                    raise AssertionError("No tracking commands")
                for side in SIDES:
                    master = devices["master_" + side]
                    if master.writes and not master.rows[9][TORQUE]:
                        master.pose(9, -0.02)
                        if not master.rows[1][TORQUE]:
                            master.pose(1, 0.12 if side == "left" else -0.12)
                            master.pose(9, 0.8)
                if min(len(v) for v in samples.values()) >= 12:
                    devices["shadow_right"].drop = 6

            def sample(self, side, sequence, sent, master_state, shadow_state):
                samples[side].append(sent)

        with self.assertRaisesRegex(OSError, "shadow_right.*ID 6"):
            run(pairs, self.cfg, Operator())
        for side in SIDES:
            expected = 0.12 if side == "left" else -0.12
            self.assertAlmostEqual(samples[side][-1][0], expected, delta=RAD_PER_TICK)
            self.assertTrue(all(0.046 <= q[6] <= 1.491 for q in samples[side]))
            self.assertTrue(all(r[TORQUE] for r in devices["shadow_" + side].rows.values()))
            self.assertFalse(any(r[TORQUE] for r in devices["master_" + side].rows.values()))

    def test_teleop_starts_without_keyboard_confirmation(self):
        with (
            patch("main.connect", self.connect),
            patch("builtins.input", side_effect=AssertionError("unexpected prompt")),
            patch("main.run") as run_teleop,
            redirect_stdout(StringIO()),
        ):
            main.main(["teleop", "left"])
        run_teleop.assert_called_once()
        self.assertEqual(list(run_teleop.call_args.args[0]), ["left"])

    def test_ros_startup_moves_arms_then_grippers(self):
        master = self.devices["master_left"]
        devices = (master, self.shadow)
        robots = tuple(device.robot for device in devices)
        targets = (
            (*self.cfg.start, sum(master.robot.config.gripper) / 2),
            (*self.cfg.start, self.arm.config.gripper[0]),
        )
        for device in devices:
            device.pose(7, 0.74)
            device.pose(9, 0.25)
            device.robot.enable()
            device.writes.clear()

        history = []

        def samples():
            while True:
                yield time.monotonic(), master.robot.read(), self.arm.read()
                history.append(tuple(robot.goals.copy() for robot in robots))

        stream = samples()
        move_to_start(robots, targets, stream, self.cfg.hz)
        next(stream)
        self.assertEqual(len(history), 75)
        for index, device in enumerate(devices):
            self.assertEqual(device.writes, [(GOAL, bytes(PRIMARY[:-1]))] * 50 + [(GOAL, b"\x09")] * 25)
            start = ticks(0.74)
            end = ticks(self.cfg.start[4])
            for step in range(50):
                self.assertAlmostEqual(
                    history[step][index][7], start + (end - start) * step / 49, delta=1
                )
                self.assertEqual(history[step][index][9], ticks(0.25))
            for step in range(25):
                self.assertEqual(history[50 + step][index][7], end)
                expected = ticks(0.25) + (ticks(targets[index][-1]) - ticks(0.25)) * step / 24
                self.assertAlmostEqual(history[50 + step][index][9], expected, delta=1)
            self.assertEqual(history[-1][index][9], ticks(targets[index][-1]))

    def test_command_step_and_goal_readback(self):
        self.arm.enable()
        state = self.arm.read()
        self.shadow.ignore = 1
        sent = self.arm.command([0.4, *state.position[1:]], state, 0.02)
        self.assertGreater(sent[0], 0)
        self.assertLessEqual(sent[0], math.pi * 0.02)
        with self.assertRaisesRegex(RuntimeError, "ID 1: goal"):
            self.arm.read()

    def test_startup_finishes_long_moves_without_exceeding_velocity_limit(self):
        master = self.devices["master_left"]
        for i in (4, 5):
            master.pose(i, master.robot.config.lower[2])
        master.robot.enable()
        self.arm.enable()
        target = (*self.cfg.start, sum(master.robot.config.gripper) / 2)
        elbow = [master.robot.goals[4]]

        def samples():
            while True:
                yield time.monotonic(), master.robot.read(), self.arm.read()
                elbow.append(master.robot.goals[4])

        move_to_start(
            (master.robot, self.arm),
            (target, (*self.cfg.start, self.arm.config.gripper[0])),
            samples(),
            self.cfg.hz,
        )
        self.assertEqual(elbow[-1], ticks(self.cfg.start[2]))
        self.assertGreater(len(elbow), 75)
        for before, after in pairwise(elbow):
            self.assertLessEqual(abs(after - before) * RAD_PER_TICK, math.pi / self.cfg.hz)

    def test_bad_gripper_settings_block_all_motion(self):
        self.shadow.rows[9][38] = 101
        with self.assertRaisesRegex(RuntimeError, "current"):
            run({"left": (self.devices["master_left"].robot, self.arm)}, self.cfg)
        self.assertFalse(any(d.writes for d in self.devices.values()))

    def test_rejected_torque_write(self):
        for row in self.shadow.rows.values():
            row[TORQUE] = 1
        self.shadow.ignore = 3
        with self.assertRaisesRegex(RuntimeError, "torque readback"):
            self.arm.release()

    def test_startup_timeout_never_releases_master(self):
        master = self.devices["master_left"]
        pair = {"left": (master.robot, self.arm)}
        with (
            patch("scripts.teleop.move_to_start"),
            patch("scripts.teleop.feedback", return_value=[(time.monotonic() + 5.5, None, None)]),
            self.assertRaisesRegex(RuntimeError, "did not settle"),
        ):
            run(pair, self.cfg)
        self.assertTrue(all(row[TORQUE] for row in master.rows.values()))

    def test_release_independent_of_start_and_gripper_calibration(self):
        import yaml

        data = yaml.safe_load(CONFIG_PATH.read_text())
        del data["start"], data["arms"]["master_left"]["gripper"]
        with (
            patch("src.config.yaml.safe_load", return_value=data),
            patch("main.connect", self.connect),
            patch("builtins.input", return_value="RELEASE"),
        ):
            main.main(["release", "left"])
        self.assertEqual(self.shadow.writes, [(TORQUE, bytes(range(1, 10)))])

    def test_release_refuses_unexpected_motor_models(self):
        self.shadow.rows[2][0] = 0
        with self.assertRaisesRegex(RuntimeError, "unexpected motor models"):
            self.arm.bus.release_all(self.arm.config.models)
        self.assertEqual(self.shadow.writes, [])
