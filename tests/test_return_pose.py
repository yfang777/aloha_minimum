"""Run the return CLI against in-memory Protocol 2.0 motors with a simulated clock."""

import json
import struct
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import main
from scripts import return_pose
from src.bus import GOAL, TORQUE
from src.config import IDS, JOINTS, PRIMARY, load_config, ticks
from src.robot import register
from tests.motors import Motors


class Clock:
    seconds = 0.0

    def monotonic(self):
        return self.seconds

    def sleep(self, delay):
        self.seconds += delay


class BundledPoseTests(unittest.TestCase):
    def test_local_pose_covers_all_configured_arms(self):
        root = Path(__file__).resolve().parents[1]
        self.assertTrue(return_pose.POSE_FILE.resolve().is_relative_to(root))
        arms = load_config().arms
        targets = return_pose.load_targets(list(arms.values()), return_pose.MIN_DURATION)
        self.assertEqual(targets.keys(), arms.keys())


class ReturnTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.devices = {name: Motors(cfg, name) for name in cfg.arms}
        self.clock = Clock()
        self.path = Path(self.enterContext(TemporaryDirectory())) / "pose.json"
        self.data = {
            "version": 1,
            "units": "radians",
            "joint_names": JOINTS[:6],
            "arms": {
                name.replace("shadow", "puppet"): [0.2 if arm.master else -0.1, *cfg.start[1:]]
                for name, arm in cfg.arms.items()
            },
        }
        self.path.write_text(json.dumps(self.data))
        self.enterContext(patch.object(return_pose, "POSE_FILE", self.path))
        self.enterContext(patch.object(return_pose, "time", self.clock))
        self.enterContext(patch("sys.stdin.isatty", return_value=True))
        self.enterContext(patch("termios.tcflush"))
        self.prompt = self.enterContext(patch("builtins.input", return_value="RELEASE"))
        self.connect = self.enterContext(patch("main.connect", side_effect=self.connection))
        self.out = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def connection(self, arm):
        return nullcontext(self.devices[arm.name].robot.bus)

    def test_preview_maps_shadow_and_checks_only_selected_pairs(self):
        main.main(["return", "right", "--dry-run"])
        self.assertIn("shadow_right -> (-0.1", self.out.getvalue())
        self.assertNotIn("master_left", self.out.getvalue())
        self.connect.assert_not_called()
        self.prompt.assert_not_called()

    def test_invalid_pose_or_duration_never_opens_a_port(self):
        for duration in ("nan", "inf", "4.99"):
            with self.assertRaises(ValueError):
                main.main(["return", "both", "--duration", duration])
        for invalid in (None, [0] * 5, [False] * 6, [float("nan")] * 6, [0, -2.5, 0, 0, 0, 0]):
            self.data["arms"]["puppet_right"] = invalid
            self.path.write_text(json.dumps(self.data))
            with self.assertRaisesRegex(ValueError, "shadow_right"):
                main.main(["return", "both"])
        self.connect.assert_not_called()

    def test_both_return_all_arms_without_moving_grippers_then_release(self):
        for device in self.devices.values():
            gripper = device.rows[9]
            gripper[TORQUE] = int(not device.robot.config.master)
            struct.pack_into("<i", gripper, GOAL, 2280)

        def confirmed(_):
            self.assertGreaterEqual(self.clock.seconds, 5.4 - 1e-6)
            for device in self.devices.values():
                master = device.robot.config.master
                self.assertEqual(register(device.rows[1], 132), ticks(0.2 if master else -0.1))
                self.assertTrue(all(device.rows[i][TORQUE] for i in IDS[:-1]))
                self.assertEqual(device.rows[9][TORQUE], int(not master))
                self.assertEqual(register(device.rows[9], GOAL), 2280)
            return "RELEASE"

        self.prompt.side_effect = confirmed
        main.main(["return", "both"])
        self.prompt.assert_called_once()
        for device in self.devices.values():
            goals = [ids for address, ids in device.writes if address == GOAL]
            self.assertEqual(goals, [bytes(PRIMARY[:-1])] * 251)
            self.assertEqual(device.writes[-1], (TORQUE, bytes(IDS)))
            self.assertTrue(all(row[TORQUE] == 0 for row in device.rows.values()))

    def test_quintic_timing_and_endpoints(self):
        a, b = (0.0,), (0.9,)
        self.assertEqual(return_pose.plan_duration({"a": a}, {"a": b}, 5), 16.875)
        self.assertEqual(return_pose.plan_duration({"a": a}, {"a": b}, 20), 20)
        self.assertEqual(return_pose.interpolate(a, b, 0), a)
        self.assertEqual(return_pose.interpolate(a, b, 0.5), (0.45,))
        self.assertEqual(return_pose.interpolate(a, b, 1), b)
        self.assertAlmostEqual(return_pose.interpolate(a, b, 0.25)[0], 0.0931640625)

    def test_last_arm_fault_blocks_all_writes(self):
        self.devices["shadow_right"].rows[9][70] = 32
        with self.assertRaisesRegex(RuntimeError, "hardware error"):
            main.main(["return", "both"])
        self.assertFalse(any(device.writes for device in self.devices.values()))

    def test_missed_secondary_seed_blocks_all_torque_writes(self):
        self.devices["shadow_right"].ignore = 3
        with self.assertRaisesRegex(RuntimeError, "ID 3: goal"):
            main.main(["return", "both"])
        for device in self.devices.values():
            self.assertEqual(device.writes, [(GOAL, bytes(PRIMARY[:-1]))])

    def test_return_accepts_reported_elbow_goal_and_both_five_tick_boundaries(self):
        master = self.devices["master_right"]
        for motor in (4, 5):
            struct.pack_into("<i", master.rows[motor], 132, 3043)
        bus = master.robot.bus
        write = bus.goals

        def shifted_goal(goals):
            write(goals)
            if not master.rows[5][TORQUE]:
                self.assertEqual(goals[4], 3043)
                actual = 3040
            else:
                actual = goals[4] + (5 if len(master.writes) % 2 else -5)
            struct.pack_into("<i", master.rows[5], GOAL, actual)

        with patch.object(bus, "goals", shifted_goal):
            main.main(["return", "right"])
        self.prompt.assert_called_once()
        self.assertFalse(any(row[TORQUE] for row in master.rows.values()))

    def test_return_rejects_six_tick_goal_mismatch_before_torque_on(self):
        master = self.devices["master_right"]
        master.ignore = 5
        for delta in (-6, 6):
            with self.subTest(delta=delta):
                expected = register(master.rows[4], 132)
                struct.pack_into("<i", master.rows[5], GOAL, expected + delta)
                with self.assertRaisesRegex(RuntimeError, "ID 5: goal .*±5 ticks"):
                    main.main(["return", "right"])
        self.prompt.assert_not_called()
        self.assertFalse(any(address == TORQUE for address, _ in master.writes))

    def test_interrupt_during_motion_does_not_release(self):
        def interrupt(delay):
            if self.clock.seconds > 0.2:
                raise KeyboardInterrupt
            self.clock.seconds += delay

        self.clock.sleep = interrupt
        with self.assertRaises(KeyboardInterrupt):
            main.main(["return", "left"])
        self.prompt.assert_not_called()
        self.assertTrue(self.devices["master_left"].rows[1][TORQUE])
        self.assertFalse(self.devices["shadow_right"].writes)

    def test_enter_keeps_holding(self):
        self.prompt.return_value = ""
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            main.main(["return", "left"])
        self.assertTrue(self.devices["shadow_left"].rows[1][TORQUE])

    def test_displacement_after_confirmation_blocks_torque_off(self):
        def moved(_):
            self.devices["shadow_right"].pose(1, -0.02)
            return "RELEASE"

        self.prompt.side_effect = moved
        with self.assertRaisesRegex(RuntimeError, "moved away"):
            main.main(["return", "right"])
        self.assertTrue(self.devices["master_right"].rows[1][TORQUE])
        self.assertTrue(self.devices["shadow_right"].rows[1][TORQUE])

    def test_torque_off_failure_does_not_skip_other_arms(self):
        def confirm(_):
            self.devices["master_left"].ignore = 7
            return "RELEASE"

        self.prompt.side_effect = confirm
        with self.assertRaisesRegex(RuntimeError, "torque readback failed"):
            main.main(["return", "left"])
        self.assertTrue(self.devices["master_left"].rows[7][TORQUE])
        self.assertFalse(any(row[TORQUE] for row in self.devices["shadow_left"].rows.values()))
