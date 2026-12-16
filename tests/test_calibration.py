"""Exercise calibration through the CLI, including real SDK packets on simulated ports."""

import json
import struct
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import main
from scripts.calibrate import propose, read_pose
from src.bus import HOMING_OFFSET, TORQUE
from src.config import CONFIG_PATH, PRIMARY, load_config
from src.robot import register
from tests.motors import Motors

# A RAM write to a primary also reaches its paired secondary.
PROFILE_WRITES = [(108, bytes(PRIMARY)), (112, bytes(PRIMARY))]


def position(device, motor):
    return register(device.rows[motor], 132, signed=True)


def offset(device, motor):
    return register(device.rows[motor], HOMING_OFFSET, signed=True)


def shift(device, motor, delta):
    struct.pack_into("<i", device.rows[motor], 132, position(device, motor) + delta)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.devices = {name: Motors(cfg, name) for name in cfg.arms}
        self.master = self.devices["master_left"]
        self.shadow = self.devices["shadow_left"]
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("main.ROOT", self.root))
        self.delay = self.enterContext(patch("scripts.calibrate.time.sleep"))
        self.connect = self.enterContext(patch("main.connect", side_effect=self.connection))
        self.enterContext(
            patch("builtins.input", side_effect=AssertionError("unexpected calibration prompt"))
        )
        self.output = self.enterContext(redirect_stdout(StringIO()))

    def connection(self, arm):
        return nullcontext(self.devices[arm.name].robot.bus)

    def assert_untouched(self):
        self.assertFalse(any(d.writes for d in self.devices.values()))
        self.assertFalse((self.root / "calibrations").exists())

    def test_side_required_and_conflicting_flags_rejected(self):
        for args in ([], ["both", "--apply", "--dry-run"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                main.main(["calibrate", *args])
        self.connect.assert_not_called()

    def test_right_side_only_and_legacy_apply_flag(self):
        right = self.devices["master_right"]
        shift(right, 5, -3)
        main.main(["calibrate", "right"])
        self.assertEqual(
            [c.args[0].name for c in self.connect.call_args_list], ["master_right", "shadow_right"]
        )
        self.assertEqual(offset(right, 5), -3)
        shift(right, 5, 1)
        main.main(["calibrate", "right", "--apply"])
        self.assertEqual(offset(right, 5), -2)

    def test_shadow_gripper_mode_preview_apply_and_repeat(self):
        row = self.shadow.rows[9]
        row[11] = 3
        struct.pack_into("<H", row, 84, 800)
        struct.pack_into("<II", row, 108, 300, 2000)
        struct.pack_into("<I", self.shadow.rows[2], 52, 841)
        with self.assertRaisesRegex(RuntimeError, "operating mode is 3, expected 5"):
            main.main(["status", "both"])
        main.main(["calibrate", "both", "--dry-run"])
        self.assertIn("shadow_left ID 9: EEPROM operating mode=3 -> 5", self.output.getvalue())
        self.assertIn("preserve gripper current goal/limit 100/100", self.output.getvalue())
        self.assert_untouched()

        main.main(["calibrate", "both"])
        self.assertEqual(row[11], 5)
        self.assertEqual((register(row, 102, 2), register(row, 38, 2)), (100, 100))
        writes = [(11, b"\x09")] + PROFILE_WRITES + [(52, b"\x02")]
        self.assertEqual(self.shadow.writes, writes)
        for device in self.devices.values():
            if device is not self.shadow:
                self.assertEqual(device.writes, PROFILE_WRITES)
            self.assertFalse(any(r[TORQUE] for r in device.rows.values()))
        (backup,) = (self.root / "calibrations").glob("*.json")
        saved = json.loads(backup.read_text())["shadow_left"]
        self.assertEqual(saved["original_modes"]["9"], 3)
        self.assertEqual(saved["proposed_modes"], {"9": 5})
        self.assertEqual(saved["poses"][0]["gripper_current"], [100, 100])
        self.assertEqual(saved["poses"][0]["mode_backup"]["9"]["position_p"], 800)
        self.assertEqual(saved["poses"][0]["profiles"]["profile_velocity"]["9"], 2000)
        main.main(["status", "both"])
        main.main(["calibrate", "both"])
        self.assertEqual(self.shadow.writes, writes + PROFILE_WRITES)

    def test_wrist_out_of_range_prevents_gripper_mode_and_other_writes(self):
        self.shadow.rows[9][11] = 3
        struct.pack_into("<i", self.shadow.rows[7], 132, 797)
        main.main(["calibrate", "both", "--dry-run"])
        self.assertIn(
            "Warning: shadow_left ID 7: position 797 outside [830, 3504]", self.output.getvalue()
        )
        self.assertIn("shadow_left ID 9: EEPROM operating mode=3 -> 5", self.output.getvalue())
        with self.assertRaisesRegex(RuntimeError, "shadow_left ID 7: position 797 outside"):
            main.main(["calibrate", "both"])
        self.assert_untouched()

    def test_position_mode_on_joints_and_master_gripper_uses_individual_ids(self):
        self.master.rows[2][11] = 5
        self.master.rows[3][11] = 4
        self.master.rows[9][11] = 1
        self.shadow.rows[1][11] = 5
        main.main(["calibrate", "left", "--role", "master"])
        self.assertEqual(
            self.master.writes, [(11, b"\x02"), (11, b"\x03"), (11, b"\x09")] + PROFILE_WRITES
        )
        self.assertTrue(all(row[11] == 3 for row in self.master.rows.values()))
        self.assertFalse(self.shadow.writes)
        main.main(["calibrate", "left", "--role", "shadow"])
        self.assertEqual(self.shadow.writes, [(11, b"\x01")] + PROFILE_WRITES)
        main.main(["status", "left"])

    def test_mode_switch_preserves_lower_gripper_current_and_nonzero_configured_profiles(self):
        row = self.shadow.rows[9]
        row[11] = 3
        row[102] = 60
        path = self.root / "config.yaml"
        path.write_text(
            CONFIG_PATH.read_text()
            .replace("profile_acceleration: 0", "profile_acceleration: 12")
            .replace("profile_velocity: 0", "profile_velocity: 44")
        )
        with patch("main.load_config", return_value=load_config(path)):
            main.main(["calibrate", "left", "--role", "shadow"])
        self.assertEqual(self.shadow.writes, [(11, b"\x09"), (102, b"\x09")] + PROFILE_WRITES)
        self.assertEqual(struct.unpack_from("<II", row, 108), (12, 44))
        self.assertEqual((register(row, 102, 2), register(row, 38, 2)), (60, 100))

    def test_gripper_current_and_mode_guards_before_any_write(self):
        self.shadow.rows[9][11] = 3
        row = self.devices["shadow_right"].rows[9]
        for goal, limit in ((0, 100), (90, 80), (80, 101), (-1, 100)):
            struct.pack_into("<h", row, 102, goal)
            struct.pack_into("<H", row, 38, limit)
            with self.subTest(goal=goal, limit=limit), self.assertRaisesRegex(RuntimeError, "current"):
                main.main(["calibrate", "both"])
        struct.pack_into("<h", row, 102, 100)
        self.shadow.rows[9][68] = 1
        with self.assertRaisesRegex(RuntimeError, "shadow_left ID 9: status return level"):
            main.main(["calibrate", "both"])
        self.shadow.rows[9][68] = 2
        self.master.rows[9][11] = 5  # XC430 does not support current control.
        with self.assertRaisesRegex(RuntimeError, "master_left ID 9: unsupported operating mode"):
            main.main(["calibrate", "both"])
        self.assert_untouched()

    def test_rejected_or_ignored_mode_write_stops_before_profiles(self):
        self.shadow.rows[9][11] = 3
        self.shadow.write_error[9] = 7
        with self.assertRaisesRegex(OSError, "shadow_left ID 9"):
            main.main(["calibrate", "both"])
        self.shadow.write_error.clear()
        self.shadow.ignore = 9
        with self.assertRaisesRegex(RuntimeError, "operating mode readback 3, expected 5"):
            main.main(["calibrate", "both"])
        self.assertEqual(self.shadow.writes, [(11, b"\x09")] * 2)
        self.assertFalse(self.master.writes)

    def test_interrupted_mode_write_restores_mode_current_and_profiles(self):
        row = self.shadow.rows[9]
        row[11] = 3
        row[102] = 50
        struct.pack_into("<II", row, 108, 45, 123)
        original = bytes(row)
        bus = self.shadow.robot.bus
        write = bus.write_operating_mode

        def interrupted(motor, mode):
            write(motor, mode)
            if mode == 5:
                raise KeyboardInterrupt

        with (
            patch.object(bus, "write_operating_mode", interrupted),
            self.assertRaises(KeyboardInterrupt),
        ):
            main.main(["calibrate", "left"])
        self.assertEqual(row, original)
        self.assertEqual([address for address, _ in self.shadow.writes], [11, 11, 102, 112, 108])
        self.assertFalse(self.master.writes)

    def test_later_failure_restores_modes_before_distinct_profiles(self):
        self.master.rows[2][11] = 4
        self.shadow.rows[9][11] = 3
        self.shadow.rows[9][102] = 45
        struct.pack_into("<II", self.master.rows[2], 108, 123, 456)
        struct.pack_into("<II", self.master.rows[3], 108, 42, 88)
        struct.pack_into("<II", self.shadow.rows[9], 108, 100, 200)
        struct.pack_into("<I", self.shadow.rows[2], 52, 841)
        self.shadow.write_error[2] = 7
        original = {d: {i: bytes(r) for i, r in d.rows.items()} for d in (self.master, self.shadow)}
        with self.assertRaisesRegex(OSError, "shadow_left ID 2"):
            main.main(["calibrate", "left"])
        for device, rows in original.items():
            self.assertEqual(device.rows, rows)
        self.assertIn("restored original operating mode 3", self.output.getvalue())

    def test_unexpected_current_after_mode_write_stops_and_rolls_back(self):
        self.shadow.rows[9][11] = 3
        bus = self.shadow.robot.bus
        write = bus.write_operating_mode

        def unexpected(motor, mode):
            write(motor, mode)
            if mode == 5:
                self.shadow.rows[9][102] = 0

        with (
            patch.object(bus, "write_operating_mode", unexpected),
            self.assertRaisesRegex(RuntimeError, "unexpected gripper current"),
        ):
            main.main(["calibrate", "left"])
        self.assertEqual(self.shadow.rows[9][11], 3)
        self.assertEqual(self.shadow.rows[9][102], 100)
        self.assertEqual(self.shadow.writes, [(11, b"\x09")] * 2)

    def test_mode_write_requires_torque_off_and_supported_mode(self):
        write = self.master.robot.bus.write_operating_mode
        for motor, mode in ((0, 3), (9, 5), (2, 2), (3, 256), (True, 3)):
            with self.subTest(motor=motor, mode=mode), self.assertRaises(ValueError):
                write(motor, mode)
        self.master.rows[7][TORQUE] = 1
        with self.assertRaisesRegex(RuntimeError, "torque must be off"):
            write(2, 3)
        self.assert_untouched()

    def test_reported_elbow_jitter_uses_the_median_throughout_calibration(self):
        # Primary position, median gap, low, high, last gap and stored secondary offset.
        readings = {
            "master_left": ((1419, 0, -1, 1, 0, -5), (2736, -1, -2, 0, -2, -6)),
            "shadow_left": ((774, 2, 1, 2, 2, -12), (3102, -2, -2, -1, -2, -7)),
            "master_right": ((1151, -2, -3, -2, -2, -7), (2909, 2, 1, 2, 2, 10)),
            "shadow_right": ((859, 1, 1, 2, 2, -6), (3083, 0, 0, 1, 0, -11)),
        }
        noise = {}
        for name, pairs in readings.items():
            rows = self.devices[name].rows
            for motor, (primary, gap, low, high, last, old) in zip((3, 5), pairs):
                struct.pack_into("<i", rows[motor - 1], 132, primary)
                struct.pack_into("<i", rows[motor], 132, primary - gap)
                struct.pack_into("<i", rows[motor], HOMING_OFFSET, old)
                noise[name, motor] = cycle([0, 0, gap - low, gap - high, gap - last])

        def jitter(robot, **kwargs):
            pose = read_pose(robot, **kwargs)
            for motor in (3, 5):
                pose.positions[motor] += next(noise[robot.name, motor])
            return pose

        with patch("scripts.calibrate.read_pose", side_effect=jitter) as snapshots:
            main.main(["calibrate", "both"])
        # Five samples, preflight and final check per arm, plus checks around every write.
        self.assertEqual(snapshots.call_count, 4 * 7 + (8 + 5) * 2)

        self.assertIn("Calibration complete", self.output.getvalue())
        self.assertEqual(self.master.writes, PROFILE_WRITES)
        self.assertEqual(sum(len(d.writes) for d in self.devices.values()), 8 + 5)

        self.assertEqual(
            {name: (offset(d, 3), offset(d, 5)) for name, d in self.devices.items()},
            {
                "master_left": (-5, -6),
                "shadow_left": (-10, -9),
                "master_right": (-5, 8),
                "shadow_right": (-5, -11),
            },
        )

    def test_shadow_shoulder_accepts_774_ticks(self):
        struct.pack_into("<i", self.shadow.rows[2], 132, 774)
        struct.pack_into("<i", self.shadow.rows[3], 132, 773)
        main.main(["calibrate", "both", "--dry-run"])
        self.assertNotIn("Warning", self.output.getvalue())
        self.assert_untouched()
        main.main(["calibrate", "both"])
        self.assertEqual(self.shadow.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x03")])
        self.assertEqual(position(self.shadow, 3), 774)

    def test_vendor_limits_preview_apply_verify_and_repeat(self):
        for i in (2, 3):
            struct.pack_into("<I", self.shadow.rows[i], 52, 841)
            struct.pack_into("<i", self.shadow.rows[i], 132, 774)
        for i in (4, 5):
            struct.pack_into("<I", self.shadow.rows[i], 48, 3094)
        shift(self.shadow, 3, 2)
        with self.assertRaisesRegex(RuntimeError, "lower limit is 841, expected 763"):
            main.main(["status", "left"])
        with self.assertRaisesRegex(RuntimeError, "upper limit is 3094, expected 3117"):
            main.main(["teleop", "left"])
        main.main(["calibrate", "both", "--dry-run"])
        self.assertIn("shadow_left ID 2: EEPROM min_ticks=841 -> 763", self.output.getvalue())
        self.assertIn("shadow_left ID 5: EEPROM max_ticks=3094 -> 3117", self.output.getvalue())
        self.assert_untouched()

        main.main(["calibrate", "both"])
        writes = PROFILE_WRITES + [
            (52, b"\x02"),
            (52, b"\x03"),
            (48, b"\x04"),
            (48, b"\x05"),
            (20, b"\x03"),
        ]
        self.assertEqual(self.shadow.writes, writes)
        self.assertEqual(position(self.shadow, 3), 774)
        for device in self.devices.values():
            if device is not self.shadow:
                self.assertEqual(device.writes, PROFILE_WRITES)
            self.assertTrue(all(row[TORQUE] == 0 for row in device.rows.values()))
        (backup,) = (self.root / "calibrations").glob("*.json")
        data = json.loads(backup.read_text())["shadow_left"]
        self.assertEqual(data["original_limits"]["min_ticks"]["2"], 841)
        self.assertEqual(data["original_limits"]["max_ticks"]["5"], 3094)
        self.assertEqual(data["proposed_limits"]["min_ticks"], {"2": 763, "3": 763})
        self.assertEqual(data["proposed_limits"]["max_ticks"], {"4": 3117, "5": 3117})
        main.main(["status", "both"])
        main.main(["calibrate", "both"])
        self.assertEqual(self.shadow.writes, writes + PROFILE_WRITES)

    def test_profiles_from_yaml_apply_to_all_ids_and_status(self):
        path = self.root / "config.yaml"
        path.write_text(
            CONFIG_PATH.read_text()
            .replace("profile_acceleration: 0", "profile_acceleration: 18")
            .replace("profile_velocity: 0", "profile_velocity: 70")
        )
        with patch("main.load_config", return_value=load_config(path)):
            with self.assertRaisesRegex(RuntimeError, "profile acceleration is 0, expected 18"):
                main.main(["status", "both"])
            main.main(["calibrate", "both"])
            main.main(["status", "both"])
        for device in self.devices.values():
            self.assertEqual(device.writes, PROFILE_WRITES)
            for row in device.rows.values():
                self.assertEqual(struct.unpack_from("<II", row, 108), (18, 70))
                self.assertEqual(register(row, 44), 131)

    def test_invalid_profile_configuration_and_legacy_defaults(self):
        path = self.root / "config.yaml"
        for field, value in (
            ("profile_velocity", "true"),
            ("profile_velocity", "32768"),
            ("profile_acceleration", "-1"),
            ("profile_acceleration", "0.5"),
        ):
            path.write_text(CONFIG_PATH.read_text().replace(f"{field}: 0", f"{field}: {value}"))
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                load_config(path)
        legacy = load_config(CONFIG_PATH.with_name("config_v0.yaml"))
        for arm in legacy.arms.values():
            self.assertEqual((arm.profile_acceleration, arm.profile_velocity), (0, 0))
        self.assert_untouched()

    def test_limit_change_on_unpaired_motor_requires_ack_and_valid_position(self):
        row = self.devices["shadow_right"].rows[7]
        struct.pack_into("<I", row, 52, 780)
        row[68] = 1
        with self.assertRaisesRegex(RuntimeError, "ID 7: status return level"):
            main.main(["calibrate", "both"])
        row[68] = 2
        struct.pack_into("<i", row, 132, 829)
        with self.assertRaisesRegex(RuntimeError, "ID 7: position 829 outside"):
            main.main(["calibrate", "both"])
        self.assert_untouched()

    def test_projected_offset_outside_new_limit_stops_before_profiles(self):
        for i, ticks in ((2, 763), (3, 765)):
            struct.pack_into("<i", self.shadow.rows[i], 132, ticks)

        # Most samples need a two-tick correction, but one would fall below 763.
        def jitter(_):
            if self.delay.call_count == 1:
                shift(self.shadow, 3, -1)
            if self.delay.call_count == 2:
                shift(self.shadow, 3, 1)

        self.delay.side_effect = jitter
        with self.assertRaisesRegex(RuntimeError, "ID 3: projected position 762 outside"):
            main.main(["calibrate", "left", "--role", "shadow"])
        self.assert_untouched()

    def test_ignored_secondary_limit_restores_primary_and_profiles(self):
        for i in (2, 3):
            struct.pack_into("<I", self.shadow.rows[i], 52, 841)
        struct.pack_into("<II", self.master.rows[9], 108, 35, 17)
        self.shadow.ignore = 3
        with self.assertRaisesRegex(RuntimeError, "ID 3: min_ticks readback 841, expected 763"):
            main.main(["calibrate", "left"])
        self.assertEqual(
            self.shadow.writes, PROFILE_WRITES + [(52, b"\x02"), (52, b"\x03"), (52, b"\x02")]
        )
        self.assertEqual(register(self.shadow.rows[2], 52), 841)
        self.assertEqual(struct.unpack_from("<II", self.master.rows[9], 108), (35, 17))
        self.assertNotIn("Calibration complete", self.output.getvalue())

    def test_failed_offset_restores_limits_and_distinct_paired_profiles(self):
        for i in (2, 3):
            struct.pack_into("<I", self.shadow.rows[i], 52, 841)
            struct.pack_into("<II", self.shadow.rows[i], 108, 20 + i, 100 + i)
        struct.pack_into("<I", self.shadow.rows[4], 48, 3094)
        shift(self.master, 3, 2)
        shift(self.shadow, 5, 3)
        original = {d: {i: bytes(row) for i, row in d.rows.items()} for d in (self.master, self.shadow)}
        self.shadow.write_error[5] = 7
        with self.assertRaisesRegex(OSError, "shadow_left ID 5"):
            main.main(["calibrate", "left"])
        for device, rows in original.items():
            self.assertEqual(device.rows, rows)
        self.assertIn("restored original min_ticks 841", self.output.getvalue())
        self.assertIn("restored original max_ticks 3094", self.output.getvalue())

    def test_final_check_catches_drift_on_earlier_arm_and_rolls_back(self):
        # The master's limit changes after verification while the shadow is being calibrated.
        row = self.master.rows[2]
        struct.pack_into("<I", row, 52, 800)
        shift(self.shadow, 3, 2)
        bus = self.shadow.robot.bus
        write = bus.write_homing_offset

        def drift(motor, new):
            write(motor, new)
            if new:
                struct.pack_into("<I", row, 52, 800)

        with (
            patch.object(bus, "write_homing_offset", drift),
            self.assertRaisesRegex(
                RuntimeError, "master_left ID 2: min_ticks readback 800, expected 819"
            ),
        ):
            main.main(["calibrate", "left"])
        self.assertEqual(self.master.writes, PROFILE_WRITES + [(52, b"\x02")])
        self.assertEqual(offset(self.shadow, 3), 0)
        self.assertNotIn("Calibration complete", self.output.getvalue())

    def test_interrupted_limit_write_restores_disjoint_range_in_valid_order(self):
        row = self.shadow.rows[2]
        struct.pack_into("<II", row, 48, 700, 400)
        bus = self.shadow.robot.bus
        write = bus.write_position_limit

        def interrupt(*args):
            write(*args)
            if args == (2, "min_ticks", 763):
                raise KeyboardInterrupt

        with patch.object(bus, "write_position_limit", interrupt), self.assertRaises(KeyboardInterrupt):
            main.main(["calibrate", "left", "--role", "shadow"])
        self.assertEqual(struct.unpack_from("<II", row, 48), (700, 400))
        self.assertEqual([address for address, _ in self.shadow.writes], [108, 112, 48, 52, 52, 48])

    def test_limit_readback_detects_unexpected_changes_and_avoids_blind_restore(self):
        row = self.shadow.rows[2]
        struct.pack_into("<I", row, 52, 841)
        bus = self.shadow.robot.bus
        write = bus.write_position_limit

        def unexpected(*args):
            write(*args)
            struct.pack_into("<I", row, 52, 810)

        with (
            patch.object(bus, "write_position_limit", unexpected),
            self.assertRaisesRegex(RuntimeError, "min_ticks readback 810, expected 763"),
        ):
            main.main(["calibrate", "left", "--role", "shadow"])
        self.assertEqual(self.shadow.writes, PROFILE_WRITES + [(52, b"\x02")])
        self.assertIn("could not verify restoration of min_ticks", self.output.getvalue())

    def test_bus_rejects_invalid_limit_or_torque_on(self):
        write = self.shadow.robot.bus.write_position_limit
        for args in (
            (10, "max_ticks", 3000),
            (2, "unexpected", 10),
            (2, "min_ticks", -1),
            (2, "max_ticks", 4096),
            (2, "min_ticks", True),
            (2, "max_ticks", 763),
            (2, "min_ticks", 2900),
            (True, "max_ticks", 4000),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                write(*args)
        self.shadow.rows[8][TORQUE] = 1
        with self.assertRaisesRegex(RuntimeError, "torque must be off"):
            write(2, "min_ticks", 763)
        self.assert_untouched()

    def test_calibration_accepts_both_position_endpoints(self):
        for ticks in (763, 2867):
            for i in (2, 3):
                struct.pack_into("<i", self.shadow.rows[i], 132, ticks)
            main.main(["calibrate", "left", "--role", "shadow"])
        self.assertEqual(self.shadow.writes, PROFILE_WRITES * 2)

    def test_calibration_refuses_one_tick_below_minimum(self):
        for i in (2, 3):
            struct.pack_into("<i", self.shadow.rows[i], 132, 762)
        with self.assertRaisesRegex(RuntimeError, r"ID 2: position 762 outside \[763, 2867\]"):
            main.main(["calibrate", "left"])
        self.assert_untouched()

    def test_live_preview_is_read_only_even_outside_limit(self):
        struct.pack_into("<i", self.master.rows[4], 132, 3093)
        struct.pack_into("<i", self.master.rows[5], 132, 3095)
        struct.pack_into("<i", self.master.rows[5], HOMING_OFFSET, -6)
        struct.pack_into("<II", self.devices["shadow_right"].rows[1], 108, 300, 2000)
        main.main(["calibrate", "both", "--dry-run"])
        self.assertIn("Warning", self.output.getvalue())
        self.assertIn("ID 5 offset=-6 -> -4", self.output.getvalue())
        self.assertIn("shadow_right ID 1: profile_velocity=2000 -> 0", self.output.getvalue())
        self.assertIn("shadow_right ID 1: profile_acceleration=300 -> 0", self.output.getvalue())
        self.assertEqual(self.connect.call_count, 4)
        with self.assertRaisesRegex(RuntimeError, r"ID 5: position 3095 outside \[648, 3094\]"):
            main.main(["calibrate", "left"])
        self.assert_untouched()

    def test_shadow_right_profiles_fixed_without_offset_changes(self):
        right = self.devices["shadow_right"]
        for i in range(1, 9):
            struct.pack_into("<II", right.rows[i], 108, 300, 2000)
        with self.assertRaisesRegex(RuntimeError, "profile velocity is 2000"):
            main.main(["status", "both"])
        self.assert_untouched()

        main.main(["calibrate", "both"])
        for device in self.devices.values():
            self.assertEqual(device.writes, PROFILE_WRITES)

        self.assertTrue(all(row[108:116] == bytes(8) for row in right.rows.values()))
        self.assertIn(
            "shadow_right IDs 1,2,3,4,5,6,7,8: profile_velocity=2000 -> 0", self.output.getvalue()
        )
        self.assertIn("verified profile_velocity=0", self.output.getvalue())
        self.assertIn("verified profile_acceleration=0", self.output.getvalue())
        main.main(["status", "both"])
        (backup,) = (self.root / "calibrations").glob("*.json")
        data = json.loads(backup.read_text())["shadow_right"]
        self.assertEqual(data["proposed_offsets"], {})
        self.assertEqual(data["poses"][0]["profiles"]["profile_velocity"]["3"], 2000)
        self.assertEqual(data["poses"][0]["profiles"]["profile_acceleration"]["5"], 300)
        self.assertEqual(data["proposed_profiles"]["profile_velocity"]["3"], 0)
        main.main(["calibrate", "both"])
        for device in self.devices.values():
            self.assertEqual(device.writes, PROFILE_WRITES * 2)

    def test_selected_master_secondary_and_gripper_profiles(self):
        struct.pack_into("<I", self.master.rows[3], 108, 300)
        struct.pack_into("<I", self.master.rows[9], 112, 2000)
        struct.pack_into("<I", self.shadow.rows[9], 112, 2000)
        shift(self.master, 5, 1)
        main.main(["calibrate", "left", "--role", "master"])
        self.assertEqual(self.master.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x05")])
        self.master.robot.inspect()
        self.assertFalse(self.shadow.writes)
        self.assertEqual(register(self.shadow.rows[9], 112), 2000)

    def test_partial_profile_write_restores_both_profiles_before_any_eeprom_write(self):
        shift(self.master, 5, 2)
        for i in (2, 3, 4):
            struct.pack_into("<II", self.shadow.rows[i], 108, 300, 2000 + i)
        struct.pack_into("<I", self.shadow.rows[8], 112, 300)
        original = {i: bytes(row) for i, row in self.shadow.rows.items()}
        self.shadow.ignore = 8
        with self.assertRaisesRegex(RuntimeError, "shadow_left ID 8: profile_velocity readback"):
            main.main(["calibrate", "left"])
        self.assertEqual(self.shadow.rows, original)
        self.assertEqual(offset(self.master, 5), 0)
        self.assertEqual(self.master.writes, PROFILE_WRITES)
        self.assertIn("restored original profile_acceleration", self.output.getvalue())
        self.assertIn("restored original profile_velocity", self.output.getvalue())
        self.assertNotIn("Calibration complete", self.output.getvalue())

    def test_ignored_secondary_profile_write_is_detected(self):
        for i in (2, 3):
            struct.pack_into("<I", self.master.rows[i], 112, 2000)
        self.master.ignore = 3
        with self.assertRaisesRegex(RuntimeError, "ID 3: profile_velocity readback"):
            main.main(["calibrate", "left"])
        self.assertEqual(register(self.master.rows[2], 112), 2000)
        self.assertEqual(register(self.master.rows[3], 112), 2000)

    def test_profile_guard_checks_torque_again_before_writing(self):
        struct.pack_into("<I", self.master.rows[1], 112, 2000)
        bus = self.master.robot.bus
        write = bus.write_profile

        def enable_before_write(*args, **kwargs):
            self.master.rows[9][TORQUE] = 1
            write(*args, **kwargs)

        with (
            patch.object(bus, "write_profile", enable_before_write),
            self.assertRaisesRegex(RuntimeError, "torque must be off"),
        ):
            main.main(["calibrate", "left", "--role", "master"])
        self.assertFalse(self.master.writes)

    def test_both_drive_directions_and_signed_backup(self):
        for device in (self.master, self.shadow):
            struct.pack_into("<i", device.rows[3], HOMING_OFFSET, -5)
            shift(device, 3, 3)
            shift(device, 5, -4)
        main.main(["calibrate", "left"])
        (backup,) = (self.root / "calibrations").glob("*.json")
        data = json.loads(backup.read_text())
        self.assertEqual(data["master_left"]["original_offsets"]["3"], -5)
        self.assertEqual(data["shadow_left"]["proposed_offsets"]["3"], -8)
        self.assertEqual(data["master_left"]["serial"], self.master.robot.config.serial)
        self.assertEqual(len(data["master_left"]["poses"]), 1)
        self.assertEqual(len(data["master_left"]["samples"]), 5)
        for device, expected in ((self.master, (-2, -4)), (self.shadow, (-8, 4))):
            self.assertEqual((offset(device, 3), offset(device, 5)), expected)
            self.assertEqual(position(device, 2), position(device, 3))
            self.assertEqual(position(device, 4), position(device, 5))
            self.assertEqual(
                device.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x03"), (HOMING_OFFSET, b"\x05")]
            )
            device.robot.inspect()

    def test_master_only_and_unchanged_shoulder(self):
        shift(self.master, 5, 1)
        main.main(["calibrate", "left", "--role", "master"])
        self.connect.assert_called_once()
        self.assertEqual(self.master.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x05")])
        self.assertEqual(offset(self.master, 5), 1)
        main.main(["calibrate", "left", "--role", "master"])
        self.assertEqual(
            self.master.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x05")] + PROFILE_WRITES
        )

    def test_position_variation_around_zero_is_not_calibrated(self):
        shift(self.master, 5, 1)

        def noise(_):
            if self.delay.call_count == 2:
                shift(self.master, 5, -1)
            if self.delay.call_count == 3:
                shift(self.master, 5, 1)

        self.delay.side_effect = noise
        main.main(["calibrate", "left", "--role", "master"])
        self.assertIn("ID 5 offset=0 -> 0", self.output.getvalue())
        self.assertEqual(self.master.writes, PROFILE_WRITES)

    def test_preview_uses_five_paired_differences(self):
        # The median of the paired differences is 2. Subtracting the two medians gives 1.
        shift(self.master, 5, -2)

        def noise(_):
            if self.delay.call_count == 2:
                shift(self.master, 4, 1)
                shift(self.master, 5, 1)
            if self.delay.call_count == 4:
                shift(self.master, 4, -1)

        self.delay.side_effect = noise
        bus = self.master.robot.bus
        with patch.object(bus, "read", wraps=bus.read) as read:
            main.main(["calibrate", "left", "--role", "master", "--dry-run"])
        self.assertEqual(read.call_count, 5)
        self.assertIn("median difference=2", self.output.getvalue())
        self.assertIn("ID 5 offset=0 -> -2", self.output.getvalue())
        self.assert_untouched()

    def test_two_tick_span_with_median_at_endpoint_is_accepted(self):
        # [-2, -2, -2, -2, 0] previously failed the per-reading median check.
        shift(self.master, 5, 2)
        shift(self.master, 3, 3)

        def noise(_):
            if self.delay.call_count == 4:
                shift(self.master, 5, -2)

        self.delay.side_effect = noise
        main.main(["calibrate", "left", "--role", "master"])
        self.assertIn("median difference=-2  range=[-2, 0]", self.output.getvalue())
        self.assertEqual(offset(self.master, 3), 3)
        self.assertEqual(offset(self.master, 5), 0)
        self.assertEqual(self.master.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x03")])

    def test_five_readings_must_agree_on_direction(self):
        shift(self.master, 5, 1)

        def noise(_):
            if self.delay.call_count == 4:
                shift(self.master, 5, -2)

        self.delay.side_effect = noise
        main.main(["calibrate", "left", "--role", "master"])
        self.assertIn("range=[-1, 1]", self.output.getvalue())
        self.assertEqual(self.master.writes, PROFILE_WRITES)

    def test_invalid_last_arm_blocks_all_writes(self):
        shift(self.master, 5, -4)
        row = self.devices["shadow_right"].rows[5]
        for address in (0, 7, 10, 11, 12, 44, 50, 54, TORQUE, 68, 70, 122):
            with self.subTest(register=address):
                row[address] ^= 1
                with self.assertRaisesRegex(RuntimeError, "shadow_right ID 5"):
                    main.main(["calibrate", "both"])
                row[address] ^= 1
                self.assert_untouched()

    def test_correction_guards(self):
        shift(self.master, 5, 3)
        struct.pack_into("<i", self.master.rows[5], HOMING_OFFSET, 1024)
        with self.assertRaisesRegex(RuntimeError, "single-turn"):
            main.main(["calibrate", "left"])
        shift(self.master, 5, 40)
        with self.assertRaisesRegex(RuntimeError, "excessive"):
            main.main(["calibrate", "left"])
        self.assert_untouched()

    def test_inconsistent_pair_readings_abort(self):
        def inconsistent(_):
            if self.delay.call_count == 2:
                shift(self.master, 2, 2)
                shift(self.master, 3, -1)

        self.delay.side_effect = inconsistent
        with self.assertRaisesRegex(
            RuntimeError, r"IDs 2/3: differences \[0, 3\] span more than 2 ticks"
        ):
            main.main(["calibrate", "left"])
        self.assert_untouched()

    def test_movement_within_sample_aborts(self):
        self.delay.side_effect = lambda _: shift(self.master, 3, 1)
        with self.assertRaisesRegex(RuntimeError, "unstable"):
            main.main(["calibrate", "left"])
        self.assert_untouched()

    def test_right_shoulder_aligned_before_write_keeps_offset_and_applies_profiles(self):
        right = self.devices["shadow_right"]
        shift(self.master, 3, 1)
        struct.pack_into("<i", right.rows[3], HOMING_OFFSET, -6)
        for i in range(1, 9):
            struct.pack_into("<II", right.rows[i], 108, 300, 2000)
        # Recorded initial differences [1, 1, 1, 2, 2], then equality at the pre-write check.
        pairs = iter([(858, 857), (858, 857), (859, 858), (859, 857), (859, 857)])

        def shoulder_reading(robot, **kwargs):
            if robot.name == "shadow_right":
                for i, value in enumerate(next(pairs, (858, 858)), start=2):
                    struct.pack_into("<i", right.rows[i], 132, value)
            return read_pose(robot, **kwargs)

        with patch("scripts.calibrate.read_pose", side_effect=shoulder_reading):
            main.main(["calibrate", "both"])
        self.assertIn("shadow_right ID 3: already aligned, keeping offset -6", self.output.getvalue())
        self.assertEqual(offset(right, 3), -6)
        self.assertEqual(right.writes, PROFILE_WRITES)
        self.assertEqual(self.master.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x03")])
        main.main(["status", "both"])

    def test_changes_before_writing_still_abort(self):
        for delta, error in (
            (5, "unstable position"),
            (2, "alignment changed"),
            (-2, "reversed"),
        ):
            with self.subTest(delta=delta):
                shift(self.master, 3, 1)

                def moved(robot, samples, delta=delta):
                    changes = propose(robot, samples)
                    shift(self.master, 3, delta)
                    return changes

                with (
                    patch("scripts.calibrate.ALIGNMENT_TICKS", 1),
                    patch("scripts.calibrate.propose", side_effect=moved),
                    self.assertRaisesRegex(RuntimeError, error),
                ):
                    main.main(["calibrate", "left", "--role", "master"])
                self.assertFalse(self.master.writes)
                shift(self.master, 3, -delta - 1)

    def test_backup_required_before_first_write(self):
        shift(self.master, 5, 4)
        with (
            patch("scripts.calibrate.os.fsync", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            main.main(["calibrate", "left"])
        self.assertFalse(self.master.writes)

    def test_rejected_second_write_restores_first(self):
        shift(self.master, 3, 3)
        shift(self.master, 5, 3)
        self.master.write_error[5] = 7
        with self.assertRaisesRegex(OSError, "ID 5"):
            main.main(["calibrate", "left"])
        self.assertEqual(offset(self.master, 3), 0)
        self.assertEqual(offset(self.master, 5), 0)
        self.assertEqual([address for address, _ in self.master.writes], [108, 112, 20, 20, 20])
        self.assertIn("restored original offset", self.output.getvalue())
        self.assertEqual(self.shadow.writes, PROFILE_WRITES)

    def test_rejected_readback_and_unexpected_encoder_response(self):
        shift(self.master, 3, 4)
        self.master.ignore = 3
        with self.assertRaisesRegex(RuntimeError, "offset readback"):
            main.main(["calibrate", "left"])
        self.master.ignore = None
        write = self.master.robot.bus.write_homing_offset

        def unexpected_response(motor, new):
            write(motor, new)
            if new:
                shift(self.master, motor, 4)

        with (
            patch.object(self.master.robot.bus, "write_homing_offset", unexpected_response),
            self.assertRaisesRegex(RuntimeError, "unstable position"),
        ):
            main.main(["calibrate", "left"])
        self.assertEqual(offset(self.master, 3), 0)

    def test_interrupted_write_checks_before_restoring(self):
        shift(self.master, 3, 4)
        write = self.master.robot.bus.write_homing_offset

        def interrupted(motor, new):
            write(motor, new)
            if new:
                raise KeyboardInterrupt

        with (
            patch.object(self.master.robot.bus, "write_homing_offset", interrupted),
            self.assertRaises(KeyboardInterrupt),
        ):
            main.main(["calibrate", "left"])
        self.assertEqual(offset(self.master, 3), 0)
        self.assertEqual(self.master.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x03")] * 2)

    def calibrate_with_two_tick_residual(self):
        shift(self.master, 3, 3)
        write = self.master.robot.bus.write_homing_offset

        def misaligned(motor, new):
            write(motor, new)
            if new:
                shift(self.master, motor, 2)

        with patch.object(self.master.robot.bus, "write_homing_offset", misaligned):
            main.main(["calibrate", "left", "--role", "master"])

    def test_two_tick_residual_at_alignment_limit(self):
        self.calibrate_with_two_tick_residual()
        self.assertEqual(offset(self.master, 3), 3)
        self.assertIn("verified offset 3, difference -2 ticks", self.output.getvalue())

    def test_correct_eeprom_value_but_bad_alignment_restores_original_offset(self):
        with (
            patch("scripts.calibrate.ALIGNMENT_TICKS", 1),
            self.assertRaisesRegex(RuntimeError, "residual difference -2 ticks"),
        ):
            self.calibrate_with_two_tick_residual()
        self.assertEqual(offset(self.master, 3), 0)
        self.assertEqual(self.master.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x03")] * 2)

    def test_lost_bus_after_write_leaves_backup_without_blind_retry(self):
        shift(self.master, 3, 3)
        write = self.master.robot.bus.write_homing_offset

        def disconnect(motor, new):
            write(motor, new)
            self.master.drop = motor

        with (
            patch.object(self.master.robot.bus, "write_homing_offset", disconnect),
            self.assertRaisesRegex(OSError, "ID 3"),
        ):
            main.main(["calibrate", "left"])
        self.assertIn("could not verify restoration", self.output.getvalue())
        self.assertTrue(list((self.root / "calibrations").glob("*.json")))
        self.assertEqual(self.master.writes, PROFILE_WRITES + [(HOMING_OFFSET, b"\x03")])

    def test_bus_refuses_primary_invalid_offset_or_torque_on(self):
        write = self.master.robot.bus.write_homing_offset
        for motor, value in ((2, 0), (4, 0), (3, 1025), (5, -1025)):
            with self.assertRaises(ValueError):
                write(motor, value)
        self.master.rows[8][TORQUE] = 1
        with self.assertRaisesRegex(RuntimeError, "torque"):
            write(3, 1)
        self.assert_untouched()
