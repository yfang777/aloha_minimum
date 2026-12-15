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
from src.config import load_config
from src.robot import register
from tests.motors import Motors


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
        # Five readings per arm, then one check before and one after each write.
        self.assertEqual(snapshots.call_count, 4 * 5 + 5 * 2)
        self.assertIn("Calibration complete", self.output.getvalue())
        self.assertFalse(self.master.writes)
        self.assertEqual(sum(len(d.writes) for d in self.devices.values()), 5)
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
        self.assertEqual(self.shadow.writes, [(HOMING_OFFSET, b"\x03")])
        self.assertEqual(position(self.shadow, 3), 774)

    def test_calibration_accepts_both_position_endpoints(self):
        for ticks in (763, 2867):
            for i in (2, 3):
                struct.pack_into("<i", self.shadow.rows[i], 132, ticks)
            main.main(["calibrate", "left", "--role", "shadow"])
        self.assert_untouched()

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
        # The primary IDs also address their paired motors for RAM writes.
        ids = bytes([1, 2, 4, 6, 7, 8])
        self.assertEqual(right.writes, [(112, ids), (108, ids)])
        self.assertFalse(any(d.writes for d in self.devices.values() if d is not right))
        self.assertTrue(all(row[108:116] == bytes(8) for row in right.rows.values()))
        self.assertIn(
            "shadow_right IDs 1,2,3,4,5,6,7,8: profile_velocity=2000 -> 0", self.output.getvalue()
        )
        self.assertIn("verified profile_velocity=0", self.output.getvalue())
        self.assertIn("verified profile_acceleration=0", self.output.getvalue())
        main.main(["status", "both"])
        main.main(["calibrate", "both"])
        self.assertEqual(len(right.writes), 2)
        (backup,) = (self.root / "calibrations").glob("*.json")
        data = json.loads(backup.read_text())["shadow_right"]
        self.assertEqual(data["proposed_offsets"], {})
        self.assertEqual(data["poses"][0]["profiles"]["profile_velocity"]["3"], 2000)
        self.assertEqual(data["poses"][0]["profiles"]["profile_acceleration"]["5"], 300)
        self.assertEqual(data["proposed_profiles"]["profile_velocity"]["3"], 0)

    def test_selected_master_secondary_and_gripper_profiles(self):
        struct.pack_into("<I", self.master.rows[3], 108, 300)
        struct.pack_into("<I", self.master.rows[9], 112, 2000)
        struct.pack_into("<I", self.shadow.rows[9], 112, 2000)
        shift(self.master, 5, 1)
        main.main(["calibrate", "left", "--role", "master"])
        self.assertEqual(self.master.writes, [(HOMING_OFFSET, b"\x05"), (112, b"\x09"), (108, b"\x03")])
        self.master.robot.inspect()
        self.assertFalse(self.shadow.writes)
        self.assertEqual(register(self.shadow.rows[9], 112), 2000)

    def test_partial_profile_write_restores_both_profiles_and_offsets(self):
        shift(self.master, 5, 2)
        for i in (2, 3, 4):
            struct.pack_into("<II", self.shadow.rows[i], 108, 300, 2000 + i)
        struct.pack_into("<I", self.shadow.rows[8], 108, 300)
        original = {i: bytes(row) for i, row in self.shadow.rows.items()}
        self.shadow.ignore = 8
        with self.assertRaisesRegex(RuntimeError, "shadow_left ID 8: profile_acceleration readback"):
            main.main(["calibrate", "left"])
        self.assertEqual(self.shadow.rows, original)
        self.assertEqual(offset(self.master, 5), 0)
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

        def enable_before_write(*args):
            self.master.rows[9][TORQUE] = 1
            write(*args)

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
            self.assertEqual(device.writes, [(HOMING_OFFSET, b"\x03"), (HOMING_OFFSET, b"\x05")])
            device.robot.inspect()

    def test_master_only_and_unchanged_shoulder(self):
        shift(self.master, 5, 1)
        main.main(["calibrate", "left", "--role", "master"])
        self.connect.assert_called_once()
        self.assertEqual(self.master.writes, [(HOMING_OFFSET, b"\x05")])
        self.assertEqual(offset(self.master, 5), 1)
        main.main(["calibrate", "left", "--role", "master"])
        self.assertEqual(len(self.master.writes), 1)

    def test_position_variation_around_zero_is_not_calibrated(self):
        shift(self.master, 5, 1)

        def noise(_):
            if self.delay.call_count == 2:
                shift(self.master, 5, -1)
            if self.delay.call_count == 3:
                shift(self.master, 5, 1)

        self.delay.side_effect = noise
        main.main(["calibrate", "left", "--role", "master"])
        self.assertIn("No consistent correction", self.output.getvalue())
        self.assert_untouched()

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
        self.assertEqual(self.master.writes, [(HOMING_OFFSET, b"\x03")])

    def test_five_readings_must_agree_on_direction(self):
        shift(self.master, 5, 1)

        def noise(_):
            if self.delay.call_count == 4:
                shift(self.master, 5, -2)

        self.delay.side_effect = noise
        main.main(["calibrate", "left", "--role", "master"])
        self.assertIn("range=[-1, 1]", self.output.getvalue())
        self.assert_untouched()

    def test_invalid_last_arm_blocks_all_writes(self):
        shift(self.master, 5, -4)
        row = self.devices["shadow_right"].rows[5]
        for address in (0, 7, 10, 11, 12, 48, TORQUE, 68, 70, 122):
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
        self.assertEqual([address for address, _ in right.writes], [112, 108])
        self.assertEqual(self.master.writes, [(HOMING_OFFSET, b"\x03")])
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
        self.assertEqual(len(self.master.writes), 3)
        self.assertIn("restored original offset", self.output.getvalue())
        self.assertFalse(self.shadow.writes)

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
        self.assertEqual(len(self.master.writes), 2)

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
        self.assertEqual(len(self.master.writes), 2)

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
        self.assertEqual(len(self.master.writes), 1)

    def test_bus_refuses_primary_invalid_offset_or_torque_on(self):
        write = self.master.robot.bus.write_homing_offset
        for motor, value in ((2, 0), (4, 0), (3, 1025), (5, -1025)):
            with self.assertRaises(ValueError):
                write(motor, value)
        self.master.rows[8][TORQUE] = 1
        with self.assertRaisesRegex(RuntimeError, "torque"):
            write(3, 1)
        self.assert_untouched()
