"""Use a synthetic camera with the production recorder and real video encoder."""

import json
import shutil
import time
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src.config import SIDES, load_config
from src.robot import State


@unittest.skipUnless(
    find_spec("h5py") and shutil.which("ffmpeg") and shutil.which("ffprobe"),
    "Requires recording dependencies",
)
class RecordingTests(unittest.TestCase):
    def test_two_sides_gate_and_finalize(self):
        import h5py

        from src.recording.cameras import Frame
        from src.recording.session import Recorder

        rig = SimpleNamespace(sink=None, check=lambda: None)
        camera = {"width": 64, "height": 48, "fps": 30, "cameras": {"high": "synthetic"}}
        state = State(time.monotonic_ns(), (0.1,) * 7, (0.0,) * 7, (-2.69,) * 7, {})
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch("src.recording.session.CameraRig", return_value=nullcontext(rig)),
                patch("src.recording.session.load_cameras", return_value=camera),
                Recorder(root, "test", load_config(), SIDES) as session,
            ):
                session.sample("left", 1, state.position, state, state)
                self.assertIsNone(rig.sink)
                for i in range(1, 5):
                    session.sample("right", i, state.position, state, state)
                    session.sample("left", i + 1, state.position, state, state)
                    rig.sink("high", Frame(time.monotonic_ns(), i, i * 33.3, bytes(64 * 48 * 3)))
            path = root / "test/episode_000000"
            info = json.loads((path / "metadata.json").read_text())
            self.assertEqual(info["status"], "complete")
            self.assertEqual(info["commands"], {"left": 4, "right": 4})
            self.assertEqual(info["videos"]["high"]["frames"], 4)
            self.assertIn("PUPPET_GRIPPER_JOINT_CLOSE", info["calibration"]["left"])
            with h5py.File(path / "data.hdf5", "r") as f:
                self.assertIn("puppet_time_ns", f["native/left"].dtype.names)
                self.assertEqual(f["action_raw"].shape, (4, 14))
                self.assertEqual(f["native/left"]["sequence"][0], 2)
                self.assertAlmostEqual(f["observations/effort"][0, 0], -2.69)
                self.assertEqual(f["cameras/high/frame_index"].shape, (4,))
