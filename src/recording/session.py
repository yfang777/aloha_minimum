"""Optional RGB and joint capture. Keep camera and disk I/O off the arm workers."""

import os
import queue
import re
import select
import sys
import threading
import time
from datetime import UTC, datetime

from ..config import JOINTS, LEGACY_ROLE, ROLES
from .cameras import CameraRig, load_cameras
from .dataset import preflight_storage, write_episode


class Recorder:
    def __init__(self, directory, task, config, sides):
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", task):
            raise ValueError("Invalid task name")
        self.root = directory / task
        self.cameras = load_cameras()
        self.calibration = {}
        for side in sides:
            self.calibration[side] = {
                f"{LEGACY_ROLE[role].upper()}_GRIPPER_JOINT_{endpoint}": angle
                for role in ROLES
                for endpoint, angle in zip(("CLOSE", "OPEN"), config.arms[f"{role}_{side}"].gripper)
            }
        self.pending = set(sides)
        self.start = None
        self.lock = threading.Lock()
        self.events = queue.Queue(maxsize=192)
        self.error = None
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.camera_context = CameraRig(self.cameras)

    def __enter__(self):
        preflight_storage(self.root, self.cameras)
        self.rig = self.camera_context.__enter__()
        try:
            self.writer.start()
        except BaseException:
            self.camera_context.__exit__(*sys.exc_info())
            raise
        print(f"Recording to {self.root} once all selected pairs track. Enter pauses/resumes.")
        return self

    def _write(self):
        try:
            while (info := self.events.get()) is not None:
                write_episode(self.root, info, iter(self.events.get, None))
        except Exception as exc:  # noqa: BLE001 - propagate worker failures to poll()
            self.error = exc

    def _enqueue(self, item):
        # Reserve two slots for the episode boundary and final shutdown.
        if self.events.qsize() >= self.events.maxsize - 2:
            raise RuntimeError("Recording queue full")
        self.events.put_nowait(item)

    def _begin(self):
        self.start = time.monotonic_ns()
        self._enqueue(
            {
                "format_version": 1,
                "task": self.root.name,
                "sides": list(self.calibration),
                "joint_order": list(JOINTS),
                "calibration": self.calibration,
                "config": self.cameras,
                "started_utc": datetime.now(UTC).isoformat(),
                "simulated": False,
                "monotonic_start_ns": self.start,
                "feedback_clock": "relative_monotonic_ns",
            }
        )
        self.rig.sink = self._frame

    def _end(self, error=None):
        self.rig.sink = None
        if self.start is not None:
            self.events.put_nowait(("stop", time.monotonic_ns(), str(error) if error else None))
            self.start = None

    def _frame(self, name, frame):
        with self.lock:
            if self.start is not None and frame.time_ns >= self.start:
                self._enqueue(("frame", name, frame))

    def sample(self, side, sequence, sent, master_state, shadow_state):
        with self.lock:
            if self.pending:
                self.pending.discard(side)
                if not self.pending:
                    self._begin()
            if self.start is not None:
                # Preserve the legacy ROS stamp columns as zero. Actual read times follow them.
                sample = (
                    time.monotonic_ns() - self.start,
                    sequence,
                    0,
                    0,
                    master_state.time_ns - self.start,
                    shadow_state.time_ns - self.start,
                    sent,
                    master_state.position,
                    shadow_state.position,
                    shadow_state.velocity,
                    shadow_state.effort,
                )
                self._enqueue(("sample", side, sample))

    def poll(self):
        if self.error:
            raise self.error
        self.rig.check()
        if not sys.stdin.isatty() or not select.select([sys.stdin], [], [], 0)[0]:
            return
        if b"\n" not in os.read(sys.stdin.fileno(), 256):
            return
        with self.lock:
            if self.pending:
                return
            if self.start is None:
                self._begin()
            else:
                self._end()
                print("Recording paused. Teleoperation continues.")

    def __exit__(self, kind, error, traceback):
        try:
            with self.lock:
                self._end(None if kind is KeyboardInterrupt else error)
                self.events.put_nowait(None)
            self.writer.join(timeout=60)
            if self.writer.is_alive():
                raise RuntimeError("Recording finalization timed out")
            if self.error and kind in (None, KeyboardInterrupt):
                raise self.error
        finally:
            self.camera_context.__exit__(kind, error, traceback)
