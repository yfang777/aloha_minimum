"""Serial-selected RealSense color streams, independent of ROS and motor drivers."""

import re
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).with_suffix(".yaml")


def load_cameras(path=DEFAULT_CONFIG):
    try:
        cfg = yaml.safe_load(Path(path).expanduser().read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid camera YAML: {exc}") from exc
    if not isinstance(cfg, dict) or set(cfg) != {"width", "height", "fps", "cameras"}:
        raise ValueError("Camera config requires width, height, fps and cameras")
    if any(type(cfg[k]) is not int or cfg[k] <= 0 for k in ("width", "height", "fps")):
        raise ValueError("Camera dimensions and fps must be positive integers")
    if cfg["width"] % 2 or cfg["height"] % 2:
        raise ValueError("H.264 video requires even width and height")
    cameras = cfg["cameras"]
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError("Configure at least one camera")
    for name, serial in cameras.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid camera name: {name!r}")
        if not isinstance(serial, str) or not serial.strip():
            raise ValueError(f"Use a quoted SDK serial number for {name}")
    if len(set(cameras.values())) != len(cameras):
        raise ValueError("Camera serial numbers must be unique")
    return cfg


@dataclass
class Frame:
    time_ns: int
    number: int
    device_ms: float
    rgb: bytes


class CameraRig:
    """Keep the cameras warm between episodes. Only copy pixels for an active sink."""

    def __init__(self, config):
        self.config = config
        self.sink = None
        self.stats = {}
        self.errors = {}
        self.stop = threading.Event()
        self.resources = ExitStack()

    def __enter__(self):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("Install requirements-recording.txt for RealSense capture") from exc
        cfg = self.config
        self.context = rs.context()
        devices = {
            d.get_info(rs.camera_info.serial_number): d.get_info(rs.camera_info.name)
            for d in self.context.query_devices()
        }
        missing = [
            f"{name} ({serial})" for name, serial in cfg["cameras"].items() if serial not in devices
        ]
        if missing:
            raise RuntimeError(
                "Missing cameras: {}. Detected SDK serials: {}".format(
                    ", ".join(missing), ", ".join(devices) or "none"
                )
            )
        for serial in devices.keys() - set(cfg["cameras"].values()):
            print(f"Unconfigured RealSense {devices[serial]} ({serial}) will be excluded.", flush=True)
        failures = []
        started = []
        try:
            for name, serial in cfg["cameras"].items():
                pipeline = rs.pipeline(self.context)
                settings = rs.config()
                settings.enable_device(serial)
                settings.enable_stream(
                    rs.stream.color, cfg["width"], cfg["height"], rs.format.rgb8, cfg["fps"]
                )
                try:
                    profile = pipeline.start(settings)
                except RuntimeError as exc:
                    failures.append(f"{name} ({serial}): {exc}")
                    continue
                self.resources.callback(pipeline.stop)
                if profile.get_device().get_info(rs.camera_info.serial_number) != serial:
                    raise RuntimeError("Unexpected camera identity for " + name)
                started.append(name)
                thread = threading.Thread(
                    target=self._capture, args=(name, pipeline), daemon=True, name=name
                )
                thread.start()
                self.resources.callback(thread.join, 3)
                print(f"{name}: {devices[serial]} ({serial})", flush=True)
            deadline = time.monotonic() + 5
            while True:
                pending = [
                    name
                    for name in started
                    if name not in self.errors and self.stats.get(name, (0,))[0] < 3
                ]
                if not pending or time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            for name in started:
                if name in self.errors or name in pending:
                    failures.append(
                        "{} ({}): {}".format(
                            name,
                            cfg["cameras"][name],
                            self.errors.get(name, "Timed out waiting for RGB frames"),
                        )
                    )
            if failures:
                raise RuntimeError(
                    "Cannot start all RGB streams. Check camera use and connections.\n"
                    + "\n".join(failures)
                )
            self.check()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _capture(self, name, pipeline):
        import numpy as np

        first = None
        count = 0
        try:
            while not self.stop.is_set():
                frame = pipeline.wait_for_frames(2000).get_color_frame()
                now = time.monotonic_ns()
                if not frame or (frame.get_width(), frame.get_height()) != (
                    self.config["width"],
                    self.config["height"],
                ):
                    raise RuntimeError("Missing color frame or unexpected dimensions")
                count += 1
                first = first or now
                self.stats[name] = (count, first, now)
                sink = self.sink
                if sink is not None:
                    pixels = np.asanyarray(frame.get_data())
                    if (
                        pixels.shape != (frame.get_height(), frame.get_width(), 3)
                        or pixels.dtype != np.uint8
                    ):
                        raise RuntimeError("Expected RGB8 pixels")
                    sink(
                        name,
                        Frame(now, frame.get_frame_number(), frame.get_timestamp(), pixels.tobytes()),
                    )
        except Exception as exc:  # noqa: BLE001 - propagate capture failures to check()
            if not self.stop.is_set():
                self.errors[name] = exc

    def check(self):
        for name in self.config["cameras"]:
            if name in self.errors:
                raise RuntimeError(f"{name} capture failed: {self.errors[name]}")
            if name in self.stats and time.monotonic_ns() - self.stats[name][2] > 2_000_000_000:
                raise RuntimeError("No fresh frames from " + name)

    def __exit__(self, *args):
        self.sink = None
        self.stop.set()
        self.resources.close()
