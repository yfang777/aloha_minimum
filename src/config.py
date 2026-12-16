"""Local configuration for two WX250s / VX300s pairs."""

from dataclasses import dataclass
from math import isfinite, pi
from pathlib import Path

import yaml

JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")
PRIMARY = (1, 2, 4, 6, 7, 8, 9)
SECONDARY_TO_PRIMARY = {3: 2, 5: 4}
IDS = range(1, 10)
SIDES = ("left", "right")
ROLES = ("master", "shadow")
# Existing udev aliases and version 1 recordings use the original ALOHA role names.
LEGACY_ROLE = {"master": "master", "shadow": "puppet"}
CONFIG_PATH = Path(__file__).with_suffix(".yaml")
RAD_PER_TICK = pi / 2048


def ticks(angle: float) -> int:
    # The Interbotix conversion truncates the positive, zero-offset encoder value.
    # Cancel floating point roundoff at exact tick boundaries.
    return int(2048 + angle / RAD_PER_TICK + 1e-9)


@dataclass(frozen=True)
class Device:
    name: str
    serial: str
    models: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.serial, str) or not self.serial.isalnum():
            raise ValueError(f"{self.name}: invalid serial number")
        if len(self.models) != 9 or any(
            type(m) is not int or m not in (1020, 1070, 1120) for m in self.models
        ):
            raise ValueError(f"{self.name}: expected nine supported motors")


@dataclass(frozen=True)
class ArmConfig(Device):
    gripper: tuple[float, float]
    drive: tuple[int, ...]
    min_ticks: tuple[int, ...]
    max_ticks: tuple[int, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    profile_acceleration: int
    profile_velocity: int

    @property
    def master(self) -> bool:
        return self.name.startswith("master_")

    def operating_mode(self, motor: int) -> int:
        """Only the shadow gripper uses current-based position control."""
        return 5 if motor == 9 and not self.master else 3

    def validate(self, start, trigger):
        for field in ("profile_acceleration", "profile_velocity"):
            value = getattr(self, field)
            if type(value) is not int or not 0 <= value <= 32767:
                raise ValueError(f"{field} must be an integer in [0, 32767]")
        for array in (self.drive, self.min_ticks, self.max_ticks):
            if len(array) != 9 or not all(type(v) is int for v in array):
                raise ValueError(f"{self.name}: expected nine integer motor settings")
        for i, (lo, hi) in enumerate(zip(self.min_ticks, self.max_ticks)):
            if self.drive[i] not in (0, 1) or not 0 <= lo < hi <= 4095:
                raise ValueError(f"{self.name}: invalid settings for ID {i + 1}")
        for secondary, primary in SECONDARY_TO_PRIMARY.items():
            if self.drive[secondary - 1] == self.drive[primary - 1]:
                raise ValueError(f"{self.name}: secondary motor {secondary} must oppose motor {primary}")
        closed, opened = self.gripper
        if not -pi < closed < opened < pi:
            raise ValueError(f"{self.name}: invalid gripper endpoints")
        if self.master and not closed < trigger < (closed + opened) / 2:
            raise ValueError(f"{self.name}: trigger must be between closed and midpoint")
        for name, lo, hi, target in zip(JOINTS[:6], self.lower, self.upper, start, strict=True):
            if not -pi <= lo < hi <= pi or not lo <= target <= hi:
                raise ValueError(f"{self.name}/{name}: invalid limits or start position")
        for motor in IDS:
            joint = PRIMARY.index(SECONDARY_TO_PRIMARY.get(motor, motor))
            targets = self.gripper if motor == 9 else (self.lower[joint], self.upper[joint])
            if any(
                not self.min_ticks[motor - 1] <= ticks(q) <= self.max_ticks[motor - 1] for q in targets
            ):
                raise ValueError(f"{self.name}: target outside motor {motor} limits")


@dataclass(frozen=True)
class Config:
    hz: int
    start: tuple[float, ...]
    trigger: float
    arms: dict[str, ArmConfig]


def _settings(path):
    data = yaml.safe_load(path.read_text())
    # Accept earlier configuration backups without changing their contents.
    if "puppet" in data and "shadow" not in data:
        data["shadow"] = data.pop("puppet")
        for side in SIDES:
            data["arms"][f"shadow_{side}"] = data["arms"].pop(f"puppet_{side}")
    return data


def release_devices(sides, path=CONFIG_PATH) -> list[Device]:
    """Torque-off needs device identity even if a pose or calibration is invalid."""
    data = _settings(path)
    devices = []
    for side in sides:
        for role in ROLES:
            name = f"{role}_{side}"
            devices.append(Device(name, data["arms"][name]["serial"], tuple(data[role]["models"])))
    if len({d.serial for d in devices}) != len(devices):
        raise ValueError("Duplicate arm serial")
    return devices


def load_config(path=CONFIG_PATH) -> Config:
    data = _settings(path)
    hz, start, trigger = data["hz"], tuple(data["start"]), data["trigger"]
    if type(hz) is not int or not 10 <= hz <= 100 or not isfinite(trigger):
        raise ValueError("Invalid control rate or trigger")
    arms = {}
    for side in SIDES:
        for role in ROLES:
            name = f"{role}_{side}"
            settings = data["arms"][name]
            model = {key: tuple(values) for key, values in data[role].items()}
            arm = ArmConfig(
                name,
                settings["serial"],
                gripper=tuple(settings["gripper"]),
                # Older configuration backups used fixed zero profiles.
                profile_acceleration=data.get("profile_acceleration", 0),
                profile_velocity=data.get("profile_velocity", 0),
                **model,
            )
            arm.validate(start, trigger)
            arms[name] = arm
    if len({arm.serial for arm in arms.values()}) != len(arms):
        raise ValueError("Each arm needs its own USB serial number")
    return Config(hz, start, trigger, arms)
