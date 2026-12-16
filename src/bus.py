"""One exclusive Protocol 2.0 connection per USB adapter."""

import fcntl
import hashlib
import os
import subprocess
import tempfile
import termios
from contextlib import contextmanager
from pathlib import Path

import dynamixel_sdk as sdk

from .config import IDS, LEGACY_ROLE, PRIMARY, SECONDARY_TO_PRIMARY, Device

BAUD = 1_000_000
OPERATING_MODE = 11
HOMING_OFFSET = 20
MAX_OFFSET = 1024  # Single-turn position mode
CURRENT_LIMIT = 38
LIMIT_REGISTERS = {"min_ticks": 52, "max_ticks": 48}
TORQUE = 64
GOAL_CURRENT = 102
MAX_GRIPPER_CURRENT = 100
PROFILE_REGISTERS = {"profile_acceleration": 108, "profile_velocity": 112}
GOAL = 116


def supported_modes(model: int) -> tuple[int, ...]:
    if model == 1070:  # XC430 has no current control.
        return (1, 3, 4, 16)
    if model in (1020, 1120):
        return (0, 1, 3, 4, 5, 16)
    return ()


def device(arm: Device) -> Path:
    serial = f"usb-FTDI_USB__-__Serial_Converter_{arm.serial}-if00-port0"
    port = (Path("/dev/serial/by-id") / serial).resolve(strict=True)
    role, side = arm.name.split("_", 1)
    alias = Path(f"/dev/ttyDXL_{LEGACY_ROLE[role]}_{side}")
    if alias.resolve(strict=True) != port:
        raise RuntimeError(f"{arm.name}: unexpected USB adapter, expected {arm.serial}")
    return port


@contextmanager
def connect(arm: Device):
    path = device(arm)
    # Match the direct SDK tools' lock and refuse ports already owned by a driver.
    digest = hashlib.sha256(os.fsencode(path)).hexdigest()
    lock = Path(tempfile.gettempdir()) / f"aloha-{os.getuid()}-{digest}.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.run(["fuser", "-s", path], check=False).returncode != 1:
            raise RuntimeError(f"{arm.name}: {path} is busy")
        port = sdk.PortHandler(str(path))
        try:
            # setBaudRate opens the port in the pinned SDK.
            if not port.setBaudRate(BAUD):
                raise OSError(f"Cannot open {path} at {BAUD} baud")
            port.ser.write_timeout = 0.05
            fcntl.ioctl(port.ser.fileno(), termios.TIOCEXCL)
            try:
                yield Bus(arm.name, port)
            finally:
                fcntl.ioctl(port.ser.fileno(), termios.TIOCNXCL)
        finally:
            if port.is_open:
                port.closePort()


class Bus:
    def __init__(self, name, port):
        self.name = name
        self.port = port
        self.packet = sdk.PacketHandler(2.0)

    def _check(self, result, operation):
        if result != sdk.COMM_SUCCESS:
            raise OSError(f"{self.name}: {operation}: {self.packet.getTxRxResult(result)}")

    def read(self, address: int, size: int, *, allow_alert=False) -> dict[int, bytes]:
        """Read all nine motors. Standard GroupSyncRead drops the device error byte."""
        request = sdk.GroupSyncRead(self.port, self.packet, address, size)
        for motor in IDS:
            request.addParam(motor)
        self._check(request.txPacket(), f"read register {address}")
        rows = {}
        for motor in IDS:
            data, result, error = self.packet.readRx(self.port, motor, size)
            self._check(result, f"ID {motor} register {address}")
            if error and not (allow_alert and error == 0x80):
                raise OSError(f"{self.name} ID {motor}: {self.packet.getRxPacketError(error)}")
            if len(data) != size:
                raise OSError(f"{self.name} ID {motor}: short reply")
            rows[motor] = bytes(data)
        return rows

    def _write(self, address, size, values):
        request = sdk.GroupSyncWrite(self.port, self.packet, address, size)
        for motor, value in values.items():
            if motor not in IDS or not request.addParam(motor, value.to_bytes(size, "little")):
                raise ValueError(f"Invalid write for motor {motor}")
        self._check(request.txPacket(), f"write register {address}")

    def goals(self, targets: dict[int, int]):
        self._write(GOAL, 4, targets)

    def _require_torque_off(self):
        if any(row[0] for row in self.read(TORQUE, 1).values()):
            raise RuntimeError(f"{self.name}: torque must be off before calibration")

    def write_profile(self, field: str, current: dict[int, int], target: dict[int, int], *, force=False):
        """Update one RAM register. Calibration verifies all nine physical IDs afterward."""
        if field not in PROFILE_REGISTERS or any(not 0 <= target[i] <= 32767 for i in IDS):
            raise ValueError(f"{self.name}: invalid profile setting {field}")
        changes = {i: target[i] for i in PRIMARY if force or current[i] != target[i]}
        # A primary RAM write also reaches its secondary. Restore distinct values last.
        secondary = {
            i: target[i]
            for i, primary in SECONDARY_TO_PRIMARY.items()
            if target[i] != changes.get(primary, current[i])
        }
        for values in (changes, secondary):
            if values:
                self._require_torque_off()
                self._write(PROFILE_REGISTERS[field], 4, values)

    def _write_register(self, motor: int, address: int, value: int, size: int):
        # Secondary ID forwarding works only for RAM. Address each physical ID directly.
        write = {
            1: self.packet.write1ByteTxRx,
            2: self.packet.write2ByteTxRx,
            4: self.packet.write4ByteTxRx,
        }
        self._require_torque_off()
        result, error = write[size](self.port, motor, address, value)
        self._check(result, f"ID {motor} write register {address}")
        if error:
            raise OSError(f"{self.name} ID {motor}: {self.packet.getRxPacketError(error)}")

    def write_operating_mode(self, motor: int, mode: int):
        if type(motor) is not int or motor not in IDS or type(mode) is not int:
            raise ValueError(f"{self.name} ID {motor}: invalid operating mode request")
        model = int.from_bytes(self.read(0, 2)[motor], "little")
        if mode not in supported_modes(model):
            raise ValueError(f"{self.name} ID {motor}: invalid operating mode {mode} for model {model}")
        self._write_register(motor, OPERATING_MODE, mode, 1)

    def restore_gripper_current(self, goal: int, limit: int):
        """Undo only a documented reset of the shadow gripper's RAM current goal."""
        if not self.name.startswith("shadow_") or not 0 < goal < limit <= MAX_GRIPPER_CURRENT:
            raise ValueError(f"{self.name}: invalid gripper current restoration {goal}/{limit}")
        row = self.read(0, GOAL_CURRENT + 2)[9]
        if any(int.from_bytes(row[a : a + 2], "little") != limit for a in (CURRENT_LIMIT, GOAL_CURRENT)):
            raise RuntimeError(f"{self.name} ID 9: gripper current changed before restoration")
        self._write_register(9, GOAL_CURRENT, goal, 2)

    def write_position_limit(self, motor: int, field: str, value: int):
        if (
            type(motor) is not int
            or motor not in IDS
            or field not in LIMIT_REGISTERS
            or type(value) is not int
            or not 0 <= value <= 4095
        ):
            raise ValueError(f"{self.name} ID {motor}: invalid position limit {field}={value}")
        # Check the live opposite endpoint even during recovery from a partial write.
        other = "max_ticks" if field == "min_ticks" else "min_ticks"
        bound = int.from_bytes(self.read(LIMIT_REGISTERS[other], 4)[motor], "little")
        low, high = (value, bound) if field == "min_ticks" else (bound, value)
        if not 0 <= low < high <= 4095:
            raise ValueError(f"{self.name} ID {motor}: invalid position limits [{low}, {high}]")
        self._write_register(motor, LIMIT_REGISTERS[field], value, 4)

    def write_homing_offset(self, motor: int, offset: int):
        """Address a single physical secondary motor. The caller verifies position and readback."""
        if motor not in SECONDARY_TO_PRIMARY or not -MAX_OFFSET <= offset <= MAX_OFFSET:
            raise ValueError(f"{self.name} ID {motor}: invalid homing offset target {offset}")
        self._write_register(motor, HOMING_OFFSET, offset & 0xFFFFFFFF, 4)

    def torque(self, motors, enabled: bool):
        self._write(TORQUE, 1, dict.fromkeys(motors, int(enabled)))
        actual = self.read(TORQUE, 1, allow_alert=not enabled)
        failed = [i for i in motors if actual[i][0] != int(enabled)]
        if failed:
            raise RuntimeError(f"{self.name}: torque readback failed for IDs {failed}")

    def release_all(self, models):
        """Check identities even on a faulted arm, then verify torque-off."""
        rows = self.read(0, 2, allow_alert=True)
        if tuple(int.from_bytes(rows[i], "little") for i in IDS) != models:
            raise RuntimeError(f"{self.name}: unexpected motor models")
        self.torque(IDS, False)
