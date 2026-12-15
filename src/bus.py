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
HOMING_OFFSET = 20
MAX_OFFSET = 1024  # Single-turn position mode
TORQUE = 64
PROFILE_REGISTERS = {"profile_velocity": 112, "profile_acceleration": 108}
GOAL = 116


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

    def write_profile(self, field: str, current: dict[int, int], target: dict[int, int]):
        """Update one RAM register. Calibration verifies all nine physical IDs afterward."""
        if field not in PROFILE_REGISTERS or any(not 0 <= target[i] <= 32767 for i in IDS):
            raise ValueError(f"{self.name}: invalid profile setting {field}")
        changes = {i: target[i] for i in PRIMARY if current[i] != target[i]}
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

    def write_homing_offset(self, motor: int, offset: int):
        """Address a single physical secondary motor. The caller verifies position and readback."""
        if motor not in SECONDARY_TO_PRIMARY or not -MAX_OFFSET <= offset <= MAX_OFFSET:
            raise ValueError(f"{self.name} ID {motor}: invalid homing offset target {offset}")
        self._require_torque_off()
        result, error = self.packet.write4ByteTxRx(self.port, motor, HOMING_OFFSET, offset & 0xFFFFFFFF)
        self._check(result, f"ID {motor} write homing offset")
        if error:
            raise OSError(f"{self.name} ID {motor}: {self.packet.getRxPacketError(error)}")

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
