"""Test serial port ownership without touching /dev."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.bus import connect, device
from src.config import SIDES, load_config


class DeviceTests(TestCase):
    def test_shadow_uses_existing_usb_alias(self):
        arms = load_config().arms
        port = Path("/dev/ttyUSB8")
        for side in SIDES:
            with patch.object(Path, "resolve", autospec=True, return_value=port) as resolve:
                self.assertEqual(device(arms[f"shadow_{side}"]), port)
                resolve.assert_any_call(Path(f"/dev/ttyDXL_puppet_{side}"), strict=True)


class ConnectionTests(TestCase):
    def setUp(self):
        self.arm = load_config().arms["master_left"]
        stack = self.enterContext(ExitStack())
        directory = stack.enter_context(TemporaryDirectory())
        stack.enter_context(patch("src.bus.tempfile.gettempdir", return_value=directory))
        stack.enter_context(patch("src.bus.device", return_value=Path(directory) / "tty"))
        self.fuser = stack.enter_context(patch("src.bus.subprocess.run"))
        self.fuser.return_value.returncode = 1
        self.ioctl = stack.enter_context(patch("src.bus.fcntl.ioctl"))
        self.port = stack.enter_context(patch("src.bus.sdk.PortHandler"))

    def test_open_driver_prevents_access(self):
        self.fuser.return_value.returncode = 0
        with self.assertRaisesRegex(RuntimeError, "busy"), connect(self.arm):
            self.fail("Opened a busy device")
        self.port.assert_not_called()

    def test_lock_and_cleanup_on_exception(self):
        with self.assertRaisesRegex(RuntimeError, "stop"), connect(self.arm):
            with self.assertRaises(BlockingIOError), connect(self.arm):
                self.fail("Acquired the same port twice")
            raise RuntimeError("stop")
        self.port.return_value.closePort.assert_called_once()
        self.assertEqual(self.ioctl.call_count, 2)
