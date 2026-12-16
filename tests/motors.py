"""Small in-memory serial port exercising the real SDK's Protocol 2.0 packets."""

import struct

from dynamixel_sdk import PacketHandler

from src.bus import GOAL, HOMING_OFFSET, TORQUE, Bus
from src.config import IDS, PRIMARY, SECONDARY_TO_PRIMARY, ticks
from src.robot import Robot


class Motors:
    def __init__(self, cfg, name):
        arm = cfg.arms[name]
        self.is_using = False
        self.writes = []
        self.alert = {}
        self.drop = None
        self.ignore = None
        self.write_error = {}
        self.rows = {}
        self.packet = PacketHandler(2.0)
        pose = (*cfg.start, sum(arm.gripper) / 2 if arm.master else arm.gripper[0])
        for i in IDS:
            row = self.rows[i] = bytearray(136)
            struct.pack_into("<H", row, 0, arm.models[i - 1])
            row[7] = i
            row[10] = arm.drive[i - 1]
            row[11] = 5 if i == 9 and not arm.master else 3
            row[12] = SECONDARY_TO_PRIMARY.get(i, 255)
            row[38] = row[102] = 100
            row[68] = 2
            struct.pack_into("<III", row, 44, 131, arm.max_ticks[i - 1], arm.min_ticks[i - 1])
            self.pose(i, pose[PRIMARY.index(SECONDARY_TO_PRIMARY.get(i, i))])
        self.robot = Robot(arm, Bus(name, self))

    def pose(self, motor, angle):
        struct.pack_into("<i", self.rows[motor], 132, ticks(angle))

    def clearPort(self):
        self.rx = bytearray()

    def setPacketTimeout(self, _length):
        pass

    def isPacketTimeout(self):
        return not self.rx

    def readPort(self, length):
        data = self.rx[:length]
        del self.rx[:length]
        return data

    def reply(self, motor, payload, error):
        reply = [255, 255, 253, 0, motor, len(payload) + 4, 0, 85, error, *payload, 0, 0]
        reply = self.packet.addStuffing(reply)
        crc = self.packet.updateCRC(0, reply, len(reply) - 2)
        self.rx.extend(reply[:-2])
        self.rx.extend(crc.to_bytes(2, "little"))

    def writePort(self, data):
        packet = bytes(data)
        op, address, size = struct.unpack_from("<BHH", packet, 7)
        params = packet[12:-2]
        if op == 0x82:
            for i in params:
                if i == self.drop:
                    continue
                payload = self.rows[i][address : address + size]
                self.reply(i, payload, self.alert.get(i, 0))
        elif op == 0x03:
            i = packet[4]
            row = self.rows[i]
            assert (address == HOMING_OFFSET and i in (3, 5)) or address in (11, 48, 52, 102)
            assert not any(r[TORQUE] for r in self.rows.values())
            payload = packet[10:-2]
            assert len(payload) == {11: 1, 102: 2}.get(address, 4)
            self.writes.append((address, bytes([i])))
            error = self.write_error.get(i, 0)
            if not error and i != self.ignore:
                if address == 11:
                    # Operating Mode resets this physical motor's RAM.
                    row[108:116] = bytes(8)
                    row[100:102] = row[36:38]
                    if struct.unpack_from("<H", row)[0] != 1070:
                        row[102:104] = row[38:40]
                if address == 102:
                    assert i == 9
                if address == HOMING_OFFSET:
                    old = struct.unpack_from("<i", row, address)[0]
                    new = int.from_bytes(payload, "little", signed=True)
                    position = struct.unpack_from("<i", row, 132)[0]
                    delta = old - new if row[10] & 1 else new - old
                    struct.pack_into("<i", row, 132, position + delta)
                # EEPROM writes affect only the addressed physical ID.
                row[address : address + len(payload)] = payload
                high, low = struct.unpack_from("<II", row, 48)
                assert 0 <= low < high <= 4095
            if row[68] == 2:
                self.reply(i, b"", error)
        elif op == 0x83:
            assert address in (GOAL, TORQUE, 108, 112)
            if address in (108, 112):
                assert size == 4 and not any(row[TORQUE] for row in self.rows.values())
            self.writes.append((address, params[:: size + 1]))
            for k in range(0, len(params), size + 1):
                i = params[k]
                value = params[k + 1 : k + size + 1]
                for motor, row in self.rows.items():
                    if motor != self.ignore and i in (motor, row[12]):
                        row[address : address + size] = value
                        if address == GOAL and row[TORQUE]:
                            row[132:136] = value
        else:
            raise AssertionError(f"Unexpected instruction {op}")
        return len(packet)
