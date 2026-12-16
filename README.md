# ALOHA without ROS

Run the WX250s master and VX300s shadow arms directly from Python over USB.
One worker handles each selected pair. The target rate is 50 Hz.

No ROS build is required.

### Calibration

Support the unloaded arms and keep all motors still with torque off. The preview
reads the connected motors without writing.

```bash
source .venv/bin/activate
python main.py calibrate both --dry-run
```

The preview can show proposed changes even if a position is outside its target
range. Calibration stops before writing in that case. Review the proposed
changes, especially any wider range. The shadow shoulder minimum of 763
and elbow maximum of 3117 extend the vendor settings of 841 and 3094 ticks.
Verify mechanical clearance on each arm before using those ranges.

```bash
python main.py calibrate both && python main.py status both
```

`calibrate` applies [src/config.yaml](src/config.yaml) without prompting.
Use `calibrate left --role shadow` to select only the left shadow arm.
After five samples per arm and checks across all selected arms, it saves
a JSON backup in `calibrations/` before the first write.

1. Set each motor's Operating Mode in EEPROM if it differs from the table
   below. Check the shadow gripper's Goal Current and Current Limit before and
   after switching modes. If the motor resets a lower Goal Current to its
   limit, restore the original goal in RAM. The current limit stays unchanged.
2. Write `profile_acceleration` and `profile_velocity` to RAM on every run,
   including paired motors and grippers. Both settings default to zero.
3. Write changed `min_ticks` and `max_ticks` to each physical motor's EEPROM.
   The arrays follow motor IDs 1 through 9. The joint angles in `lower` and
   `upper` stay in software.
4. Recalculate shoulder and elbow homing offsets. Only consistent differences
   cause a write to the secondary motor's EEPROM.

Calibration verifies the writes and checks all selected arms again. If it fails
partway through, it attempts to restore known changes with torque off. Keep
the arms supported and compare any unverified settings with the backup before
motion. `status` reads the motors and reports mismatches without writing.

### Teleoperation and return

After the status checks pass, clear the work area before running either command.

```bash
python main.py teleop both
python main.py return both
```

### Mechanical Limit, Hardware Limit, Software Limit

Mechanical Limit: Physical Arm Structure (Joint Rotation)

Hardware Limit: Dynamixel Motor Limit

Software Limit: config.yaml

Software Limit  in  Hardware Limit in Mechanical Limit

--

Example: When the robot is unpowered, it could move beyond hardware limits by humans.

### **Two Motors, One joint**

Trossen use two motors to drive the single joint. Because of mechanical assembly, their encoder readings may differ slightly even at the same joint position.

Homing offsets and calibration help align the encoder readings in this case.

Calibration measures the difference between both encoders at one supported pose.

--

Example: Elbow Primary & Elbow Secondary

### Memory

EEPROM retains homing offsets, position limits and operating mode across power cycles.

RAM holds profile acceleration, profile velocity and goal position. Run calibration
after powering up to reapply the profiles.

### Torque Enable and Operating Mode

**Torque Enable** (RAM address 64) controls whether a joint or gripper drives
its motor. At `0` the motor does not actively hold position. At `1` it drives
according to its operating mode. Calibration requires `0` throughout and never
enables torque.

**Operating Mode** (EEPROM address 11) selects how the motor is controlled.
Calibration and status use the same targets from [src/config.py](src/config.py).

| Motors | Mode | Control |
| --- | --- | --- |
| Master joints and gripper, IDs 1–9 | 3 | Position |
| Shadow joints, IDs 1–8 | 3 | Position |
| Shadow gripper, ID 9 | 5 | Current-based position |

In mode 5 the gripper follows position commands with a current cap. The
software requires `0 < Goal Current <= Current Limit <= 100` in raw units.
The motor's single-turn position limits apply in mode 3. Gripper travel
in mode 5 depends on the software endpoints.

Switching modes can reset the motor's profiles, gains and other control
settings. Calibration sets the mode before applying the motion profiles.
For motors changing mode, the backup includes the original gains and PWM
settings under `mode_backup`. Firmware selects the gains for the new mode.
Calibration does not rewrite gains or PWM settings.

### Code

- [src/bus.py](src/bus.py) owns serial ports and checks SDK replies.
- [src/config.py](src/config.py) loads and validates the local configuration.
- [src/robot.py](src/robot.py) converts the nine physical motors to seven logical joints.
- [scripts/calibrate.py](scripts/calibrate.py) backs up, applies and verifies modes, profiles, limits and offsets.
- [scripts/teleop.py](scripts/teleop.py) handles startup, the gripper trigger and tracking.
- [main.py](main.py) provides the command line. Only `--record` loads [recording](src/recording/).

The register layout follows the ROBOTIS control tables for the
[XM540-W270](https://emanual.robotis.com/docs/en/dxl/x/xm540-w270/),
[XM430-W350](https://emanual.robotis.com/docs/en/dxl/x/xm430-w350/) and
[XC430-W150](https://emanual.robotis.com/docs/en/dxl/x/xc430-w150/).
