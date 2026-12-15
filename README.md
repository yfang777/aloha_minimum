# ALOHA without ROS

Run the WX250s master and VX300s shadow arms directly from Python over USB.
One worker handles each selected pair. The target rate is 50 Hz.

No ROS build is required.

### Teleoperation and return

Clear the work area before running `python main.py teleop both`. After the hardware
checks, the arms and grippers move to the start pose without a keyboard prompt.
Hold each master and close its gripper when prompted to start tracking.
Ctrl+C stops commands and may leave torque on.

Preview the saved return poses without opening USB devices.

```bash
python main.py return both --dry-run
```

The targets come from `../aloha_simple_script/put_back_pose.json`, shared with
ALOHA ROS. The supplied right poses copy the left angles. Check that they fit
the right supports and that the paths are clear. There is no collision checking.

Run `python main.py return both` to move the selected arms together. The return
takes at least five seconds and leaves the grippers unchanged during motion.
After arrival, mechanically support the arms and type `RELEASE`. The command
rechecks the poses and verifies torque-off on all nine motors per arm.
Press Enter to keep holding. Use `left` or `right` in place of `both` for one pair.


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

Calibration measures and rewrites the secondary motor's Homing Offset in EEPROM. This is stored in the hardware.

--

Example: Elbow Primary & Elbow Secondary



### Memory

Motor EEPROM: Homing offset, Position limits, Operating mode

Motor RAM: Profile acceleration, Profile velocity, Goal Position

Motor EEPROM usually persists after motor power-off, but Motor RAM does not.


### Two modes: Position Control v.s. Velocity Control

Velocity Control:

Velocity is piecewise linear over time, and acceleration is piecewise constant.

Profile Velocity is the maximum planned movement velocity (0.229 RPM).

Profile Acceleration is the accleration and deceleration rate (214.577 rev/mins).

Position Control:

If pofile_velocity is 0 and profile_acceleration is 0, it means position control mode.


### Torque

torque=0: Motor does not actively hold its position.

torque=1: Motor actively controls its position in position-control mode.


Code

- [src/bus.py](src/bus.py) owns serial ports and checks SDK replies.
- [src/config.py](src/config.py) loads and validates the local configuration.
- [src/robot.py](src/robot.py) converts the nine physical motors to seven logical joints.
- [scripts/calibrate.py](scripts/calibrate.py) checks alignment, backs up and verifies offsets.
- [scripts/teleop.py](scripts/teleop.py) handles startup, the gripper trigger and tracking.
- [main.py](main.py) provides the command line. Only `--record` loads [recording](src/recording/).

The register layout follows the ROBOTIS control tables for the
[XM540-W270](https://emanual.robotis.com/docs/en/dxl/x/xm540-w270/),
[XM430-W350](https://emanual.robotis.com/docs/en/dxl/x/xm430-w350/) and
[XC430-W150](https://emanual.robotis.com/docs/en/dxl/x/xc430-w150/).
