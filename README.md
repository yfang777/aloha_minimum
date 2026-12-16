# ALOHA without ROS

Run the WX250s master and VX300s shadow arms directly from Python over USB.
One worker handles each selected pair. The target rate is 50 Hz.

No ROS build is required.

### Teleoperation and return

```bash
source .venv/bin/activate
python main.py status both
python main.py calibrate both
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

### Torque Enable

Torque Enable (Register 64, RAM):

torque=0: Motor does not actively hold its position.

torque=1: Motor actively controls its position in position-control mode.

Operating Mode (Rigister 11, EEPROM):

torque=3: Position Control  (Master joints, Master gripper)

torque=5: Current-based Position Control  (Shadow joints, Shadow gripper)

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
