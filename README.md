# ALOHA without ROS

Run the WX250s master and VX300s shadow arms directly from Python over USB.
One worker handles each selected pair. The target rate is 50 Hz.

No ROS build is required.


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


If pofile_velocity is 0 and profile_acceleration is 0, it means the mode is velocity in dynamixel.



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
