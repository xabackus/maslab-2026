import time
from smbus2 import SMBus
from raven import Raven
from bmi270.BMI270 import BMI270

LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1
MAX_SPEED = 40
MIN_SPEED = 15
INVERT_RIGHT_MOTOR = True
GYRO_SENSITIVITY = 16.384

_imu = None
_raven = None
_bias = 0

def _init():
    global _imu, _raven, _bias
    if _imu is not None:
        return
    
    # Reset BMI270
    bus = SMBus(1)
    bus.write_byte_data(0x68, 0x7E, 0xB6)
    time.sleep(0.1)
    bus.write_byte_data(0x68, 0x7C, 0x00)
    time.sleep(0.01)
    bus.close()

    _imu = BMI270(i2c_addr=0x68)
    _imu.load_config_file()
    _imu.enable_gyr()

    # Calibrate
    print("Calibrating gyro...")
    total = 0
    for _ in range(100):
        total += _imu.get_raw_gyr_data()[2]
        time.sleep(0.005)
    _bias = total / 100

    # Init Raven
    _raven = Raven()
    for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
        _raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
        _raven.set_motor_torque_factor(motor, 100)
        _raven.set_motor_speed_factor(motor, 0)
    
    print("Ready!")

def _set_motors(speed, clockwise):
    speed = max(0, min(100, abs(speed)))
    if speed == 0:
        _raven.set_motor_speed_factor(LEFT_MOTOR, 0)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, 0)
    elif clockwise:
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=False if INVERT_RIGHT_MOTOR else True)
    else:
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=True if INVERT_RIGHT_MOTOR else False)

def turn(degrees):
    """
    Turn the robot by specified degrees.
    Positive = clockwise, negative = counter-clockwise.
    """
    _init()
    
    clockwise = degrees > 0
    target = abs(degrees)
    angle = 0.0
    last_time = time.monotonic()

    print(f"Turning {degrees} deg...")

    while angle < target:
        raw = _imu.get_raw_gyr_data()
        gz_dps = (raw[2] - _bias) / GYRO_SENSITIVITY
        
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        
        angle += abs(gz_dps) * dt
        
        error = target - angle
        speed = max(MIN_SPEED, min(MAX_SPEED, error * 0.5))
        _set_motors(speed, clockwise)
        
        time.sleep(0.01)

    _set_motors(0, True)
    print(f"Done! Turned {angle:.1f} deg")
    return angle

def stop():
    if _raven:
        _set_motors(0, True)

if __name__ == "__main__":
    while True:
        try:
            cmd = input("Degrees (or 'q' to quit): ").strip()
            if cmd.lower() == 'q':
                break
            turn(float(cmd))
        except ValueError:
            print("Enter a number or 'q'")
        except KeyboardInterrupt:
            break
    stop()
