"""
Simple Turn Function using BMI270 IMU
"""

import time
from raven import Raven
from bmi270.BMI270 import BMI270

# ============================================================================
# CONFIGURATION
# ============================================================================

LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1

MAX_SPEED = 40
MIN_SPEED = 15

INVERT_TURN_DIRECTION = False
INVERT_RIGHT_MOTOR = True

# Scaling factor: robot did 5 turns instead of 1, so multiply by 5
GYRO_SCALE = 5.0

# ============================================================================
# Global State
# ============================================================================

_raven = None
_imu = None
_gyro_bias = 0.0


def _init():
    global _raven, _imu, _gyro_bias
    
    if _raven is not None:
        return
    
    print("Initializing...")
    
    _raven = Raven()
    for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
        _raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
        _raven.set_motor_torque_factor(motor, 100)
        _raven.set_motor_speed_factor(motor, 0)
    
    _imu = BMI270(i2c_addr=0x68)
    _imu.load_config_file()
    _imu.enable_gyr()
    
    print("Calibrating gyro (hold still)...")
    time.sleep(0.1)
    total = 0
    for _ in range(100):
        gyro = _imu.get_gyr_data()
        total += gyro[2]
        time.sleep(0.005)
    _gyro_bias = total / 100
    print(f"Bias: {_gyro_bias:.4f}")
    print("Ready!")


def _set_motors(speed, clockwise):
    speed = max(0, min(100, abs(speed)))
    cw = clockwise != INVERT_TURN_DIRECTION
    
    if speed == 0:
        _raven.set_motor_speed_factor(LEFT_MOTOR, 0)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, 0)
    elif cw:
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=(not INVERT_RIGHT_MOTOR))
    else:
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=INVERT_RIGHT_MOTOR)


def turn(degrees, timeout=10.0):
    _init()
    
    if degrees == 0:
        return 0.0
    
    clockwise = degrees > 0
    target = abs(degrees)
    
    print(f"Turning {degrees} deg...")
    
    kp = 2.0
    tolerance = 2.0
    
    angle = 0.0
    last_time = time.monotonic()
    start_time = last_time
    
    while True:
        gyro = _imu.get_gyr_data()
        gz = (gyro[2] - _gyro_bias) * GYRO_SCALE
        
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        
        delta = gz * dt
        if not clockwise:
            delta = -delta
        angle += delta
        
        error = target - angle
        
        if error <= tolerance:
            _set_motors(0, clockwise)
            break
            
        if now - start_time > timeout:
            print(f"Timeout at {angle:.1f} deg")
            _set_motors(0, clockwise)
            break
        
        speed = kp * error
        speed = max(MIN_SPEED, min(MAX_SPEED, speed))
        
        if error < 0:
            _set_motors(MIN_SPEED, not clockwise)
        else:
            _set_motors(speed, clockwise)
        
        time.sleep(0.005)
    
    _set_motors(0, True)
    time.sleep(0.1)
    
    result = angle if clockwise else -angle
    print(f"Done! Turned {result:.1f} deg (error: {degrees - result:.1f} deg)")
    return result


def stop():
    if _raven:
        _set_motors(0, True)


if __name__ == "__main__":
    print("=== Turn Test ===\n")
    
    while True:
        try:
            cmd = input("Degrees (or 'q'): ").strip().lower()
            if cmd == 'q':
                break
            turn(float(cmd))
        except ValueError:
            print("Enter a number or 'q'")
        except KeyboardInterrupt:
            stop()
            break
    
    stop()
