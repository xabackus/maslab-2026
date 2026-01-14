"""
Robot Movement Control (Imperial Units)
- move(distance_inches): Move forward (positive) or backward (negative)
- turn(degrees): Turn counter-clockwise (positive) or clockwise (negative)
"""

import time
import math
from smbus2 import SMBus
from raven import Raven
from bmi270.BMI270 import BMI270

# Motor configuration
LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1
INVERT_RIGHT_MOTOR = True

# Turn parameters (gyro-based)
TURN_MAX_SPEED = 40
TURN_MIN_SPEED = 15
TURN_KP = 0.5
GYRO_SENSITIVITY = 16.384

# Move parameters (encoder-based)
MOVE_MAX_SPEED = 40
MOVE_MIN_SPEED = 15
MOVE_KP = 0.8  # Adjusted for inches
HEADING_KP = 2.0  # Heading correction gain (adjust if over/under-correcting)

# Wheel/encoder specs
WHEEL_DIAMETER_INCHES = 3.875  # 3 7/8 inches
WHEEL_CIRCUMFERENCE_INCHES = math.pi * WHEEL_DIAMETER_INCHES  # ~12.17 inches
ENCODER_COUNTS_PER_REV = 3200  # 50:1 gear ratio * 64 CPR encoder

# Counts per inch
COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / WHEEL_CIRCUMFERENCE_INCHES  # ~262.9 counts/inch

# Global state
_imu = None
_raven = None
_gyro_bias = 0
_initialized = False


def _init():
    """Initialize IMU and motor controller."""
    global _imu, _raven, _gyro_bias, _initialized
    if _initialized:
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

    # Calibrate gyro
    print("Calibrating gyro...")
    total = 0
    for _ in range(100):
        total += _imu.get_raw_gyr_data()[2]
        time.sleep(0.005)
    _gyro_bias = total / 100

    # Init Raven motor controller
    _raven = Raven()
    for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
        _raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
        _raven.set_motor_torque_factor(motor, 100)
        _raven.set_motor_speed_factor(motor, 0)
    
    _initialized = True
    print("Ready!")


def _stop_motors():
    """Stop both motors."""
    _raven.set_motor_speed_factor(LEFT_MOTOR, 0)
    _raven.set_motor_speed_factor(RIGHT_MOTOR, 0)


def _set_turn_motors(speed, clockwise):
    """Set motors for turning in place."""
    speed = max(0, min(100, abs(speed)))
    if speed == 0:
        _stop_motors()
    elif clockwise:
        # Left forward, right backward (with inversion)
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=not INVERT_RIGHT_MOTOR)
    else:
        # Left backward, right forward (with inversion)
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=INVERT_RIGHT_MOTOR)


def _set_drive_motors(speed, forward, correction=0):
    """
    Set motors for driving straight.
    correction: positive = turn right (add to left, subtract from right)
                negative = turn left (subtract from left, add to right)
    """
    speed = max(0, min(100, abs(speed)))
    if speed == 0:
        _stop_motors()
        return
    
    # Apply differential correction for heading
    left_speed = speed + correction
    right_speed = speed - correction
    
    # Clamp speeds
    left_speed = max(0, min(100, left_speed))
    right_speed = max(0, min(100, right_speed))
    
    if forward:
        # Both motors forward
        _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=False)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=INVERT_RIGHT_MOTOR)
    else:
        # Both motors backward
        _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=not INVERT_RIGHT_MOTOR)


def turn(degrees):
    """
    Turn the robot by specified degrees.
    Positive = counter-clockwise, negative = clockwise.
    Uses gyroscope for accurate turning.
    
    Returns actual angle turned.
    """
    _init()
    
    if degrees == 0:
        return 0.0
    
    # Positive degrees = counter-clockwise, so clockwise = (degrees < 0)
    clockwise = degrees < 0
    target = abs(degrees)
    angle = 0.0
    last_time = time.monotonic()

    print(f"Turning {'CW' if clockwise else 'CCW'} {target:.1f} deg...")

    while angle < target:
        raw = _imu.get_raw_gyr_data()
        gz_dps = (raw[2] - _gyro_bias) / GYRO_SENSITIVITY
        
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        
        angle += abs(gz_dps) * dt
        
        error = target - angle
        speed = max(TURN_MIN_SPEED, min(TURN_MAX_SPEED, error * TURN_KP))
        _set_turn_motors(speed, clockwise)
        
        time.sleep(0.01)

    _stop_motors()
    
    actual = -angle if clockwise else angle
    print(f"Done! Turned {actual:.1f} deg")
    return actual


def move(distance_inches):
    """
    Move the robot by specified distance in inches.
    Positive = forward, negative = backward.
    Uses wheel encoders for accurate distance.
    Uses gyroscope for heading correction to drive straight.
    
    Returns actual distance moved in inches.
    """
    _init()
    
    if distance_inches == 0:
        return 0.0
    
    forward = distance_inches > 0
    target_inches = abs(distance_inches)
    target_counts = target_inches * COUNTS_PER_INCH
    
    # Reset encoders
    _raven.set_motor_encoder(LEFT_MOTOR, 0)
    _raven.set_motor_encoder(RIGHT_MOTOR, 0)
    
    # Track heading for correction
    heading = 0.0
    last_time = time.monotonic()
    
    print(f"Moving {'forward' if forward else 'backward'} {target_inches:.1f} in...")
    
    while True:
        # Read encoders (average of both wheels)
        left_counts = abs(_raven.get_motor_encoder(LEFT_MOTOR))
        right_counts = abs(_raven.get_motor_encoder(RIGHT_MOTOR))
        avg_counts = (left_counts + right_counts) / 2
        
        if avg_counts >= target_counts:
            break
        
        # Update heading from gyro
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        
        raw = _imu.get_raw_gyr_data()
        gz_dps = (raw[2] - _gyro_bias) / GYRO_SENSITIVITY
        heading += gz_dps * dt
        
        # Calculate distance error and speed
        error_counts = target_counts - avg_counts
        error_inches = error_counts / COUNTS_PER_INCH
        speed = max(MOVE_MIN_SPEED, min(MOVE_MAX_SPEED, error_inches * MOVE_KP))
        
        # Calculate heading correction
        # If heading > 0 (drifting CCW), we need to turn right (positive correction)
        # If heading < 0 (drifting CW), we need to turn left (negative correction)
        correction = -heading * HEADING_KP
        
        _set_drive_motors(speed, forward, correction)
        
        time.sleep(0.01)
    
    _stop_motors()
    
    # Calculate actual distance
    left_counts = abs(_raven.get_motor_encoder(LEFT_MOTOR))
    right_counts = abs(_raven.get_motor_encoder(RIGHT_MOTOR))
    actual_inches = ((left_counts + right_counts) / 2) / COUNTS_PER_INCH
    
    if not forward:
        actual_inches = -actual_inches
    
    print(f"Done! Moved {actual_inches:.1f} in (heading drift: {heading:.1f} deg)")
    return actual_inches


def stop():
    """Emergency stop."""
    if _raven:
        _stop_motors()


if __name__ == "__main__":
    print("Robot Movement Control (Imperial)")
    print("Commands:")
    print("  m <inches>   - Move forward (+) or backward (-)")
    print("  t <degrees>  - Turn CCW (+) or CW (-)")
    print("  q            - Quit")
    print()
    
    while True:
        try:
            cmd = input("> ").strip().lower()
            
            if cmd == 'q':
                break
            
            parts = cmd.split()
            if len(parts) != 2:
                print("Usage: m <inches> or t <degrees>")
                continue
            
            action, value = parts[0], float(parts[1])
            
            if action == 'm':
                move(value)
            elif action == 't':
                turn(value)
            else:
                print("Unknown command. Use 'm' for move, 't' for turn.")
                
        except ValueError:
            print("Enter a valid number")
        except KeyboardInterrupt:
            break
    
    stop()
    print("Goodbye!")
