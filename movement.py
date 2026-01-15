"""
Robot Movement Control (Imperial Units)
- move(distance_inches): Move forward (positive) or backward (negative)
- turn(degrees): Turn counter-clockwise (positive) or clockwise (negative)
"""

import time
import math
import board
import busio
from math import sqrt, atan2, pi
from raven import Raven
from adafruit_bno08x.i2c import BNO08X_I2C
from adafruit_bno08x import BNO_REPORT_ROTATION_VECTOR

# Motor configuration
LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1
INVERT_RIGHT_MOTOR = True

# Turn parameters
TURN_MAX_SPEED = 40
TURN_MIN_SPEED = 15
TURN_KP = 0.5

# Move parameters (encoder-based)
MOVE_MAX_SPEED = 40
MOVE_MIN_SPEED = 15
MOVE_KP = 0.8  # Adjusted for inches
HEADING_KP = 0.02  # Encoder-based heading correction gain

# Wheel/encoder specs
WHEEL_DIAMETER_INCHES = 3.875  # 3 7/8 inches
WHEEL_CIRCUMFERENCE_INCHES = math.pi * WHEEL_DIAMETER_INCHES  # ~12.17 inches
ENCODER_COUNTS_PER_REV = 3200  # 50:1 gear ratio * 64 CPR encoder

# Counts per inch
COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / WHEEL_CIRCUMFERENCE_INCHES  # ~262.9 counts/inch

# Global state
_imu = None
_raven = None
_initialized = False


def _init():
    """Initialize IMU and motor controller."""
    global _imu, _raven, _initialized
    if _initialized:
        return
    
    # Init BNO085 IMU
    print("Initializing BNO085...")
    i2c = busio.I2C(board.SCL, board.SDA, frequency=800000)
    _imu = BNO08X_I2C(i2c)
    _imu.enable_feature(BNO_REPORT_ROTATION_VECTOR)
    
    # Wait for first reading
    time.sleep(0.1)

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


def _get_heading():
    """Get current heading in degrees (0-360, clockwise)."""
    quat_i, quat_j, quat_k, quat_real = _imu.quaternion
    
    # Normalize quaternion
    norm = sqrt(quat_real**2 + quat_i**2 + quat_j**2 + quat_k**2)
    qw = quat_real / norm
    qx = quat_i / norm
    qy = quat_j / norm
    qz = quat_k / norm
    
    # Calculate yaw from quaternion
    t3 = 2.0 * (qw * qz + qx * qy)
    t4 = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw_raw = atan2(t3, t4) * 180.0 / pi
    
    # Convert to 0-360 clockwise
    if yaw_raw > 0:
        return 360 - yaw_raw
    else:
        return abs(yaw_raw)


def _get_rotation(start_heading, current_heading):
    """
    Calculate rotation from start to current heading.
    Returns degrees: positive = CCW, negative = CW.
    """
    diff = current_heading - start_heading
    # Normalize to -180 to 180
    while diff > 180:
        diff -= 360
    while diff < -180:
        diff += 360
    # Negate because heading is clockwise (CW = increasing heading)
    return -diff


def _set_turn_motors(speed, clockwise):
    """Set motors for turning in place."""
    speed = max(0, min(100, abs(speed)))
    if speed == 0:
        _stop_motors()
    elif clockwise:
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=INVERT_RIGHT_MOTOR)
    else:
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=not INVERT_RIGHT_MOTOR)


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
        _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=not INVERT_RIGHT_MOTOR)
    else:
        _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=False)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=INVERT_RIGHT_MOTOR)


def turn(degrees):
    """
    Turn the robot by specified degrees.
    Positive = counter-clockwise, negative = clockwise.
    Uses BNO085 absolute heading for accurate turning.
    
    Returns actual angle turned.
    """
    _init()
    
    if degrees == 0:
        return 0.0
    
    clockwise = degrees < 0
    target = abs(degrees)
    
    start_heading = _get_heading()
    
    print(f"Turning {'CW' if clockwise else 'CCW'} {target:.1f} deg...")

    while True:
        rotation = _get_rotation(start_heading, _get_heading())
        
        # rotation is positive for CCW, negative for CW
        # Check if we're turning in the right direction and have reached target
        if clockwise:
            angle = -rotation  # CW rotation should give positive progress
        else:
            angle = rotation   # CCW rotation should give positive progress
        
        if angle >= target:
            break
        
        error = target - angle
        speed = max(TURN_MIN_SPEED, min(TURN_MAX_SPEED, error * TURN_KP))
        _set_turn_motors(speed, clockwise)
        
        time.sleep(0.01)

    _stop_motors()
    
    actual = _get_rotation(start_heading, _get_heading())
    print(f"Done! Turned {actual:.1f} deg")
    return actual


def move(distance_inches):
    """
    Move the robot by specified distance in inches.
    Positive = forward, negative = backward.
    Uses wheel encoders for distance and heading correction.
    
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
    
    print(f"Moving {'forward' if forward else 'backward'} {target_inches:.1f} in...")
    
    while True:
        # Read encoders
        left_counts = abs(_raven.get_motor_encoder(LEFT_MOTOR))
        right_counts = abs(_raven.get_motor_encoder(RIGHT_MOTOR))
        avg_counts = (left_counts + right_counts) / 2
        
        if avg_counts >= target_counts:
            break
        
        # Calculate distance error and speed
        error_counts = target_counts - avg_counts
        error_inches = error_counts / COUNTS_PER_INCH
        speed = max(MOVE_MIN_SPEED, min(MOVE_MAX_SPEED, error_inches * MOVE_KP))
        
        # Encoder-based heading correction
        # If right > left, robot drifted CCW, need to speed up left (positive correction)
        # If left > right, robot drifted CW, need to speed up right (negative correction)
        encoder_diff = right_counts - left_counts
        correction = encoder_diff * HEADING_KP
        
        _set_drive_motors(speed, forward, correction)
        
        time.sleep(0.01)
    
    _stop_motors()
    
    # Calculate actual distance
    left_counts = abs(_raven.get_motor_encoder(LEFT_MOTOR))
    right_counts = abs(_raven.get_motor_encoder(RIGHT_MOTOR))
    actual_inches = ((left_counts + right_counts) / 2) / COUNTS_PER_INCH
    
    if not forward:
        actual_inches = -actual_inches
    
    encoder_diff = right_counts - left_counts
    print(f"Done! Moved {actual_inches:.1f} in (encoder diff: {encoder_diff:.0f} counts)")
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
