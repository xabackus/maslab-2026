"""
IMU Accuracy Comparison Test
Compares BMI270 (gyro integration) vs BNO085 (sensor fusion) for turning accuracy.
"""

import time
import board
import busio
from math import sqrt, atan2, pi
from smbus2 import SMBus
from raven import Raven
from bmi270.BMI270 import BMI270
from adafruit_bno08x.i2c import BNO08X_I2C
from adafruit_bno08x import BNO_REPORT_ROTATION_VECTOR

# Motor configuration
LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1
INVERT_RIGHT_MOTOR = True

# Turn parameters
TURN_MAX_SPEED = 40
TURN_MIN_SPEED = 10
TURN_KP = 0.5
BMI270_GYRO_SENSITIVITY = 16.384

# Global state
_bmi270 = None
_bno085 = None
_raven = None
_gyro_bias = 0
_initialized = False


def _init():
    """Initialize both IMUs and motor controller."""
    global _bmi270, _bno085, _raven, _gyro_bias, _initialized
    if _initialized:
        return
    
    # Init BMI270
    print("Initializing BMI270...")
    bus = SMBus(1)
    bus.write_byte_data(0x68, 0x7E, 0xB6)
    time.sleep(0.1)
    bus.write_byte_data(0x68, 0x7C, 0x00)
    time.sleep(0.01)
    bus.close()
    
    _bmi270 = BMI270(i2c_addr=0x68)
    _bmi270.load_config_file()
    _bmi270.enable_gyr()
    
    # Calibrate BMI270 gyro
    print("Calibrating BMI270 gyro...")
    total = 0
    for _ in range(100):
        total += _bmi270.get_raw_gyr_data()[2]
        time.sleep(0.005)
    _gyro_bias = total / 100
    
    # Init BNO085
    print("Initializing BNO085...")
    i2c = busio.I2C(board.SCL, board.SDA, frequency=800000)
    _bno085 = BNO08X_I2C(i2c)
    _bno085.enable_feature(BNO_REPORT_ROTATION_VECTOR)
    time.sleep(0.1)
    
    # Init Raven motor controller
    _raven = Raven()
    for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
        _raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
        _raven.set_motor_torque_factor(motor, 100)
        _raven.set_motor_speed_factor(motor, 0)
    
    _initialized = True
    print("Ready!\n")


def _stop_motors():
    _raven.set_motor_speed_factor(LEFT_MOTOR, 0)
    _raven.set_motor_speed_factor(RIGHT_MOTOR, 0)


def _set_turn_motors_balanced(speed, clockwise):
    """
    Set motors for turning in place with encoder balancing.
    Adjusts individual wheel speeds to minimize translational drift.
    """
    speed = max(0, min(100, abs(speed)))
    if speed == 0:
        _stop_motors()
        return
    
    # Read encoder counts
    left_counts = abs(_raven.get_motor_encoder(LEFT_MOTOR))
    right_counts = abs(_raven.get_motor_encoder(RIGHT_MOTOR))
    
    # Calculate imbalance and correction
    diff = left_counts - right_counts
    correction = diff * 0.01  # Small correction factor
    correction = max(-5, min(5, correction))  # Limit correction
    
    left_speed = speed - correction
    right_speed = speed + correction
    
    # Clamp speeds
    left_speed = max(0, min(100, left_speed))
    right_speed = max(0, min(100, right_speed))
    
    if clockwise:
        _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=INVERT_RIGHT_MOTOR)
    else:
        _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=False)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=not INVERT_RIGHT_MOTOR)


def _get_bno085_heading():
    """Get BNO085 heading in degrees (0-360, clockwise)."""
    quat_i, quat_j, quat_k, quat_real = _bno085.quaternion
    
    norm = sqrt(quat_real**2 + quat_i**2 + quat_j**2 + quat_k**2)
    qw = quat_real / norm
    qx = quat_i / norm
    qy = quat_j / norm
    qz = quat_k / norm
    
    t3 = 2.0 * (qw * qz + qx * qy)
    t4 = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw_raw = atan2(t3, t4) * 180.0 / pi
    
    if yaw_raw > 0:
        return 360 - yaw_raw
    else:
        return abs(yaw_raw)


def _get_bno085_rotation(start_heading, current_heading):
    """Calculate rotation from BNO085 headings. Positive = CCW, negative = CW."""
    diff = current_heading - start_heading
    while diff > 180:
        diff -= 360
    while diff < -180:
        diff += 360
    return -diff


def turn_and_compare(degrees):
    """
    Turn the robot and measure with both IMUs simultaneously.
    Uses BNO085 for control loop (more accurate), records both IMU readings.
    
    Returns (bmi270_angle, bno085_angle)
    """
    _init()
    
    if degrees == 0:
        return 0.0, 0.0
    
    # Reset encoders for balanced turning
    _raven.set_motor_encoder(LEFT_MOTOR, 0)
    _raven.set_motor_encoder(RIGHT_MOTOR, 0)
    
    clockwise = degrees < 0
    target = abs(degrees)
    
    # BMI270 state (gyro integration)
    bmi270_angle = 0.0
    last_time = time.monotonic()
    
    # BNO085 state - track cumulative rotation
    last_heading = _get_bno085_heading()
    bno085_cumulative = 0.0
    
    print(f"Turning {'CW' if clockwise else 'CCW'} {target:.1f} deg...")
    
    # Main turn - stop a bit early to account for momentum
    stopping_threshold = target - 3.0  # Stop 3 degrees early
    
    while True:
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        
        # Update BMI270
        raw = _bmi270.get_raw_gyr_data()
        gz_dps = (raw[2] - _gyro_bias) / BMI270_GYRO_SENSITIVITY
        bmi270_angle += abs(gz_dps) * dt
        
        # Update BNO085 cumulative
        current_heading = _get_bno085_heading()
        delta = _get_bno085_rotation(last_heading, current_heading)
        bno085_cumulative += delta
        last_heading = current_heading
        
        progress = abs(bno085_cumulative)
        
        if progress >= stopping_threshold:
            break
        
        error = target - progress
        speed = max(TURN_MIN_SPEED, min(TURN_MAX_SPEED, error * 1.0))  # Higher Kp for faster slowdown
        _set_turn_motors_balanced(speed, clockwise)
        
        time.sleep(0.01)
    
    _stop_motors()
    time.sleep(0.3)  # Let momentum settle
    
    # Update readings after settling
    current_heading = _get_bno085_heading()
    delta = _get_bno085_rotation(last_heading, current_heading)
    bno085_cumulative += delta
    last_heading = current_heading
    
    # Fine correction phase - very gentle
    CORRECTION_SPEED = 8  # Very slow
    TOLERANCE = 2.0  # Accept within 2 degrees
    
    correction_attempts = 0
    max_attempts = 3
    
    while correction_attempts < max_attempts:
        current_heading = _get_bno085_heading()
        delta = _get_bno085_rotation(last_heading, current_heading)
        bno085_cumulative += delta
        last_heading = current_heading
        
        error = target - abs(bno085_cumulative)
        
        if abs(error) <= TOLERANCE:
            break
        
        # Determine correction direction
        if error > 0:
            # Need to turn more in original direction
            correction_cw = clockwise
        else:
            # Overshot - turn back
            correction_cw = not clockwise
        
        # Small correction burst
        _set_turn_motors_balanced(CORRECTION_SPEED, correction_cw)
        time.sleep(0.05)  # Brief pulse
        _stop_motors()
        time.sleep(0.2)   # Let it settle
        
        correction_attempts += 1
    
    # Final readings
    now = time.monotonic()
    dt = now - last_time
    raw = _bmi270.get_raw_gyr_data()
    gz_dps = (raw[2] - _gyro_bias) / BMI270_GYRO_SENSITIVITY
    bmi270_angle += abs(gz_dps) * dt
    
    current_heading = _get_bno085_heading()
    delta = _get_bno085_rotation(last_heading, current_heading)
    bno085_cumulative += delta
    
    # Apply sign convention
    if clockwise:
        bmi270_result = -bmi270_angle
        bno085_result = -abs(bno085_cumulative)
    else:
        bmi270_result = bmi270_angle
        bno085_result = abs(bno085_cumulative)
    
    return bmi270_result, bno085_result


def run_test_suite():
    """Run a series of turns and compare IMU readings."""
    _init()
    
    test_angles = [90, -90, 180, -180, 360, -360, 45, -45]
    results = []
    
    print("=" * 60)
    print("IMU ACCURACY COMPARISON TEST")
    print("=" * 60)
    print()
    
    for target in test_angles:
        input(f"Press Enter to turn {target} deg...")
        
        bmi270, bno085 = turn_and_compare(target)
        
        bmi270_error = bmi270 - target
        bno085_error = bno085 - target
        
        results.append({
            'target': target,
            'bmi270': bmi270,
            'bno085': bno085,
            'bmi270_error': bmi270_error,
            'bno085_error': bno085_error
        })
        
        print(f"\n  Target:     {target:>7.1f} deg")
        print(f"  BMI270:     {bmi270:>7.1f} deg (error: {bmi270_error:>+6.1f})")
        print(f"  BNO085:     {bno085:>7.1f} deg (error: {bno085_error:>+6.1f})")
        print()
    
    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print()
    print(f"{'Target':>8} {'BMI270':>10} {'BNO085':>10} {'BMI270 Err':>12} {'BNO085 Err':>12}")
    print("-" * 60)
    
    bmi270_total_error = 0
    bno085_total_error = 0
    
    for r in results:
        print(f"{r['target']:>8.1f} {r['bmi270']:>10.1f} {r['bno085']:>10.1f} {r['bmi270_error']:>+12.1f} {r['bno085_error']:>+12.1f}")
        bmi270_total_error += abs(r['bmi270_error'])
        bno085_total_error += abs(r['bno085_error'])
    
    print("-" * 60)
    print(f"Mean Absolute Error:")
    print(f"  BMI270: {bmi270_total_error / len(results):.2f} deg")
    print(f"  BNO085: {bno085_total_error / len(results):.2f} deg")
    print()
    
    return results


def single_test():
    """Run a single turn test."""
    _init()
    
    try:
        target = float(input("Enter target angle (+ for CCW, - for CW): "))
    except ValueError:
        print("Invalid input")
        return
    
    bmi270, bno085 = turn_and_compare(target)
    
    print(f"\nResults for {target} deg turn:")
    print(f"  BMI270: {bmi270:.1f} deg (error: {bmi270 - target:+.1f})")
    print(f"  BNO085: {bno085:.1f} deg (error: {bno085 - target:+.1f})")


if __name__ == "__main__":
    print("IMU Comparison Test")
    print("Commands:")
    print("  s - Single turn test")
    print("  f - Full test suite")
    print("  q - Quit")
    print()
    
    while True:
        try:
            cmd = input("> ").strip().lower()
            
            if cmd == 'q':
                break
            elif cmd == 's':
                single_test()
            elif cmd == 'f':
                run_test_suite()
            else:
                print("Unknown command. Use 's', 'f', or 'q'.")
        except KeyboardInterrupt:
            break
    
    _stop_motors()
    print("Done!")
