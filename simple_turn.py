"""
Simple Turn Function using BMI270 IMU
=====================================

Drop-in function to turn your robot precisely.
Just call: turn(degrees)

Example:
    from simple_turn import turn
    
    turn(360)   # Turn 360° clockwise
    turn(-90)   # Turn 90° counter-clockwise
    turn(180)   # Turn 180° clockwise
"""

import time
from raven import Raven
from bmi270.BMI270 import BMI270

# ============================================================================
# CONFIGURATION - Edit these for your robot!
# ============================================================================

LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1

MAX_SPEED = 40      # Maximum motor speed (0-100)
MIN_SPEED = 15      # Minimum speed to overcome friction

# Motor direction fixes:
INVERT_TURN_DIRECTION = False
INVERT_RIGHT_MOTOR = True

# ============================================================================
# Global State (initialized on first use)
# ============================================================================

_raven = None
_imu = None
_gyro_bias = 0.0


def _init():
    """Initialize hardware (called automatically on first turn)."""
    global _raven, _imu, _gyro_bias
    
    if _raven is not None:
        return  # Already initialized
    
    print("Initializing turn controller...")
    
    # Initialize Raven
    _raven = Raven()
    for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
        _raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
        _raven.set_motor_torque_factor(motor, 100)
        _raven.set_motor_speed_factor(motor, 0)
    
    # Initialize IMU with proper config loading
    print("Initializing BMI270...")
    _imu = BMI270(i2c_addr=0x68)
    _imu.load_config_file()
    _imu.enable_gyr()
    _imu.set_gyr_range(1000)  # +/- 1000 deg/s
    _imu.set_gyr_odr(200)     # 200 Hz
    
    # Calibrate gyro bias
    print("Calibrating gyro (hold still)...")
    time.sleep(0.1)  # Let gyro settle
    total = 0
    for _ in range(100):
        gyro = _imu.get_gyr_data()
        total += gyro[2]  # GZ axis
        time.sleep(0.005)
    _gyro_bias = total / 100
    print(f"Gyro Z bias: {_gyro_bias:.2f} deg/s")
    print("Ready!")


def _set_motors(speed, clockwise):
    """Set motor speeds for turning."""
    speed = max(0, min(100, abs(speed)))
    cw = clockwise != INVERT_TURN_DIRECTION
    
    if speed == 0:
        _raven.set_motor_speed_factor(LEFT_MOTOR, 0)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, 0)
    elif cw:
        # Clockwise: left forward, right backward
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=(not INVERT_RIGHT_MOTOR))
    else:
        # Counter-clockwise: left backward, right forward
        _raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=INVERT_RIGHT_MOTOR)


# ============================================================================
# Main Turn Function
# ============================================================================

def turn(degrees, timeout=10.0):
    """
    Turn the robot by the specified number of degrees.
    
    Args:
        degrees: Angle to turn. Positive = clockwise, negative = counter-clockwise.
        timeout: Maximum seconds to complete turn (default 10).
        
    Returns:
        Actual degrees turned.
    """
    _init()  # Initialize on first call
    
    if degrees == 0:
        return 0.0
    
    clockwise = degrees > 0
    target = abs(degrees)
    
    print(f"Turning {degrees}°...")
    
    # Control parameters
    kp = 2.0              # Proportional gain
    tolerance = 1.5       # Acceptable error (degrees)
    
    # State
    angle = 0.0
    last_time = time.monotonic()
    start_time = last_time
    
    while True:
        # Read gyro Z axis and calculate dt
        gyro = _imu.get_gyr_data()
        gz = gyro[2] - _gyro_bias
        
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        
        # Integrate gyro to get angle
        # Adjust sign based on your IMU orientation
        delta = gz * dt
        if not clockwise:
            delta = -delta
        angle += delta
        
        # Calculate error
        error = target - angle
        
        # Check if done
        if error <= tolerance:
            _set_motors(0, clockwise)
            break
            
        # Check timeout
        if now - start_time > timeout:
            print(f"Timeout at {angle:.1f}°")
            _set_motors(0, clockwise)
            break
        
        # Proportional control
        speed = kp * error
        speed = max(MIN_SPEED, min(MAX_SPEED, speed))
        
        # If overshot, reverse slowly
        if error < 0:
            _set_motors(MIN_SPEED, not clockwise)
        else:
            _set_motors(speed, clockwise)
        
        time.sleep(0.005)  # ~200Hz loop
    
    _set_motors(0, True)
    time.sleep(0.1)
    
    result = angle if clockwise else -angle
    print(f"Done! Turned {result:.1f}° (error: {degrees - result:.1f}°)")
    return result


def turn_360(clockwise=True):
    """Turn exactly 360 degrees."""
    return turn(360 if clockwise else -360)


def stop():
    """Stop all motors."""
    if _raven:
        _set_motors(0, True)


# ============================================================================
# Test
# ============================================================================

if __name__ == "__main__":
    print("=== Simple Turn Test ===\n")
    
    while True:
        try:
            cmd = input("Turn degrees (or 'q' to quit): ").strip().lower()
            
            if cmd == 'q':
                break
            
            degrees = float(cmd)
            turn(degrees)
            
        except ValueError:
            print("Please enter a number or 'q'")
        except KeyboardInterrupt:
            stop()
            print("\nStopped.")
            break
    
    stop()
    print("Done!")
