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
import board
import busio
from raven import Raven

# ============================================================================
# CONFIGURATION - Edit these for your robot!
# ============================================================================

LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1

MAX_SPEED = 40      # Maximum motor speed (0-100)
MIN_SPEED = 15      # Minimum speed to overcome friction

# Motor direction fixes:
# Set True if robot turns opposite to expected direction
INVERT_TURN_DIRECTION = False

# Set True if robot drives straight instead of turning
# (This means your motors are mounted as mirror images, which is normal)
INVERT_RIGHT_MOTOR = True

# ============================================================================
# BMI270 Minimal Driver
# ============================================================================

class BMI270:
    def __init__(self, i2c, address=0x68):
        self.i2c = i2c
        self.address = address
        self.sensitivity = 32.768  # LSB per °/s for ±1000°/s range
        
        # Check chip ID
        chip_id = self._read(0x00)
        if chip_id != 0x24:
            raise RuntimeError(f"BMI270 not found (got 0x{chip_id:02X})")
        
        # Initialize
        self._write(0x7E, 0xB6)  # Soft reset
        time.sleep(0.05)
        self._write(0x7C, 0x00)  # Disable power save
        time.sleep(0.001)
        self._write(0x59, 0x00)  # Prepare config
        time.sleep(0.001)
        self._write(0x59, 0x01)  # Start init
        time.sleep(0.15)
        self._write(0x42, 0x29)  # Gyro: 200Hz, normal mode
        self._write(0x43, 0x01)  # Gyro: ±1000°/s
        self._write(0x7D, 0x02)  # Enable gyro
        time.sleep(0.05)
        
    def _read(self, reg):
        result = bytearray(1)
        self.i2c.writeto_then_readfrom(self.address, bytes([reg]), result)
        return result[0]
    
    def _write(self, reg, val):
        self.i2c.writeto(self.address, bytes([reg, val]))
    
    def gyro_z(self):
        """Read Z-axis angular velocity in °/s"""
        data = bytearray(2)
        self.i2c.writeto_then_readfrom(self.address, bytes([0x16]), data)
        raw = int.from_bytes(data, 'little', signed=True)
        return raw / self.sensitivity


# ============================================================================
# Global State (initialized on first use)
# ============================================================================

_raven = None
_imu = None
_i2c = None
_gyro_bias = 0.0


def _init():
    """Initialize hardware (called automatically on first turn)."""
    global _raven, _imu, _i2c, _gyro_bias
    
    if _raven is not None:
        return  # Already initialized
    
    print("Initializing turn controller...")
    
    # Initialize Raven
    _raven = Raven()
    for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
        _raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
        _raven.set_motor_torque_factor(motor, 100)
        _raven.set_motor_speed_factor(motor, 0)
    
    # Initialize IMU
    _i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)
    while not _i2c.try_lock():
        pass
    _i2c.unlock()
    
    _imu = BMI270(_i2c)
    
    # Calibrate gyro bias
    print("Calibrating gyro (hold still)...")
    total = 0
    for _ in range(100):
        total += _imu.gyro_z()
        time.sleep(0.005)
    _gyro_bias = total / 100
    print(f"Gyro bias: {_gyro_bias:.2f}°/s")
    print("Ready!")


def _set_motors(speed, clockwise):
    """Set motor speeds for turning."""
    speed = max(0, min(100, abs(speed)))
    cw = clockwise != INVERT_TURN_DIRECTION  # Apply direction inversion
    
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
        
    Example:
        turn(360)   # Full rotation clockwise
        turn(-90)   # Quarter turn counter-clockwise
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
        # Read gyro and calculate dt
        gz = _imu.gyro_z() - _gyro_bias
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        
        # Integrate gyro to get angle
        # Gyro positive = CCW (right-hand rule), we want positive = CW
        delta = -gz * dt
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
