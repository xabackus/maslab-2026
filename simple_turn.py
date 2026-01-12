"""
Precise Turn Controller using SparkFun BMI270 IMU

Uses gyroscope feedback for accurate rotation control.
Wheel spacing doesn't matter - we measure actual rotation directly!

The BMI270's gyroscope gives angular velocity (°/s) which we integrate
to track total rotation. A feedback controller adjusts motor speed
to hit the target angle precisely.
"""

import time
import board
import busio
from raven import Raven

# ============================================================================
# CONFIGURATION
# ============================================================================

# Motor channels - adjust for your wiring
LEFT_MOTOR = Raven.MotorChannel.CH1
RIGHT_MOTOR = Raven.MotorChannel.CH2

# If your robot turns the wrong direction, flip this
INVERT_TURN_DIRECTION = False

INVERT_RIGHT_MOTOR = False

# Motor speed limits (0-100)
MAX_SPEED = 50      # Maximum turning speed
MIN_SPEED = 12      # Minimum speed (must overcome static friction)

# Control loop frequency
LOOP_RATE_HZ = 200  # How fast we read the gyro and update motors

# BMI270 I2C address (default is 0x68, alternate is 0x69)
BMI270_ADDRESS = 0x68


# ============================================================================
# BMI270 DRIVER (Minimal implementation for gyroscope)
# ============================================================================

class BMI270:
    """
    Minimal BMI270 driver for reading gyroscope data.
    """
    
    # Register addresses
    REG_CHIP_ID = 0x00
    REG_GYR_X_LSB = 0x12
    REG_CMD = 0x7E
    REG_PWR_CTRL = 0x7D
    REG_PWR_CONF = 0x7C
    REG_GYR_CONF = 0x42
    REG_GYR_RANGE = 0x43
    REG_INIT_CTRL = 0x59
    REG_INIT_DATA = 0x5E
    REG_INTERNAL_STATUS = 0x21
    
    # Gyroscope range settings (degrees per second)
    GYR_RANGE_2000 = 0x00  # ±2000 °/s
    GYR_RANGE_1000 = 0x01  # ±1000 °/s
    GYR_RANGE_500 = 0x02   # ±500 °/s
    GYR_RANGE_250 = 0x03   # ±250 °/s
    GYR_RANGE_125 = 0x04   # ±125 °/s
    
    # Sensitivity (LSB per °/s) for each range
    GYR_SENSITIVITY = {
        0x00: 16.384,   # 2000 °/s
        0x01: 32.768,   # 1000 °/s
        0x02: 65.536,   # 500 °/s
        0x03: 131.072,  # 250 °/s
        0x04: 262.144,  # 125 °/s
    }
    
    def __init__(self, i2c, address=0x68):
        self.i2c = i2c
        self.address = address
        self.gyr_sensitivity = self.GYR_SENSITIVITY[self.GYR_RANGE_1000]
        
        # Verify chip ID
        chip_id = self._read_byte(self.REG_CHIP_ID)
        if chip_id != 0x24:
            raise RuntimeError(f"BMI270 not found. Got chip ID: 0x{chip_id:02X}, expected 0x24")
        
        print(f"BMI270 found at address 0x{address:02X}")
        
        # Initialize the sensor
        self._initialize()
        
    def _read_byte(self, reg):
        """Read a single byte from register."""
        result = bytearray(1)
        self.i2c.writeto_then_readfrom(self.address, bytes([reg]), result)
        return result[0]
    
    def _read_bytes(self, reg, length):
        """Read multiple bytes starting from register."""
        result = bytearray(length)
        self.i2c.writeto_then_readfrom(self.address, bytes([reg]), result)
        return result
    
    def _write_byte(self, reg, value):
        """Write a single byte to register."""
        self.i2c.writeto(self.address, bytes([reg, value]))
        
    def _initialize(self):
        """Initialize BMI270 for gyroscope readings."""
        # Soft reset
        self._write_byte(self.REG_CMD, 0xB6)
        time.sleep(0.05)
        
        # Disable advanced power save
        self._write_byte(self.REG_PWR_CONF, 0x00)
        time.sleep(0.001)
        
        # Load config file (BMI270 requires initialization)
        # For basic operation, we can use a simplified init
        self._write_byte(self.REG_INIT_CTRL, 0x00)
        time.sleep(0.001)
        
        # BMI270 requires loading a config blob for full functionality
        # For gyro-only operation, we'll try a simplified approach
        self._load_config()
        
        # Configure gyroscope: 200Hz ODR, normal mode
        # ODR = 200Hz (0x09), normal filter (0x20)
        self._write_byte(self.REG_GYR_CONF, 0x29)
        
        # Set gyroscope range to ±1000 °/s (good for robot turning)
        self._write_byte(self.REG_GYR_RANGE, self.GYR_RANGE_1000)
        self.gyr_sensitivity = self.GYR_SENSITIVITY[self.GYR_RANGE_1000]
        
        # Enable gyroscope
        self._write_byte(self.REG_PWR_CTRL, 0x02)
        time.sleep(0.05)
        
        print("BMI270 initialized - gyroscope enabled")
        
    def _load_config(self):
        """
        Load BMI270 configuration.
        The BMI270 requires a config file to be loaded for proper operation.
        This is a minimal initialization - full config loading may be needed
        for production use.
        """
        # Prepare for config load
        self._write_byte(self.REG_INIT_CTRL, 0x00)
        time.sleep(0.001)
        
        # The BMI270 technically needs a ~8KB config blob loaded
        # For basic gyro readings, we'll try without full config
        # If this doesn't work, we need the full config file
        
        # Complete init
        self._write_byte(self.REG_INIT_CTRL, 0x01)
        time.sleep(0.15)  # Wait for initialization
        
        # Check initialization status
        status = self._read_byte(self.REG_INTERNAL_STATUS)
        if status & 0x01:
            print("BMI270 config loaded successfully")
        else:
            print(f"Warning: BMI270 init status = 0x{status:02X} (may need full config)")
    
    def read_gyro(self):
        """
        Read gyroscope data.
        Returns: (gx, gy, gz) in degrees per second
        """
        # Read 6 bytes: GYR_X_LSB through GYR_Z_MSB
        data = self._read_bytes(self.REG_GYR_X_LSB, 6)
        
        # Convert to signed 16-bit values
        gx_raw = int.from_bytes(data[0:2], 'little', signed=True)
        gy_raw = int.from_bytes(data[2:4], 'little', signed=True)
        gz_raw = int.from_bytes(data[4:6], 'little', signed=True)
        
        # Convert to degrees per second
        gx = gx_raw / self.gyr_sensitivity
        gy = gy_raw / self.gyr_sensitivity
        gz = gz_raw / self.gyr_sensitivity
        
        return (gx, gy, gz)
    
    def read_gyro_z(self):
        """Read only Z-axis gyroscope (yaw rate) in degrees per second."""
        # Read just the Z gyro bytes
        data = self._read_bytes(self.REG_GYR_X_LSB + 4, 2)
        gz_raw = int.from_bytes(data, 'little', signed=True)
        return gz_raw / self.gyr_sensitivity


# ============================================================================
# TURN CONTROLLER
# ============================================================================

class TurnController:
    """
    Feedback controller for precise robot turning using IMU.
    """
    
    def __init__(self):
        """Initialize the turn controller with Raven and BMI270."""
        print("Initializing Turn Controller...")
        
        # Initialize Raven motor controller
        self.raven = Raven()
        
        # Initialize I2C and BMI270
        # Note: On Raspberry Pi 5, I2C1 is typically board.SCL and board.SDA
        self.i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)
        
        # Wait for I2C to be ready
        while not self.i2c.try_lock():
            pass
        self.i2c.unlock()
        
        self.imu = BMI270(self.i2c, BMI270_ADDRESS)
        
        # Calibrate gyro bias
        self.gyro_z_bias = self._calibrate_gyro()
        
        # Setup motors in direct mode
        for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
            self.raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
            self.raven.set_motor_torque_factor(motor, 100)
            self.raven.set_motor_speed_factor(motor, 0, reverse=False)
        
        print("Turn Controller ready!")
        
    def _calibrate_gyro(self, samples=100):
        """
        Calibrate gyroscope bias by averaging readings while stationary.
        """
        print("Calibrating gyroscope (keep robot still)...")
        
        total = 0.0
        for _ in range(samples):
            total += self.imu.read_gyro_z()
            time.sleep(0.005)
        
        bias = total / samples
        print(f"Gyro Z bias: {bias:.3f} °/s")
        return bias
    
    def _set_turn_speed(self, speed, clockwise=True):
        """
        Set motors to turn at given speed.
        
        Args:
            speed: Motor speed (0-100)
            clockwise: True for clockwise, False for counter-clockwise
        """
        speed = max(0, min(100, abs(speed)))
        
        # Flip direction if configured
        if INVERT_TURN_DIRECTION:
            clockwise = not clockwise
        
        if speed == 0:
            self.raven.set_motor_speed_factor(LEFT_MOTOR, 0, reverse=False)
            self.raven.set_motor_speed_factor(RIGHT_MOTOR, 0, reverse=False)
        elif clockwise:
            # Clockwise: left forward, right backward
            self.raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
            self.raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=True)
        else:
            # Counter-clockwise: left backward, right forward
            self.raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
            self.raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=False)
    
    def turn(self, degrees, timeout=10.0):
        """
        Turn the robot by a specified number of degrees.
        
        Args:
            degrees: Angle to turn (positive = clockwise, negative = counter-clockwise)
            timeout: Maximum time to complete turn
            
        Returns:
            Actual degrees turned
        """
        if degrees == 0:
            return 0.0
        
        clockwise = degrees > 0
        target_angle = abs(degrees)
        
        print(f"\n{'='*50}")
        print(f"Turning {degrees}° ({'clockwise' if clockwise else 'counter-clockwise'})")
        print(f"{'='*50}")
        
        # Control parameters
        kp = 2.0           # Proportional gain
        angle_tolerance = 1.5  # Acceptable error in degrees
        
        # State variables
        total_angle = 0.0
        last_time = time.monotonic()
        start_time = last_time
        
        dt_target = 1.0 / LOOP_RATE_HZ
        
        while True:
            # Read gyroscope
            gyro_z = self.imu.read_gyro_z() - self.gyro_z_bias
            
            # Calculate dt
            now = time.monotonic()
            dt = now - last_time
            last_time = now
            
            # Integrate angular velocity to get angle
            # Note: gyro_z is positive for counter-clockwise rotation (right-hand rule)
            # We want positive for clockwise, so we negate
            angle_delta = -gyro_z * dt
            
            # If turning counter-clockwise, we want positive angle accumulation
            # for counter-clockwise rotation
            if not clockwise:
                angle_delta = -angle_delta
                
            total_angle += angle_delta
            
            # Calculate error (how far from target)
            error = target_angle - total_angle
            
            # Check if we've reached target
            if error <= angle_tolerance:
                self._set_turn_speed(0)
                break
            
            # Check timeout
            if now - start_time > timeout:
                print(f"Timeout! Reached {total_angle:.1f}° of {target_angle}°")
                self._set_turn_speed(0)
                break
            
            # Calculate motor speed using proportional control
            speed = kp * error
            
            # Apply limits
            speed = max(MIN_SPEED, min(MAX_SPEED, speed))
            
            # Overshoot protection: if we've gone past target, reverse
            if error < 0:
                speed = -MIN_SPEED
            
            # Set motor speed
            self._set_turn_speed(speed, clockwise)
            
            # Debug output (throttled)
            if int((now - start_time) * 10) % 5 == 0:
                print(f"  Angle: {total_angle:6.1f}° | Error: {error:6.1f}° | Speed: {speed:5.1f}%")
            
            # Maintain loop rate
            elapsed = time.monotonic() - now
            if elapsed < dt_target:
                time.sleep(dt_target - elapsed)
        
        # Ensure motors are stopped
        self._set_turn_speed(0)
        time.sleep(0.1)
        
        # Report results
        actual_degrees = total_angle if clockwise else -total_angle
        error = degrees - actual_degrees
        
        print(f"\nTurn complete!")
        print(f"  Requested: {degrees}°")
        print(f"  Actual:    {actual_degrees:.1f}°")
        print(f"  Error:     {error:.1f}°")
        
        return actual_degrees
    
    def turn_360(self, clockwise=True):
        """Convenience method for a full 360° turn."""
        degrees = 360 if clockwise else -360
        return self.turn(degrees)
    
    def stop(self):
        """Stop all motors."""
        self._set_turn_speed(0)


# ============================================================================
# ALTERNATIVE: Using SparkFun Qwiic Library (if available)
# ============================================================================

def try_sparkfun_library():
    """
    Try to use the official SparkFun Qwiic BMI270 library.
    Falls back to our minimal driver if not available.
    """
    try:
        import qwiic_bmi270
        
        class SparkFunBMI270Wrapper:
            """Wrapper to match our BMI270 interface."""
            
            def __init__(self):
                self.imu = qwiic_bmi270.QwiicBMI270()
                if not self.imu.connected:
                    raise RuntimeError("SparkFun BMI270 not connected")
                self.imu.begin()
                print("Using SparkFun Qwiic BMI270 library")
                
            def read_gyro_z(self):
                self.imu.get_sensor_data()
                return self.imu.gyro_z
                
            def read_gyro(self):
                self.imu.get_sensor_data()
                return (self.imu.gyro_x, self.imu.gyro_y, self.imu.gyro_z)
        
        return SparkFunBMI270Wrapper()
        
    except ImportError:
        return None


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Precise Turn Controller with BMI270 IMU")
    print("=" * 60)
    print()
    print("This uses gyroscope feedback to turn accurately.")
    print("Wheel spacing doesn't matter - we measure actual rotation!")
    print()
    
    # Initialize controller
    controller = TurnController()
    
    print()
    print("Commands:")
    print("  Enter a number to turn that many degrees (+ = CW, - = CCW)")
    print("  '360' for a full clockwise turn")
    print("  '-360' for a full counter-clockwise turn")
    print("  'q' to quit")
    print()
    
    while True:
        try:
            cmd = input("Turn degrees (or 'q' to quit): ").strip().lower()
            
            if cmd == 'q':
                break
            
            degrees = float(cmd)
            controller.turn(degrees)
            
        except ValueError:
            print("Please enter a number or 'q'")
        except KeyboardInterrupt:
            print("\nStopping...")
            controller.stop()
            break
    
    controller.stop()
    print("Done!")
