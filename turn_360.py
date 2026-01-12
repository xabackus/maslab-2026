"""
Precise 360-degree turn module for MASLAB robots.

Robot specifications:
- Wheel diameter: 3.875 inches (3 7/8")
- Wheelbase (distance between wheel centers): 9 inches

This module provides two approaches:
1. IMU-based (recommended): Uses BNO085 heading for accurate closed-loop control
2. Encoder-based: Uses wheel encoders with position control

The IMU approach handles inertia naturally through closed-loop feedback.
"""

import time
from math import pi, sqrt, atan2
from raven import Raven

# ============================================================================
# ROBOT CONFIGURATION - Adjust these values for your robot
# ============================================================================

WHEEL_DIAMETER_INCHES = 3.875  # 3 7/8 inches
WHEELBASE_INCHES = 9.0         # Distance between wheel centers

# Motor configuration - adjust based on your motor
# Example: 50:1 gear motor with 64 CPR encoder = 3200 counts/revolution
ENCODER_COUNTS_PER_WHEEL_REV = 3200  # Adjust for your motor!

# Motor channels - adjust if your motors are on different channels
LEFT_MOTOR = Raven.MotorChannel.CH1
RIGHT_MOTOR = Raven.MotorChannel.CH2

# Turn direction: Set to 1 for clockwise, -1 for counter-clockwise
DEFAULT_TURN_DIRECTION = 1  # 1 = CW, -1 = CCW

# PID values for velocity control (tune these for your robot)
VELOCITY_P = 10.0
VELOCITY_I = 1.0
VELOCITY_D = 0.0

# Maximum motor current (amps)
MAX_CURRENT = 3.0

# ============================================================================
# CALCULATED CONSTANTS
# ============================================================================

def calculate_encoder_counts_for_turn(degrees):
    """
    Calculate encoder counts needed for a given turn angle.
    
    When turning in place, each wheel travels along an arc.
    Arc radius = wheelbase / 2
    Arc length = (degrees/360) * 2 * pi * radius
    Wheel rotations = arc_length / wheel_circumference
    Encoder counts = wheel_rotations * counts_per_rev
    """
    turn_radius = WHEELBASE_INCHES / 2.0
    arc_length = (degrees / 360.0) * 2 * pi * turn_radius
    wheel_circumference = pi * WHEEL_DIAMETER_INCHES
    wheel_rotations = arc_length / wheel_circumference
    encoder_counts = wheel_rotations * ENCODER_COUNTS_PER_WHEEL_REV
    return int(encoder_counts)

# Encoder counts for a full 360-degree turn
COUNTS_FOR_360 = calculate_encoder_counts_for_turn(360)
print(f"Calculated encoder counts for 360° turn: {COUNTS_FOR_360}")


# ============================================================================
# IMU-BASED TURN (RECOMMENDED)
# ============================================================================

class IMUTurnController:
    """
    Precise turn controller using BNO085 IMU for heading feedback.
    
    This approach handles inertia naturally because it continuously
    monitors the actual heading and adjusts motor speed accordingly.
    """
    
    def __init__(self):
        import board
        import busio
        from adafruit_bno08x.i2c import BNO08X_I2C
        from adafruit_bno08x import BNO_REPORT_ROTATION_VECTOR
        
        self.raven = Raven()
        
        # Initialize IMU
        i2c = busio.I2C(board.SCL, board.SDA, frequency=800000)
        self.bno = BNO08X_I2C(i2c)
        self.bno.enable_feature(BNO_REPORT_ROTATION_VECTOR)
        
        # Allow IMU to stabilize
        time.sleep(0.5)
        
    def get_heading(self):
        """Get current heading in degrees (0-360, clockwise)."""
        quat_i, quat_j, quat_k, quat_real = self.bno.quaternion
        
        norm = sqrt(quat_real**2 + quat_i**2 + quat_j**2 + quat_k**2)
        dqw = quat_real / norm
        dqx = quat_i / norm
        dqy = quat_j / norm
        dqz = quat_k / norm
        
        ysqr = dqy * dqy
        t3 = 2.0 * (dqw * dqz + dqx * dqy)
        t4 = 1.0 - 2.0 * (ysqr + dqz * dqz)
        yaw_raw = atan2(t3, t4)
        yaw = yaw_raw * 180.0 / pi
        
        if yaw > 0:
            yaw = 360 - yaw
        else:
            yaw = abs(yaw)
            
        return yaw
    
    def normalize_angle(self, angle):
        """Normalize angle to 0-360 range."""
        while angle < 0:
            angle += 360
        while angle >= 360:
            angle -= 360
        return angle
    
    def angle_difference(self, target, current):
        """
        Calculate the shortest angular difference.
        Returns positive for clockwise, negative for counter-clockwise.
        """
        diff = target - current
        if diff > 180:
            diff -= 360
        elif diff < -180:
            diff += 360
        return diff
    
    def turn_360(self, direction=DEFAULT_TURN_DIRECTION, 
                 base_speed=30, min_speed=10, 
                 tolerance=2.0, settle_time=0.3):
        """
        Execute a precise 360-degree turn using IMU feedback.
        
        Args:
            direction: 1 for clockwise, -1 for counter-clockwise
            base_speed: Base turning speed (percent, 0-100)
            min_speed: Minimum speed when approaching target
            tolerance: Acceptable error in degrees
            settle_time: Time to wait after stopping to check final position
            
        Returns:
            Final heading error in degrees
        """
        # Setup motors in direct mode
        for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
            self.raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
            self.raven.set_motor_torque_factor(motor, 100)
        
        # Record starting heading
        start_heading = self.get_heading()
        target_heading = self.normalize_angle(start_heading)  # Same heading after 360
        
        print(f"Starting 360° turn from heading: {start_heading:.1f}°")
        
        # Track total rotation
        last_heading = start_heading
        total_rotation = 0.0
        
        # Phase 1: Main rotation (accumulate ~360 degrees)
        while abs(total_rotation) < 350:  # Stop 10 degrees early to prevent overshoot
            current_heading = self.get_heading()
            
            # Calculate how much we've rotated since last check
            delta = current_heading - last_heading
            
            # Handle wraparound
            if direction > 0:  # Clockwise
                if delta > 180:
                    delta -= 360
                elif delta < -180:
                    delta += 360
            else:  # Counter-clockwise
                if delta < -180:
                    delta += 360
                elif delta > 180:
                    delta -= 360
            
            total_rotation += delta
            last_heading = current_heading
            
            # Calculate speed based on remaining rotation
            remaining = 360 - abs(total_rotation)
            
            # Slow down as we approach target
            if remaining < 90:
                speed = max(min_speed, base_speed * (remaining / 90))
            else:
                speed = base_speed
            
            # Drive motors in opposite directions for in-place turn
            if direction > 0:  # Clockwise
                self.raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
                self.raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=True)
            else:  # Counter-clockwise
                self.raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
                self.raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=False)
            
            time.sleep(0.01)  # 100 Hz control loop
        
        # Phase 2: Fine adjustment to target
        print(f"Coarse rotation complete. Total: {total_rotation:.1f}°. Fine-tuning...")
        
        for _ in range(100):  # Max 1 second of fine adjustment
            current_heading = self.get_heading()
            error = self.angle_difference(target_heading, current_heading)
            
            if abs(error) < tolerance:
                break
            
            # Proportional control for fine adjustment
            speed = max(min_speed, min(base_speed, abs(error) * 0.5))
            
            if error > 0:  # Need to turn clockwise
                self.raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
                self.raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=True)
            else:  # Need to turn counter-clockwise
                self.raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
                self.raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=False)
            
            time.sleep(0.01)
        
        # Stop motors
        self.raven.set_motor_speed_factor(LEFT_MOTOR, 0, reverse=False)
        self.raven.set_motor_speed_factor(RIGHT_MOTOR, 0, reverse=False)
        
        # Wait for robot to settle
        time.sleep(settle_time)
        
        # Check final position
        final_heading = self.get_heading()
        final_error = self.angle_difference(target_heading, final_heading)
        
        print(f"Turn complete!")
        print(f"  Start heading:  {start_heading:.1f}°")
        print(f"  Target heading: {target_heading:.1f}°")
        print(f"  Final heading:  {final_heading:.1f}°")
        print(f"  Error:          {final_error:.1f}°")
        
        return final_error


# ============================================================================
# ENCODER-BASED TURN (FALLBACK)
# ============================================================================

class EncoderTurnController:
    """
    Turn controller using only wheel encoders.
    
    This approach uses position control mode with PID to handle inertia.
    Less accurate than IMU but works without additional sensors.
    """
    
    def __init__(self):
        self.raven = Raven()
        
    def turn_360(self, direction=DEFAULT_TURN_DIRECTION,
                 p_gain=50.0, i_gain=5.0, d_gain=2.0,
                 timeout=10.0, settle_threshold=50):
        """
        Execute a 360-degree turn using encoder position control.
        
        The PID controller handles inertia by automatically adjusting
        motor effort as the position approaches the target.
        
        Args:
            direction: 1 for clockwise, -1 for counter-clockwise
            p_gain, i_gain, d_gain: PID tuning parameters
            timeout: Maximum time to wait for turn completion
            settle_threshold: Encoder counts considered "settled"
            
        Returns:
            Final encoder error (counts)
        """
        target_counts = COUNTS_FOR_360 * direction
        
        print(f"Starting 360° turn using encoders")
        print(f"  Target counts: {target_counts}")
        
        # Reset encoders
        self.raven.set_motor_encoder(LEFT_MOTOR, 0)
        self.raven.set_motor_encoder(RIGHT_MOTOR, 0)
        
        # Configure motors for position control
        for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
            self.raven.set_motor_max_current(motor, MAX_CURRENT)
            self.raven.set_motor_mode(motor, Raven.MotorMode.POSITION)
            self.raven.set_motor_pid(motor, p_gain=p_gain, i_gain=i_gain, d_gain=d_gain)
        
        # Set targets (opposite directions for turning in place)
        self.raven.set_motor_target(LEFT_MOTOR, target_counts)
        self.raven.set_motor_target(RIGHT_MOTOR, -target_counts)
        
        # Wait for motors to reach target
        start_time = time.time()
        last_left = 0
        last_right = 0
        settled_count = 0
        
        while time.time() - start_time < timeout:
            left_pos = self.raven.get_motor_encoder(LEFT_MOTOR)
            right_pos = self.raven.get_motor_encoder(RIGHT_MOTOR)
            
            left_error = abs(target_counts - left_pos)
            right_error = abs(-target_counts - right_pos)
            
            # Check if settled (not moving and near target)
            left_delta = abs(left_pos - last_left)
            right_delta = abs(right_pos - last_right)
            
            if left_delta < 10 and right_delta < 10:
                if left_error < settle_threshold and right_error < settle_threshold:
                    settled_count += 1
                    if settled_count > 10:  # Settled for 100ms
                        break
            else:
                settled_count = 0
            
            last_left = left_pos
            last_right = right_pos
            
            time.sleep(0.01)
        
        # Disable motors
        self.raven.set_motor_mode(LEFT_MOTOR, Raven.MotorMode.DISABLED)
        self.raven.set_motor_mode(RIGHT_MOTOR, Raven.MotorMode.DISABLED)
        
        # Report final position
        final_left = self.raven.get_motor_encoder(LEFT_MOTOR)
        final_right = self.raven.get_motor_encoder(RIGHT_MOTOR)
        
        left_error = target_counts - final_left
        right_error = -target_counts - final_right
        
        print(f"Turn complete!")
        print(f"  Left motor:  target={target_counts}, actual={final_left}, error={left_error}")
        print(f"  Right motor: target={-target_counts}, actual={final_right}, error={right_error}")
        
        # Calculate approximate angle error
        avg_error = (abs(left_error) + abs(right_error)) / 2
        angle_error = (avg_error / COUNTS_FOR_360) * 360
        print(f"  Approximate angle error: {angle_error:.1f}°")
        
        return (left_error, right_error)


# ============================================================================
# SIMPLE DIRECT MODE TURN WITH EARLY STOPPING
# ============================================================================

def simple_turn_360(direction=DEFAULT_TURN_DIRECTION, 
                    speed=30, 
                    early_stop_degrees=15):
    """
    Simple 360° turn using direct mode with encoder feedback.
    
    Stops early to account for inertia coasting.
    You may need to tune early_stop_degrees for your robot.
    
    Args:
        direction: 1 for clockwise, -1 for counter-clockwise
        speed: Motor speed percentage (0-100)
        early_stop_degrees: How many degrees early to stop (to account for coasting)
    """
    raven = Raven()
    
    # Calculate how many counts to travel (minus early stop compensation)
    target_degrees = 360 - early_stop_degrees
    target_counts = calculate_encoder_counts_for_turn(target_degrees)
    
    print(f"Simple 360° turn (stopping {early_stop_degrees}° early for inertia)")
    print(f"  Target counts: {target_counts}")
    
    # Reset encoders
    raven.set_motor_encoder(LEFT_MOTOR, 0)
    raven.set_motor_encoder(RIGHT_MOTOR, 0)
    
    # Setup direct mode
    for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
        raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
        raven.set_motor_torque_factor(motor, 100)
    
    # Start turning
    if direction > 0:  # Clockwise
        raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
        raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=True)
    else:  # Counter-clockwise
        raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
        raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=False)
    
    # Wait until we've traveled far enough
    while True:
        left_pos = abs(raven.get_motor_encoder(LEFT_MOTOR))
        right_pos = abs(raven.get_motor_encoder(RIGHT_MOTOR))
        avg_pos = (left_pos + right_pos) / 2
        
        if avg_pos >= target_counts:
            break
        
        time.sleep(0.005)
    
    # Stop motors
    raven.set_motor_speed_factor(LEFT_MOTOR, 0, reverse=False)
    raven.set_motor_speed_factor(RIGHT_MOTOR, 0, reverse=False)
    
    # Wait for robot to coast to stop
    time.sleep(0.3)
    
    # Report final position
    final_left = abs(raven.get_motor_encoder(LEFT_MOTOR))
    final_right = abs(raven.get_motor_encoder(RIGHT_MOTOR))
    avg_final = (final_left + final_right) / 2
    actual_degrees = (avg_final / COUNTS_FOR_360) * 360
    
    print(f"Turn complete!")
    print(f"  Actual rotation: ~{actual_degrees:.1f}°")


# ============================================================================
# MAIN - Choose your preferred method
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("360° Turn Test")
    print("=" * 60)
    print()
    print("Choose a method:")
    print("  1. IMU-based (most accurate, requires BNO085)")
    print("  2. Encoder with PID (good accuracy, no extra sensors)")
    print("  3. Simple direct mode (least accurate, tune early_stop)")
    print()
    
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice == "1":
        try:
            controller = IMUTurnController()
            controller.turn_360(direction=1)  # Clockwise
        except Exception as e:
            print(f"IMU initialization failed: {e}")
            print("Make sure BNO085 is connected and adafruit-circuitpython-bno08x is installed")
            
    elif choice == "2":
        controller = EncoderTurnController()
        # You may need to tune these PID values!
        controller.turn_360(direction=1, p_gain=50, i_gain=5, d_gain=2)
        
    elif choice == "3":
        # You may need to tune early_stop_degrees!
        simple_turn_360(direction=1, speed=30, early_stop_degrees=15)
        
    else:
        print("Invalid choice")
