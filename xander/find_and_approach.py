"""
Find, Turn, and Approach Closest Object
Uses RealSense D435i to find the closest object, turns to center it, 
then drives toward it until 12 inches away.
"""

import pyrealsense2 as rs
import numpy as np
import time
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
TURN_MIN_SPEED = 10
TURN_KP = 1.0

# Drive parameters
DRIVE_SPEED = 20
MIN_DRIVE_SPEED = 12
HEADING_KP = 0.02  # Encoder correction gain
TARGET_DISTANCE_M = 0.3048  # 12 inches in meters
TOLERANCE_M = 0.02

# Camera parameters (D435i)
HORIZONTAL_FOV_DEG = 87.0
VERTICAL_FOV_DEG = 58.0
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
DEG_PER_PIXEL = HORIZONTAL_FOV_DEG / IMAGE_WIDTH

# Floor filtering - ignore pixels below this row (cuts off bottom portion of image)
# Adjust based on camera mount height/angle. Higher value = cut more of bottom.
FLOOR_CUTOFF_ROW = int(IMAGE_HEIGHT * 0.7)  # Ignore bottom 30% of image

# Patch-based detection
PATCH_SIZE = 20  # 20x20 pixel patches
MIN_VALID_PIXELS_IN_PATCH = 0.5  # At least 50% of patch must have valid depth

# Global state
_raven = None
_pipeline = None
_imu = None
_initialized = False


def _init():
    global _raven, _pipeline, _imu, _initialized
    if _initialized:
        return
    
    # Init Raven
    print("Initializing motors...")
    _raven = Raven()
    for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
        _raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
        _raven.set_motor_torque_factor(motor, 100)
        _raven.set_motor_speed_factor(motor, 0)
    
    # Init BNO085
    print("Initializing IMU...")
    i2c = busio.I2C(board.SCL, board.SDA, frequency=800000)
    _imu = BNO08X_I2C(i2c)
    _imu.enable_feature(BNO_REPORT_ROTATION_VECTOR)
    time.sleep(0.1)
    
    # Init RealSense
    print("Initializing RealSense...")
    _pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.bgr8, 30)
    _pipeline.start(config)
    time.sleep(1)  # Let auto-exposure settle
    
    _initialized = True
    print("Ready!")


def _stop_motors():
    _raven.set_motor_speed_factor(LEFT_MOTOR, 0)
    _raven.set_motor_speed_factor(RIGHT_MOTOR, 0)


def _get_heading():
    """Get current heading in degrees (0-360, clockwise)."""
    quat_i, quat_j, quat_k, quat_real = _imu.quaternion
    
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


def _get_rotation(start_heading, current_heading):
    """Calculate rotation from start to current heading. Positive = CCW."""
    diff = current_heading - start_heading
    while diff > 180:
        diff -= 360
    while diff < -180:
        diff += 360
    return -diff


def _set_turn_motors(speed, clockwise):
    """Set motors for turning with encoder balancing."""
    speed = max(0, min(100, abs(speed)))
    if speed == 0:
        _stop_motors()
        return
    
    left_counts = abs(_raven.get_motor_encoder(LEFT_MOTOR))
    right_counts = abs(_raven.get_motor_encoder(RIGHT_MOTOR))
    
    diff = left_counts - right_counts
    correction = diff * 0.01
    correction = max(-5, min(5, correction))
    
    left_speed = max(0, min(100, speed - correction))
    right_speed = max(0, min(100, speed + correction))
    
    if clockwise:
        _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=INVERT_RIGHT_MOTOR)
    else:
        _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=False)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=not INVERT_RIGHT_MOTOR)


def _drive_forward(speed):
    """Drive forward with encoder correction."""
    speed = max(0, min(100, abs(speed)))
    
    left_counts = abs(_raven.get_motor_encoder(LEFT_MOTOR))
    right_counts = abs(_raven.get_motor_encoder(RIGHT_MOTOR))
    
    diff = right_counts - left_counts
    correction = diff * HEADING_KP
    correction = max(-5, min(5, correction))
    
    left_speed = max(0, min(100, speed + correction))
    right_speed = max(0, min(100, speed - correction))
    
    _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=True)
    _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=not INVERT_RIGHT_MOTOR)


def find_closest_object():
    """
    Find the closest object in the camera's field of view.
    Uses patch-based detection for noise robustness and filters out floor.
    Returns (x_pixel, y_pixel, distance_m) or None if nothing found.
    """
    frames = _pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    
    if not depth_frame:
        return None
    
    min_patch_dist = float('inf')
    min_patch_x, min_patch_y = 0, 0
    
    # Scan image in patches, excluding floor region
    for patch_y in range(0, FLOOR_CUTOFF_ROW - PATCH_SIZE, PATCH_SIZE):
        for patch_x in range(0, IMAGE_WIDTH - PATCH_SIZE, PATCH_SIZE):
            
            # Collect valid depths in this patch
            patch_depths = []
            for y in range(patch_y, patch_y + PATCH_SIZE, 2):  # Sample every 2 pixels for speed
                for x in range(patch_x, patch_x + PATCH_SIZE, 2):
                    d = depth_frame.get_distance(x, y)
                    if 0.2 < d < 5.0:  # Valid range: 20cm to 5m
                        patch_depths.append(d)
            
            # Check if patch has enough valid pixels
            expected_samples = (PATCH_SIZE // 2) ** 2
            if len(patch_depths) < expected_samples * MIN_VALID_PIXELS_IN_PATCH:
                continue
            
            # Use median distance for this patch (robust to outliers)
            patch_median = np.median(patch_depths)
            
            if patch_median < min_patch_dist:
                min_patch_dist = patch_median
                # Return center of patch
                min_patch_x = patch_x + PATCH_SIZE // 2
                min_patch_y = patch_y + PATCH_SIZE // 2
    
    if min_patch_dist == float('inf'):
        return None
    
    return (min_patch_x, min_patch_y, min_patch_dist)


def get_center_distance():
    """Get distance to object at center of view (above floor cutoff)."""
    frames = _pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    
    if not depth_frame:
        return None
    
    cx = IMAGE_WIDTH // 2
    # Sample from middle of valid region (not center of full image)
    cy = FLOOR_CUTOFF_ROW // 2
    region_size = 30
    
    distances = []
    for x in range(cx - region_size, cx + region_size, 5):
        for y in range(cy - region_size, cy + region_size, 5):
            if y >= FLOOR_CUTOFF_ROW:
                continue
            d = depth_frame.get_distance(x, y)
            if 0.1 < d < 5.0:
                distances.append(d)
    
    if not distances:
        return None
    
    return np.median(distances)


def turn(degrees):
    """Turn the robot by specified degrees. Positive = CCW, negative = CW."""
    if abs(degrees) < 1.0:
        return 0.0
    
    # Reset encoders for balanced turning
    _raven.set_motor_encoder(LEFT_MOTOR, 0)
    _raven.set_motor_encoder(RIGHT_MOTOR, 0)
    
    clockwise = degrees < 0
    target = abs(degrees)
    
    last_heading = _get_heading()
    cumulative = 0.0
    
    stopping_threshold = target - 3.0
    
    while True:
        current_heading = _get_heading()
        delta = _get_rotation(last_heading, current_heading)
        cumulative += delta
        last_heading = current_heading
        
        progress = abs(cumulative)
        
        if progress >= stopping_threshold:
            break
        
        error = target - progress
        speed = max(TURN_MIN_SPEED, min(TURN_MAX_SPEED, error * TURN_KP))
        _set_turn_motors(speed, clockwise)
        
        time.sleep(0.01)
    
    _stop_motors()
    time.sleep(0.3)
    
    # Fine correction
    current_heading = _get_heading()
    delta = _get_rotation(last_heading, current_heading)
    cumulative += delta
    
    return cumulative if not clockwise else -abs(cumulative)


def find_turn_approach():
    """
    Main routine: find closest object, turn to face it, drive to 12 inches away.
    """
    _init()
    
    # Step 1: Find closest object
    print("\n=== SCANNING FOR CLOSEST OBJECT ===")
    result = find_closest_object()
    
    if result is None:
        print("No object found!")
        return False
    
    obj_x, obj_y, obj_dist = result
    print(f"Found object at pixel ({obj_x}, {obj_y}), distance: {obj_dist:.2f} m ({obj_dist/0.3048:.1f} ft)")
    
    # Step 2: Calculate turn angle to center object
    pixel_offset = obj_x - (IMAGE_WIDTH // 2)
    turn_angle = -pixel_offset * DEG_PER_PIXEL  # Negative because positive pixel offset needs CW turn
    
    print(f"\n=== TURNING TO FACE OBJECT ===")
    print(f"Pixel offset: {pixel_offset}, Turn angle: {turn_angle:.1f} deg")
    
    if abs(turn_angle) > 1.0:
        actual_turn = turn(turn_angle)
        print(f"Turned {actual_turn:.1f} deg")
    else:
        print("Object already centered, no turn needed")
    
    time.sleep(0.5)
    
    # Step 3: Verify object is centered
    print("\n=== VERIFYING ALIGNMENT ===")
    result = find_closest_object()
    if result:
        obj_x, obj_y, obj_dist = result
        pixel_offset = obj_x - (IMAGE_WIDTH // 2)
        print(f"Object now at pixel ({obj_x}, {obj_y}), offset: {pixel_offset} px, distance: {obj_dist:.2f} m")
    
    # Step 4: Drive toward object
    print(f"\n=== APPROACHING OBJECT (target: 12 inches) ===")
    
    # Reset encoders for straight driving
    _raven.set_motor_encoder(LEFT_MOTOR, 0)
    _raven.set_motor_encoder(RIGHT_MOTOR, 0)
    
    while True:
        distance = get_center_distance()
        
        if distance is None:
            print("  Lost sight of object, stopping...")
            _stop_motors()
            time.sleep(0.1)
            continue
        
        error = distance - TARGET_DISTANCE_M
        
        if abs(error) <= TOLERANCE_M:
            _stop_motors()
            print(f"Done! Stopped at {distance:.3f} m ({distance/0.3048:.1f} inches)")
            return True
        
        if error < 0:
            _stop_motors()
            print(f"Reached target! At {distance:.3f} m ({distance/0.3048:.1f} inches)")
            return True
        
        speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error * 50))
        _drive_forward(speed)
        
        print(f"  Distance: {distance:.2f} m ({distance/0.3048:.1f} in), driving at speed {speed:.0f}")
        time.sleep(0.05)


def cleanup():
    if _raven:
        _stop_motors()
    if _pipeline:
        _pipeline.stop()


if __name__ == "__main__":
    try:
        find_turn_approach()
    except KeyboardInterrupt:
        print("\nInterrupted!")
    finally:
        cleanup()
        print("Done!")
