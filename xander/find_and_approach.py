"""
Find, Turn, and Approach Closest Object
Uses RealSense D435i to find the closest object, turns to center it, 
then drives toward it until 12 inches away.
"""

import pyrealsense2 as rs
import numpy as np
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
DEG_PER_PIXEL_H = HORIZONTAL_FOV_DEG / IMAGE_WIDTH
DEG_PER_PIXEL_V = VERTICAL_FOV_DEG / IMAGE_HEIGHT

# Ground filtering - geometric calculation
# Camera lens is 40mm above ground, use 30mm for safety margin (assume lower)
CAMERA_HEIGHT_M = 0.030  # Conservative estimate (actual 40mm, using 30mm)
GROUND_DISTANCE_MARGIN_M = 0.05  # Extra 5cm margin - if within this of calculated ground, call it ground

# Patch-based detection
PATCH_SIZE = 20  # 20x20 pixel patches
MIN_VALID_PIXELS_IN_PATCH = 0.5  # At least 50% of patch must have valid depth


def _is_ground(y_pixel, distance_m):
    """
    Check if a pixel at row y with given distance is likely ground.
    Uses geometry: camera at height h, pixel at angle below horizontal.
    """
    # Calculate angle below horizontal (positive = looking down)
    center_y = IMAGE_HEIGHT / 2
    angle_deg = (y_pixel - center_y) * DEG_PER_PIXEL_V
    
    if angle_deg <= 0:
        # Looking up or horizontal, can't be ground
        return False
    
    angle_rad = math.radians(angle_deg)
    
    # Distance at which this ray would hit the ground plane
    # d = h / sin(angle)
    sin_angle = math.sin(angle_rad)
    if sin_angle < 0.01:  # Nearly horizontal, avoid division issues
        return False
    
    d_ground = CAMERA_HEIGHT_M / sin_angle
    
    # If measured distance is close to or greater than ground distance, it's likely floor
    # Be generous - we'd rather miss an object than chase the floor
    if distance_m >= (d_ground - GROUND_DISTANCE_MARGIN_M):
        return True
    
    return False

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
    Uses patch-based detection for noise robustness and geometric ground filtering.
    Returns (x_pixel, y_pixel, distance_m) or None if nothing found.
    """
    frames = _pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    
    if not depth_frame:
        return None
    
    min_patch_dist = float('inf')
    min_patch_x, min_patch_y = 0, 0
    
    # Scan image in patches
    for patch_y in range(0, IMAGE_HEIGHT - PATCH_SIZE, PATCH_SIZE):
        for patch_x in range(0, IMAGE_WIDTH - PATCH_SIZE, PATCH_SIZE):
            
            # Collect valid depths in this patch (excluding ground pixels)
            patch_depths = []
            patch_center_y = patch_y + PATCH_SIZE // 2
            
            for y in range(patch_y, patch_y + PATCH_SIZE, 2):  # Sample every 2 pixels for speed
                for x in range(patch_x, patch_x + PATCH_SIZE, 2):
                    d = depth_frame.get_distance(x, y)
                    if 0.2 < d < 5.0:  # Valid range: 20cm to 5m
                        # Check if this pixel is ground
                        if not _is_ground(y, d):
                            patch_depths.append(d)
            
            # Check if patch has enough valid non-ground pixels
            expected_samples = (PATCH_SIZE // 2) ** 2
            if len(patch_depths) < expected_samples * MIN_VALID_PIXELS_IN_PATCH:
                continue
            
            # Use median distance for this patch (robust to outliers)
            patch_median = np.median(patch_depths)
            
            # Double-check the median isn't ground at patch center
            if _is_ground(patch_center_y, patch_median):
                continue
            
            if patch_median < min_patch_dist:
                min_patch_dist = patch_median
                # Return center of patch
                min_patch_x = patch_x + PATCH_SIZE // 2
                min_patch_y = patch_center_y
    
    if min_patch_dist == float('inf'):
        return None
    
    return (min_patch_x, min_patch_y, min_patch_dist)


def get_center_distance():
    """Get distance to object at center of view, filtering out ground."""
    frames = _pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    
    if not depth_frame:
        return None
    
    cx = IMAGE_WIDTH // 2
    cy = IMAGE_HEIGHT // 2
    region_size = 30
    
    distances = []
    for x in range(cx - region_size, cx + region_size, 5):
        for y in range(cy - region_size, cy + region_size, 5):
            d = depth_frame.get_distance(x, y)
            if 0.1 < d < 5.0:
                # Only include if not ground
                if not _is_ground(y, d):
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


def get_closest_object_x_and_distance():
    """
    Find closest object and return its x position and distance.
    Returns (x_offset_from_center, distance_m) or (None, None) if not found.
    x_offset: negative = object is left of center, positive = object is right of center
    """
    result = find_closest_object()
    if result is None:
        return None, None
    
    obj_x, obj_y, obj_dist = result
    x_offset = obj_x - (IMAGE_WIDTH // 2)
    return x_offset, obj_dist


def find_turn_approach():
    """
    Main routine: find closest object and drive toward it while keeping it centered.
    Uses visual servoing to continuously correct heading.
    """
    _init()
    
    # Initial scan
    print("\n=== SCANNING FOR CLOSEST OBJECT ===")
    result = find_closest_object()
    
    if result is None:
        print("No object found!")
        return False
    
    obj_x, obj_y, obj_dist = result
    print(f"Found object at pixel ({obj_x}, {obj_y}), distance: {obj_dist:.2f} m ({obj_dist/0.3048:.1f} ft)")
    
    # Reset encoders for straight driving baseline
    _raven.set_motor_encoder(LEFT_MOTOR, 0)
    _raven.set_motor_encoder(RIGHT_MOTOR, 0)
    
    print(f"\n=== APPROACHING WITH VISUAL SERVOING (target: 12 inches) ===")
    
    # Visual servoing parameters
    STEERING_KP = 0.15  # How aggressively to steer toward target
    MAX_STEERING = 10   # Max speed differential for steering
    CENTER_TOLERANCE_PX = 30  # Consider centered if within this many pixels
    
    while True:
        # Get target position and distance
        x_offset, distance = get_closest_object_x_and_distance()
        
        if distance is None:
            print("  Lost sight of object, stopping...")
            _stop_motors()
            time.sleep(0.1)
            continue
        
        # Check if we've reached target distance
        error = distance - TARGET_DISTANCE_M
        
        if error <= TOLERANCE_M:
            _stop_motors()
            print(f"Done! Stopped at {distance:.3f} m ({distance/0.3048:.1f} inches)")
            return True
        
        # Calculate base forward speed (slow down as we approach)
        base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error * 50))
        
        # Calculate steering correction based on x offset
        # Positive x_offset = object is right of center = need to turn right = speed up left, slow right
        # Negative x_offset = object is left of center = need to turn left = slow left, speed up right
        steering = -x_offset * STEERING_KP
        steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
        
        # Apply encoder-based straight-line correction on top of visual steering
        left_counts = abs(_raven.get_motor_encoder(LEFT_MOTOR))
        right_counts = abs(_raven.get_motor_encoder(RIGHT_MOTOR))
        encoder_diff = right_counts - left_counts
        encoder_correction = encoder_diff * HEADING_KP
        encoder_correction = max(-3, min(3, encoder_correction))  # Smaller limit since we have visual
        
        # Combine: steering for centering target, encoder correction for drift
        left_speed = base_speed + encoder_correction - steering
        right_speed = base_speed - encoder_correction + steering
        
        # Clamp speeds
        left_speed = max(0, min(100, left_speed))
        right_speed = max(0, min(100, right_speed))
        
        # Drive
        _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=True)
        _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=not INVERT_RIGHT_MOTOR)
        
        centered_str = "CENTERED" if abs(x_offset) < CENTER_TOLERANCE_PX else f"off by {x_offset:+d}px"
        print(f"  Dist: {distance:.2f}m ({distance/0.3048:.0f}in) | {centered_str} | L:{left_speed:.0f} R:{right_speed:.0f}")
        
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
