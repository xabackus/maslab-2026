"""
Drive Forward Until 1 Foot Away
Uses RealSense D435i depth camera to stop precisely 1 foot from obstacle.
"""

import pyrealsense2 as rs
import numpy as np
import time
from raven import Raven

# Configuration
TARGET_DISTANCE_M = 0.3048  # 1 foot in meters
TOLERANCE_M = 0.02          # Stop within 2cm of target
DRIVE_SPEED = 20            # Slow for precision
MIN_SPEED = 12
HEADING_KP = 0.02           # Encoder correction gain

# Motor configuration (from movement.py)
LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1
INVERT_RIGHT_MOTOR = True

_raven = None
_pipeline = None


def _init():
    global _raven, _pipeline
    
    if _raven is None:
        print("Initializing motors...")
        _raven = Raven()
        for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
            _raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
            _raven.set_motor_torque_factor(motor, 100)
            _raven.set_motor_speed_factor(motor, 0)
    
    if _pipeline is None:
        print("Initializing RealSense...")
        _pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        _pipeline.start(config)
        # Let auto-exposure settle
        time.sleep(1)
    
    print("Ready!")


def _stop_motors():
    _raven.set_motor_speed_factor(LEFT_MOTOR, 0)
    _raven.set_motor_speed_factor(RIGHT_MOTOR, 0)


def _drive_forward(speed):
    """Drive forward with encoder-based correction to stay straight."""
    speed = max(0, min(100, abs(speed)))
    
    # Read encoders and correct for drift
    left_counts = abs(_raven.get_motor_encoder(LEFT_MOTOR))
    right_counts = abs(_raven.get_motor_encoder(RIGHT_MOTOR))
    
    # If right > left, drifting CCW, speed up left
    # If left > right, drifting CW, speed up right
    diff = right_counts - left_counts
    correction = diff * HEADING_KP
    correction = max(-5, min(5, correction))  # Limit correction
    
    left_speed = max(0, min(100, speed + correction))
    right_speed = max(0, min(100, speed - correction))
    
    _raven.set_motor_speed_factor(LEFT_MOTOR, left_speed, reverse=True)
    _raven.set_motor_speed_factor(RIGHT_MOTOR, right_speed, reverse=not INVERT_RIGHT_MOTOR)


def get_center_distance():
    """
    Get distance to object in center of camera view.
    Returns distance in meters, or None if no valid reading.
    """
    frames = _pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    
    if not depth_frame:
        return None
    
    # Get center region (middle 10% of image for stability)
    width = depth_frame.get_width()
    height = depth_frame.get_height()
    
    cx, cy = width // 2, height // 2
    region_size = 30  # pixels
    
    # Sample center region
    distances = []
    for x in range(cx - region_size, cx + region_size, 5):
        for y in range(cy - region_size, cy + region_size, 5):
            d = depth_frame.get_distance(x, y)
            if 0.1 < d < 5.0:  # Valid range: 10cm to 5m
                distances.append(d)
    
    if not distances:
        return None
    
    # Return median for noise rejection
    return np.median(distances)


def drive_to_distance(target_feet=1.0):
    """
    Drive forward until robot is target_feet away from obstacle.
    """
    _init()
    
    # Reset encoders for straight-line correction
    _raven.set_motor_encoder(LEFT_MOTOR, 0)
    _raven.set_motor_encoder(RIGHT_MOTOR, 0)
    
    target_m = target_feet * 0.3048
    print(f"Driving until {target_feet:.1f} ft ({target_m:.3f} m) from obstacle...")
    
    while True:
        distance = get_center_distance()
        
        if distance is None:
            print("  No valid depth reading, stopping...")
            _stop_motors()
            time.sleep(0.1)
            continue
        
        error = distance - target_m
        
        print(f"  Distance: {distance:.3f} m ({distance/0.3048:.2f} ft), Error: {error:.3f} m")
        
        if abs(error) <= TOLERANCE_M:
            _stop_motors()
            print(f"Done! Stopped at {distance:.3f} m ({distance/0.3048:.2f} ft)")
            return distance
        
        if error < 0:
            # Too close, stop (don't back up automatically)
            _stop_motors()
            print(f"Too close! At {distance:.3f} m ({distance/0.3048:.2f} ft)")
            return distance
        
        # P control - slow down as we approach
        speed = max(MIN_SPEED, min(DRIVE_SPEED, error * 50))
        _drive_forward(speed)
        
        time.sleep(0.05)


def cleanup():
    if _raven:
        _stop_motors()
    if _pipeline:
        _pipeline.stop()


if __name__ == "__main__":
    try:
        drive_to_distance(1.0)  # Stop 1 foot away
    except KeyboardInterrupt:
        print("\nInterrupted!")
    finally:
        cleanup()
        print("Done!")
