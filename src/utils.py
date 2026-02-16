"""Shared utility functions"""

import numpy as np
from config import (FRAME_WIDTH, FRAME_HEIGHT, MIN_CONFIDENCE,
                    BBOX_MARGIN, MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX,
                    STEERING_KP, MAX_STEERING, GRAB_DISTANCE_INCHES, DRIVE_SPEED, MIN_DRIVE_SPEED,
                    CLAW_REACH_INCHES)
import time
HORIZ_COS = 0.52249856471


def get_horizontal_distance(depth_raw_cm):
    """Convert raw depth to horizontal distance using fixed camera angle."""
    return HORIZ_COS * depth_raw_cm


def is_fully_visible(det, margin=BBOX_MARGIN):
    """Check if detection bbox is fully within frame."""
    x, y, w, h = det.bbox
    return (x >= margin and y >= margin and
            x + w <= FRAME_WIDTH - margin and y + h <= FRAME_HEIGHT - margin)


def is_ready_to_measure(det):
    """Check if detection meets all conditions for measurement. Returns (ready, reason)."""
    x, y, w, h = det.bbox
    if det.confidence < MIN_CONFIDENCE:
        return False, f"conf {det.confidence:.0%}"
    if x < BBOX_MARGIN or y < BBOX_MARGIN:
        return False, "clipped L/T"
    if x + w > FRAME_WIDTH - BBOX_MARGIN or y + h > FRAME_HEIGHT - BBOX_MARGIN:
        return False, "clipped R/B"
    if h < MIN_CAN_HEIGHT_PX:
        return False, f"far (h={h})"
    if h > MAX_CAN_HEIGHT_PX:
        return False, f"close (h={h})"
    if abs(det.center[0] - FRAME_WIDTH // 2) > CENTER_TOLERANCE_PX:
        return False, f"off {det.center[0] - FRAME_WIDTH // 2:+d}px"
    return True, "READY"


def get_bottom_midpoint_pixel(det):
    """Get bottom midpoint pixel coordinates of bbox (where can touches floor).
    
    At far distances, the bbox bottom might still be on the can, not the floor.
    We offset slightly below the bbox to ensure we're sampling the floor.
    
    Returns:
        (x, y): Pixel coordinates of bottom midpoint (offset below bbox to hit floor)
    """
    x, y, w, h = det.bbox
    # Bottom midpoint: center x, bottom y
    bx = x + w // 2
    
    # Offset below bbox to ensure we're sampling floor, not can
    # At far distances (small h), bbox is less accurate, so use larger offset
    # At close distances (large h), smaller offset is fine
    # Scale offset with can height: small can (far) = larger offset
    offset_below = max(3, min(8, int(50 / max(h, 10))))  # 3-8 pixels below bbox
    by = y + h - 1 + offset_below  # Below bottom pixel of bbox
    by = min(by, FRAME_HEIGHT - 1)  # Clamp to frame bounds
    
    return bx, by


def get_bottom_midpoint_depth(det, camera):
    """Get depth at bottom midpoint pixel of bbox (where can touches floor).
    
    DEPRECATED: Use get_bottom_midpoint_pixel() + LIDAR get_horizontal_distance() instead.
    This function is kept for backward compatibility.
    """
    bx, by = get_bottom_midpoint_pixel(det)
    return camera.get_depth(bx, by)


def bbox_overlap(b1, b2):
    """Check if two bboxes overlap."""
    return not (b1[0] + b1[2] < b2[0] or b2[0] + b2[2] < b1[0] or
                b1[1] + b1[3] < b2[1] or b2[1] + b2[3] < b1[1])


def score_can(det, zones):
    """Score a can for targeting. Returns -1 if in zone."""
    for z in zones:
        if bbox_overlap(det.bbox, z.bbox): return -1
    s = det.confidence * 100
    s += max(0, 50 - abs(det.center[0] - FRAME_WIDTH // 2) * 0.5)
    s += max(0, 50 - abs(det.bbox[3] - (MIN_CAN_HEIGHT_PX + MAX_CAN_HEIGHT_PX) / 2) * 0.5)
    if not is_fully_visible(det): s -= 30
    return s


def get_best_can(dets):
    """Get best can target from detections (highest score, not in zone)."""
    zones = [d for d in dets if d.is_zone]
    cans = [(score_can(d, zones), d) for d in dets if d.is_can and d.depth_m > 0]
    cans = [(s, d) for s, d in cans if s >= 0]
    return max(cans, key=lambda x: x[0])[1] if cans else None


def blue_blocks_path(blues, target):
    """Check if blue boundary is between robot and target."""
    if not blues or not target: return False
    for b in blues:
        if 0 < b.depth_m < target.depth_m: return True
    return False


def _blind_finish(motor, last_robot_front_distance, offset_inches):
    """Phase 2: Finish approach using encoder-based movement when can is lost.
    
    Args:
        motor: Motor object with move() method
        last_robot_front_distance: Last known robot front distance to can (inches)
        offset_inches: Camera-to-front offset
    
    Returns:
        (success: bool, final_distance_inches: float, message: str)
    """
    # Calculate remaining distance to move
    # We want robot front to be at CLAW_REACH_INCHES from can
    remaining_distance = last_robot_front_distance - CLAW_REACH_INCHES
    
    if remaining_distance <= 0:
        # Already close enough
        return True, last_robot_front_distance, f"Already close enough (robot front: {last_robot_front_distance:.1f}in)"
    
    # Move remaining distance using encoder-based movement
    # This is accurate even without visual feedback
    actual_move = motor.move(remaining_distance)
    final_distance = last_robot_front_distance - actual_move
    
    return True, final_distance, f"Blind finish: moved {actual_move:.1f}in, final distance: {final_distance:.1f}in"


def approach_can_iterative(det, camera, motor, frame_func, offset_inches=1.3, max_iterations=3, close_threshold_inches=2.0):
    """Approach a can using continuous visual servoing (based on xander's pattern).
    
    Continuously drives forward while simultaneously correcting heading using both
    visual feedback (object position) and encoder feedback (wheel drift).
    Moves smoothly toward target, constantly re-centering while moving.
    
    Args:
        det: Detection object (can) - initial detection
        camera: Camera object with get_depth() and optionally get_horizontal_distance()
        motor: Motor object with drive_forward_continuous() and stop() methods
        frame_func: Function that returns (img, dets, blues) - for re-detection
        offset_inches: Offset to add to distance (camera-to-front compensation)
        max_iterations: Maximum number of approach iterations (unused in continuous mode)
        close_threshold_inches: Stop when within this distance (inches)
    
    Returns:
        (success: bool, final_distance_inches: float, message: str)
    """
    motor._init()
    
    # Reset encoders for straight-line correction baseline
    motor._raven.set_motor_encoder(motor._L, 0)
    motor._raven.set_motor_encoder(motor._R, 0)
    
    # Track original can color for re-detection
    original_can_color = det.class_name if det.is_can else None
    
    # Track last known distance for blind finish phase
    last_robot_front_distance = None
    
    # Visual servoing loop - continuously drive forward while correcting
    loop_count = 0
    max_loops = 200  # Safety limit (200 * 0.05s = 10 seconds max)
    lost_frames = 0
    max_lost_frames = 5
    consecutive_can_loss = 0
    max_consecutive_can_loss = 3  # Allow a few frames of can loss before blind finish
    
    while loop_count < max_loops:
        loop_count += 1
        
        # Get fresh frame and detect can
        img, dets, _ = frame_func()
        if img is None:
            lost_frames += 1
            if lost_frames >= max_lost_frames:
                motor.stop()
                # Try blind finish if we have last known distance
                if last_robot_front_distance is not None and last_robot_front_distance <= 20.0:
                    return _blind_finish(motor, last_robot_front_distance, offset_inches)
                return False, 0, "Lost camera feed"
            time.sleep(0.05)
            continue
        
        lost_frames = 0
        
        # Find the can (prefer same color, but accept any if we lost the original)
        new_det = None
        if original_can_color:
            for d in dets:
                if d.is_can and d.class_name == original_can_color:
                    new_det = d
                    break
        
        # If no same color, just get any can
        if new_det is None:
            for d in dets:
                if d.is_can:
                    new_det = d
                    break
        
        if new_det is None:
            consecutive_can_loss += 1
            # If we've lost can for a few frames and have last known distance, try blind finish
            if consecutive_can_loss >= max_consecutive_can_loss:
                motor.stop()
                if last_robot_front_distance is not None and last_robot_front_distance <= 20.0:
                    return _blind_finish(motor, last_robot_front_distance, offset_inches)
                return False, 0, "Lost sight of can"
            # Continue driving forward for a bit in case can reappears
            if last_robot_front_distance is not None:
                error_inches = last_robot_front_distance - close_threshold_inches
                base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error_inches * 2))
                motor.drive_forward_continuous(base_speed, 0)  # No steering correction
            time.sleep(0.05)
            continue
        
        consecutive_can_loss = 0
        det = new_det
        
        # Use center pixel of bbox for distance measurement
        x, y, w, h = det.bbox
        px = x + w // 2  # Center x
        py = y + h // 2  # Center y (middle of can)
        
        # Measure horizontal distance - use detection depth if available, otherwise center pixel
        if hasattr(camera, 'get_horizontal_distance'):
            # Use LIDAR if available
            horiz_cm = camera.get_horizontal_distance(px, py)
            if horiz_cm <= 0:
                motor.stop()
                return False, 0, "No LIDAR reading"
        else:
            # Use detection depth if available, otherwise get depth at center pixel
            if hasattr(det, 'depth_m') and det.depth_m > 0:
                depth_m = det.depth_m
            else:
                depth_m = camera.get_depth(px, py)
            
            if depth_m <= 0:
                motor.stop()
                return False, 0, "No depth reading"
            
            horiz_cm = get_horizontal_distance(depth_m * 100)
        
        horiz_in = horiz_cm / 2.54
        
        # Account for camera-to-front offset
        # Camera is offset_inches in front of robot front, so robot front distance is horiz_in - offset_inches
        robot_front_distance = horiz_in - offset_inches
        
        # Track last known distance for blind finish phase
        last_robot_front_distance = robot_front_distance
        
        # Check if close enough to grab (robot front should be at close_threshold_inches)
        if robot_front_distance <= close_threshold_inches:
            motor.stop()
            return True, robot_front_distance, f"Close enough (robot front: {robot_front_distance:.1f}in)"
        
        # Calculate base forward speed (slow down as approaching)
        error_inches = robot_front_distance - close_threshold_inches
        base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error_inches * 2))
        
        # Calculate steering correction based on x-offset from center
        x_offset = det.center[0] - FRAME_WIDTH // 2
        
        # Visual steering calculation
        # Positive x_offset = object right = turn right = speed up left, slow right
        # Negative x_offset = object left = turn left = slow left, speed up right
        steering = -x_offset * STEERING_KP
        steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
        
        # Drive forward with combined corrections (visual + encoder)
        motor.drive_forward_continuous(base_speed, steering)
        
        # Small delay for loop timing (~50ms like xander's code)
        time.sleep(0.05)
    
    # Max loops reached - stop and measure final distance
    motor.stop()
    
    # Final measurement
    img, dets, _ = frame_func()
    if img is None or not dets:
        return False, 0, "Max loops reached, no final measurement"
    
    # Find any can for final measurement
    final_det = None
    for d in dets:
        if d.is_can:
            final_det = d
            break
    
    if final_det is None:
        return False, 0, "Max loops reached, lost can"
    
    x, y, w, h = final_det.bbox
    px, py = x + w // 2, y + h // 2
    
    if hasattr(camera, 'get_horizontal_distance'):
        final_cm = camera.get_horizontal_distance(px, py)
    else:
        # Use detection depth if available, otherwise get depth at center pixel
        if hasattr(final_det, 'depth_m') and final_det.depth_m > 0:
            depth_m = final_det.depth_m
        else:
            depth_m = camera.get_depth(px, py)
        final_cm = get_horizontal_distance(depth_m * 100) if depth_m > 0 else 0
    final_in = final_cm / 2.54 if final_cm > 0 else 0
    final_robot_front_distance = final_in - offset_inches
    
    return False, final_robot_front_distance, f"Max loops reached, final distance (robot front): {final_robot_front_distance:.1f}in"
