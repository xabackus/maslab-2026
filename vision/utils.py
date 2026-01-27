"""Shared utility functions for MASLAB 2026 vision."""
import numpy as np
from config import (FRAME_WIDTH, FRAME_HEIGHT, MIN_CONFIDENCE,
                    BBOX_MARGIN, MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX)
import time

# Fixed angle cosine for horizontal distance calculation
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


def approach_can_iterative(det, camera, motor, frame_func, offset_inches=1.3, max_iterations=3, close_threshold_inches=2.0):
    """Iteratively approach a can using distance measurements.
    
    Uses iterative approach: measure, move partway, re-measure, move again.
    Simply uses center pixel of bbox - no complex bottom midpoint logic.
    
    Args:
        det: Detection object (can)
        camera: Camera object with get_depth() and optionally get_horizontal_distance()
        motor: Motor object with move() method
        frame_func: Function that returns (img, dets, blues) - for re-detection
        offset_inches: Offset to add to distance (camera-to-front compensation)
        max_iterations: Maximum number of approach iterations
        close_threshold_inches: Stop when within this distance (inches)
    
    Returns:
        (success: bool, final_distance_inches: float, message: str)
    """
    for iteration in range(max_iterations):
        # Always center the can horizontally before measuring distance
        # This ensures robot is facing the can, making depth measurement accurate
        # Also re-centers after each move to correct for drift/slant
        max_centering_attempts = 3
        for centering_attempt in range(max_centering_attempts):
            offset_px = det.center[0] - FRAME_WIDTH // 2
            if abs(offset_px) <= CENTER_TOLERANCE_PX:
                break  # Centered enough
            
            # Turn toward can using proportional control (same as t5 approach)
            turn_angle = max(-15, min(15, -offset_px * 0.1))
            motor.turn(turn_angle)
            time.sleep(0.5)  # Let turn complete and settle
            
            # Re-detect can after turning
            img, dets, _ = frame_func()
            if img is None:
                return False, 0, f"Iteration {iteration+1}: No frame after turn"
            
            # Find the same can
            new_det = None
            for d in dets:
                if d.is_can and d.class_name == det.class_name:
                    new_det = d
                    break
            if new_det is None:
                for d in dets:
                    if d.is_can:
                        new_det = d
                        break
            if new_det is None:
                return False, 0, f"Iteration {iteration+1}: Lost can during centering"
            det = new_det
        
        # Use center pixel of bbox - simple and reliable
        x, y, w, h = det.bbox
        px = x + w // 2  # Center x
        py = y + h // 2  # Center y (middle of can)
        
        # Measure horizontal distance at center pixel
        if hasattr(camera, 'get_horizontal_distance'):
            # Use LIDAR if available
            horiz_cm = camera.get_horizontal_distance(px, py)
            if horiz_cm <= 0:
                return False, 0, f"Iteration {iteration+1}: No LIDAR reading"
        else:
            # Use depth sensor - sample small area around center for robustness
            depths = []
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    sample_x = max(0, min(px + dx, FRAME_WIDTH - 1))
                    sample_y = max(0, min(py + dy, FRAME_HEIGHT - 1))
                    d = camera.get_depth(sample_x, sample_y)
                    if d > 0:
                        depths.append(d)
            
            if not depths:
                return False, 0, f"Iteration {iteration+1}: No depth reading"
            
            depth_m = np.median(depths)
            horiz_cm = get_horizontal_distance(depth_m * 100)
        
        horiz_in = horiz_cm / 2.54
        
        # Check if close enough
        if horiz_in <= close_threshold_inches:
            return True, horiz_in, f"Close enough ({horiz_in:.1f}in)"
        
        # Calculate move distance: use smaller increments to reduce drift accumulation
        # Friction/motor differences cause drift proportional to distance traveled (~3px per inch)
        # Moving in smaller chunks + re-centering reduces total drift
        # Calibrated values (see log.txt): avg drift 2.99px/inch, max safe move 10.0in
        move_ratio = 0.6 if iteration == 0 else 0.8  # Conservative ratios (calibrated)
        calculated_move = (horiz_in + offset_inches) * move_ratio
        
        # Limit maximum move distance to reduce drift accumulation
        # Calibrated: 10.0 inches keeps drift < 50px (acceptable)
        max_move_per_step = 10.0  # Calibrated value from drift tests
        move_dist = min(calculated_move, max_move_per_step)
        
        # Move forward
        motor.move(move_dist)
        time.sleep(0.6)  # Wait longer for robot to fully settle after movement
        # This helps with slanted approaches - gives time for robot to stabilize
        
        # Re-detect can after moving (it may have drifted left/right due to slant)
        img, dets, _ = frame_func()
        if img is None:
            return False, horiz_in, f"Iteration {iteration+1}: No frame after move"
        
        # Find any can (prefer same color, but accept any if we lost the original)
        new_det = None
        # First try to find same color can
        for d in dets:
            if d.is_can and d.class_name == det.class_name:
                new_det = d
                break
        
        # If no same color, just get any can
        if new_det is None:
            for d in dets:
                if d.is_can:
                    new_det = d
                    break
        
        if new_det is None:
            return False, horiz_in, f"Iteration {iteration+1}: No can found after move"
        
        det = new_det
        # Loop will re-center the can before next measurement (corrects for drift/slant)
    
    # Max iterations reached - measure final distance
    x, y, w, h = det.bbox
    px, py = x + w // 2, y + h // 2
    
    if hasattr(camera, 'get_horizontal_distance'):
        final_cm = camera.get_horizontal_distance(px, py)
    else:
        depth_m = camera.get_depth(px, py)
        final_cm = get_horizontal_distance(depth_m * 100) if depth_m > 0 else 0
    final_in = final_cm / 2.54 if final_cm > 0 else 0
    
    return False, final_in, f"Max iterations reached, final distance: {final_in:.1f}in"
