"""Shared utility functions for MASLAB 2026 vision."""
import numpy as np
from config import (FRAME_WIDTH, FRAME_HEIGHT, MIN_CONFIDENCE,
                    BBOX_MARGIN, MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX)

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
