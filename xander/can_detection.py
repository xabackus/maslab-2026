"""
Can Detection Module
Detects red, green, and yellow cans using HSV color filtering.
Returns position and distance of detected cans.
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import json
import os

# Default HSV ranges - run color_calibrate.py to tune these for your lighting
DEFAULT_COLORS = {
    'red': {'low': [0, 100, 100], 'high': [10, 255, 255]},
    'red2': {'low': [170, 100, 100], 'high': [180, 255, 255]},  # Red wraps in HSV
    'green': {'low': [35, 100, 100], 'high': [85, 255, 255]},
    'yellow': {'low': [20, 100, 100], 'high': [35, 255, 255]},
}

# Detection parameters
MIN_CONTOUR_AREA = 500      # Minimum pixel area to count as a can
MAX_CONTOUR_AREA = 50000    # Maximum pixel area (filter out huge blobs)
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# Can shape parameters (mini Pringles cans)
# Height: 4.75 inches, Diameter: 3.033 inches
CAN_HEIGHT_M = 0.121        # 4.75 inches in meters
CAN_DIAMETER_M = 0.077      # 3.033 inches in meters
CAN_ASPECT_RATIO = 4.75 / 3.033  # ~1.57 height/width ratio
ASPECT_RATIO_TOLERANCE = 0.5  # Allow 50% deviation (so 0.78 to 2.35)

MIN_SOLIDITY = 0.6          # Contour area / convex hull area (filters hands, irregular shapes)
MIN_RECTANGULARITY = 0.45   # Contour area / bounding box area (filters weird shapes)

# Size validation using camera geometry
# D435i vertical FOV is 58 degrees
import math
VFOV_RAD = math.radians(58)
FOCAL_LENGTH_PX = IMAGE_HEIGHT / (2 * math.tan(VFOV_RAD / 2))  # ~433 pixels
# At distance d, object of height h appears as: h * FOCAL_LENGTH_PX / d pixels
SIZE_TOLERANCE = 0.5        # Allow 50% deviation from expected size

# Load calibration if available
def load_colors():
    if os.path.exists('color_calibration.json'):
        with open('color_calibration.json', 'r') as f:
            print("Loaded color calibration from file")
            return json.load(f)
    else:
        print("Using default color values (run color_calibrate.py to tune)")
        return DEFAULT_COLORS

_colors = load_colors()
_pipeline = None
_align = None


def init_camera():
    """Initialize RealSense camera with aligned depth and color."""
    global _pipeline, _align
    
    if _pipeline is not None:
        return
    
    _pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.z16, 30)
    _pipeline.start(config)
    
    # Align depth to color
    _align = rs.align(rs.stream.color)
    
    print("Camera initialized")


def get_frames():
    """Get aligned color and depth frames."""
    frames = _pipeline.wait_for_frames()
    aligned = _align.process(frames)
    
    color_frame = aligned.get_color_frame()
    depth_frame = aligned.get_depth_frame()
    
    if not color_frame or not depth_frame:
        return None, None
    
    color_image = np.asanyarray(color_frame.get_data())
    return color_image, depth_frame


def detect_color(hsv_image, color_name):
    """
    Detect a specific color in HSV image.
    Returns mask of detected pixels.
    """
    c = _colors[color_name]
    lower = np.array(c['low'])
    upper = np.array(c['high'])
    mask = cv2.inRange(hsv_image, lower, upper)
    
    # Special handling for red (wraps around in HSV)
    if color_name == 'red' and 'red2' in _colors:
        c2 = _colors['red2']
        lower2 = np.array(c2['low'])
        upper2 = np.array(c2['high'])
        mask2 = cv2.inRange(hsv_image, lower2, upper2)
        mask = cv2.bitwise_or(mask, mask2)
    
    # Clean up mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # Remove noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Fill holes
    
    return mask


def is_can_shaped(contour, distance):
    """
    Check if a contour has the shape characteristics of a can.
    Returns (is_can, reason) tuple.
    """
    # Get bounding box
    x, y, w, h = cv2.boundingRect(contour)
    
    if w == 0 or h == 0:
        return False, "zero dimension"
    
    # Aspect ratio check (height / width)
    aspect_ratio = h / w
    expected_ratio = CAN_ASPECT_RATIO
    ratio_diff = abs(aspect_ratio - expected_ratio) / expected_ratio
    
    if ratio_diff > ASPECT_RATIO_TOLERANCE:
        return False, f"aspect ratio {aspect_ratio:.2f} (expected ~{expected_ratio:.1f})"
    
    # Solidity check (area / convex hull area)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area == 0:
        return False, "zero hull area"
    
    contour_area = cv2.contourArea(contour)
    solidity = contour_area / hull_area
    
    if solidity < MIN_SOLIDITY:
        return False, f"solidity {solidity:.2f} (min {MIN_SOLIDITY})"
    
    # Rectangularity check (area / bounding box area)
    bbox_area = w * h
    rectangularity = contour_area / bbox_area
    
    if rectangularity < MIN_RECTANGULARITY:
        return False, f"rectangularity {rectangularity:.2f} (min {MIN_RECTANGULARITY})"
    
    # Size vs distance check (if we have distance)
    if distance and distance > 0.1:
        # Expected pixel height = real_height * focal_length / distance
        expected_height_px = CAN_HEIGHT_M * FOCAL_LENGTH_PX / distance
        height_diff = abs(h - expected_height_px) / expected_height_px
        
        if height_diff > SIZE_TOLERANCE:
            return False, f"size {h}px at {distance:.2f}m (expected ~{expected_height_px:.0f}px)"
    
    return True, "passed"


def find_cans(color_image, depth_frame, target_color=None, debug=False):
    """
    Find cans in the image.
    
    Args:
        color_image: BGR image from RealSense
        depth_frame: Depth frame from RealSense
        target_color: 'red', 'green', 'yellow', or None for all
        debug: If True, print rejection reasons
    
    Returns:
        List of dicts with keys:
            'color': 'red', 'green', or 'yellow'
            'x': x pixel coordinate of center
            'y': y pixel coordinate of center
            'distance': distance in meters
            'area': contour area in pixels
            'bbox': (x, y, w, h) bounding box
    """
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    
    colors_to_check = [target_color] if target_color else ['red', 'green', 'yellow']
    cans = []
    
    for color_name in colors_to_check:
        mask = detect_color(hsv, color_name)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Basic area filter
            if not (MIN_CONTOUR_AREA < area < MAX_CONTOUR_AREA):
                continue
            
            # Get bounding box and center
            x, y, w, h = cv2.boundingRect(contour)
            cx = x + w // 2
            cy = y + h // 2
            
            # Get distance at center
            distances = []
            for dx in range(-5, 6, 2):
                for dy in range(-5, 6, 2):
                    px, py = cx + dx, cy + dy
                    if 0 <= px < IMAGE_WIDTH and 0 <= py < IMAGE_HEIGHT:
                        d = depth_frame.get_distance(px, py)
                        if 0.1 < d < 5.0:
                            distances.append(d)
            
            distance = np.median(distances) if distances else None
            
            # Shape validation
            is_can, reason = is_can_shaped(contour, distance)
            
            if not is_can:
                if debug:
                    print(f"  Rejected {color_name} at ({cx},{cy}): {reason}")
                continue
            
            cans.append({
                'color': color_name,
                'x': cx,
                'y': cy,
                'distance': distance,
                'area': area,
                'bbox': (x, y, w, h)
            })
    
    # Sort by distance (closest first)
    cans.sort(key=lambda c: c['distance'] if c['distance'] else float('inf'))
    
    return cans


def find_closest_can(target_color=None):
    """
    Find the closest can of specified color (or any color if None).
    
    Returns:
        Dict with can info, or None if no can found.
    """
    init_camera()
    
    color_image, depth_frame = get_frames()
    if color_image is None:
        return None
    
    cans = find_cans(color_image, depth_frame, target_color)
    
    if cans:
        return cans[0]
    return None


def detect_and_display(show_window=True, debug=False):
    """
    Continuous detection with display.
    Press 'q' to quit, 'd' to toggle debug output.
    
    Returns list of cans from last frame.
    """
    init_camera()
    
    last_cans = []
    
    print("Detecting cans... Press 'q' to quit, 'd' to toggle debug")
    
    while True:
        color_image, depth_frame = get_frames()
        if color_image is None:
            continue
        
        cans = find_cans(color_image, depth_frame, debug=debug)
        last_cans = cans
        
        if show_window:
            display = color_image.copy()
            
            # Draw detections
            for can in cans:
                x, y, w, h = can['bbox']
                color_bgr = {
                    'red': (0, 0, 255),
                    'green': (0, 255, 0),
                    'yellow': (0, 255, 255)
                }.get(can['color'], (255, 255, 255))
                
                cv2.rectangle(display, (x, y), (x+w, y+h), color_bgr, 2)
                
                dist_str = f"{can['distance']:.2f}m" if can['distance'] else "?"
                label = f"{can['color']} {dist_str}"
                cv2.putText(display, label, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)
                
                # Draw center point
                cv2.circle(display, (can['x'], can['y']), 5, color_bgr, -1)
            
            # Show count and debug status
            debug_str = " [DEBUG ON]" if debug else ""
            cv2.putText(display, f"Found: {len(cans)} cans{debug_str}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            cv2.imshow('Can Detection', display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                debug = not debug
                print(f"Debug: {'ON' if debug else 'OFF'}")
    
    cv2.destroyAllWindows()
    return last_cans


def cleanup():
    """Stop camera."""
    global _pipeline
    if _pipeline:
        _pipeline.stop()
        _pipeline = None


# Convenience functions
def find_red_can():
    """Find closest red can."""
    return find_closest_can('red')

def find_green_can():
    """Find closest green can."""
    return find_closest_can('green')

def find_yellow_can():
    """Find closest yellow can."""
    return find_closest_can('yellow')


if __name__ == "__main__":
    try:
        detect_and_display()
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()
        print("Done!")
