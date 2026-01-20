"""
Can Detection Module - Simple Version
Color filtering only. No shape checks.
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import json
import os

# Default HSV ranges - run color_calibrate.py to tune
DEFAULT_COLORS = {
    'red': {'low': [0, 100, 100], 'high': [10, 255, 255]},
    'red2': {'low': [170, 100, 100], 'high': [180, 255, 255]},
    'green': {'low': [35, 100, 100], 'high': [85, 255, 255]},
    'yellow': {'low': [20, 100, 100], 'high': [35, 255, 255]},
}

# Detection parameters
MIN_CONTOUR_AREA = 500
MAX_CONTOUR_AREA = 50000
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# Load calibration if available
def load_colors():
    if os.path.exists('color_calibration.json'):
        with open('color_calibration.json', 'r') as f:
            print("Loaded color calibration from file")
            return json.load(f)
    print("Using default colors (run color_calibrate.py to tune)")
    return DEFAULT_COLORS

_colors = load_colors()
_pipeline = None
_align = None


def init_camera():
    """Initialize RealSense camera."""
    global _pipeline, _align
    if _pipeline is not None:
        return
    
    _pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.z16, 30)
    _pipeline.start(config)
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
    return np.asanyarray(color_frame.get_data()), depth_frame


def detect_color(hsv_image, color_name):
    """Create mask for specified color."""
    c = _colors[color_name]
    mask = cv2.inRange(hsv_image, np.array(c['low']), np.array(c['high']))
    
    # Red wraps around in HSV
    if color_name == 'red' and 'red2' in _colors:
        c2 = _colors['red2']
        mask2 = cv2.inRange(hsv_image, np.array(c2['low']), np.array(c2['high']))
        mask = cv2.bitwise_or(mask, mask2)
    
    # Clean up
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def find_cans(color_image, depth_frame, target_color=None):
    """
    Find cans in image using color filtering.
    
    Returns list of dicts: {color, x, y, distance, area, bbox}
    """
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    colors_to_check = [target_color] if target_color else ['red', 'green', 'yellow']
    cans = []
    
    for color_name in colors_to_check:
        mask = detect_color(hsv, color_name)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (MIN_CONTOUR_AREA < area < MAX_CONTOUR_AREA):
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w // 2, y + h // 2
            
            # Sample depth around center
            distances = []
            for dx in range(-5, 6, 2):
                for dy in range(-5, 6, 2):
                    px, py = cx + dx, cy + dy
                    if 0 <= px < IMAGE_WIDTH and 0 <= py < IMAGE_HEIGHT:
                        d = depth_frame.get_distance(px, py)
                        if 0.1 < d < 5.0:
                            distances.append(d)
            
            cans.append({
                'color': color_name,
                'x': cx,
                'y': cy,
                'distance': np.median(distances) if distances else None,
                'area': area,
                'bbox': (x, y, w, h)
            })
    
    # Sort by distance (closest first)
    cans.sort(key=lambda c: c['distance'] if c['distance'] else float('inf'))
    return cans


def find_closest_can(target_color=None):
    """Find closest can of specified color (or any if None)."""
    init_camera()
    color_image, depth_frame = get_frames()
    if color_image is None:
        return None
    cans = find_cans(color_image, depth_frame, target_color)
    return cans[0] if cans else None


def detect_and_display():
    """Live detection display. Press 'q' to quit."""
    init_camera()
    print("Detecting cans... Press 'q' to quit")
    
    while True:
        color_image, depth_frame = get_frames()
        if color_image is None:
            continue
        
        cans = find_cans(color_image, depth_frame)
        display = color_image.copy()
        
        for can in cans:
            x, y, w, h = can['bbox']
            color_bgr = {'red': (0,0,255), 'green': (0,255,0), 'yellow': (0,255,255)}[can['color']]
            cv2.rectangle(display, (x, y), (x+w, y+h), color_bgr, 2)
            dist_str = f"{can['distance']:.2f}m" if can['distance'] else "?"
            cv2.putText(display, f"{can['color']} {dist_str}", (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)
            cv2.circle(display, (can['x'], can['y']), 5, color_bgr, -1)
        
        cv2.putText(display, f"Found: {len(cans)} cans", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow('Can Detection', display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()


def cleanup():
    """Stop camera."""
    global _pipeline
    if _pipeline:
        _pipeline.stop()
        _pipeline = None


# Convenience functions
def find_red_can():
    return find_closest_can('red')

def find_green_can():
    return find_closest_can('green')

def find_yellow_can():
    return find_closest_can('yellow')


if __name__ == "__main__":
    try:
        detect_and_display()
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()
        print("Done!")
