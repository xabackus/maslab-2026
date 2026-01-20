"""
Can Detection Module
Detects red, green, and yellow cans using HSV color filtering.
Uses known can size + depth to validate detections.
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import json
import os
import math

# Default HSV ranges - run color_calibrate.py to tune these for your lighting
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

# Can dimensions (mini Pringles)
CAN_HEIGHT_M = 0.121        # 4.75 inches
CAN_DIAMETER_M = 0.077      # 3.033 inches

# Camera geometry
VFOV_DEG = 58.0
FOCAL_LENGTH_PX = IMAGE_HEIGHT / (2 * math.tan(math.radians(VFOV_DEG / 2)))  # ~433

# Size tolerance: allow 50% deviation from expected size
SIZE_TOLERANCE = 0.5

# Merge blobs within this distance
MERGE_DISTANCE = 50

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
    frames = _pipeline.wait_for_frames()
    aligned = _align.process(frames)
    color_frame = aligned.get_color_frame()
    depth_frame = aligned.get_depth_frame()
    if not color_frame or not depth_frame:
        return None, None
    return np.asanyarray(color_frame.get_data()), depth_frame


def get_combined_mask(hsv_image):
    """Get mask of all possible can colors (union of red, green, yellow)."""
    c = _colors
    
    # Red (two ranges)
    mask_r1 = cv2.inRange(hsv_image, np.array(c['red']['low']), np.array(c['red']['high']))
    mask_r2 = cv2.inRange(hsv_image, np.array(c['red2']['low']), np.array(c['red2']['high']))
    mask_red = cv2.bitwise_or(mask_r1, mask_r2)
    
    # Green
    mask_green = cv2.inRange(hsv_image, np.array(c['green']['low']), np.array(c['green']['high']))
    
    # Yellow
    mask_yellow = cv2.inRange(hsv_image, np.array(c['yellow']['low']), np.array(c['yellow']['high']))
    
    # Combine all
    mask = cv2.bitwise_or(mask_red, cv2.bitwise_or(mask_green, mask_yellow))
    
    # Clean up
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    return mask


def classify_blob_color(hsv_image, contour):
    """
    Determine the dominant color of a blob by sampling its pixels.
    Returns 'red', 'green', 'yellow', or None if can't determine.
    """
    c = _colors
    
    # Create mask for this contour
    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    
    # Get pixels inside contour
    pixels = hsv_image[mask == 255]
    if len(pixels) == 0:
        return None
    
    hues = pixels[:, 0]
    sats = pixels[:, 1]
    
    # Only consider saturated pixels (S > 100)
    saturated = sats > 100
    if np.sum(saturated) < 10:
        return None
    
    hues = hues[saturated]
    
    # Count votes for each color based on hue
    red_votes = np.sum((hues <= c['red']['high'][0]) | (hues >= c['red2']['low'][0]))
    green_votes = np.sum((hues >= c['green']['low'][0]) & (hues <= c['green']['high'][0]))
    yellow_votes = np.sum((hues >= c['yellow']['low'][0]) & (hues <= c['yellow']['high'][0]))
    
    votes = {'red': red_votes, 'green': green_votes, 'yellow': yellow_votes}
    winner = max(votes, key=votes.get)
    
    # Need at least 20% of pixels to agree
    if votes[winner] < 0.2 * len(hues):
        return None
    
    return winner


def expected_size_at_distance(distance):
    """Return expected (width, height) in pixels for a can at given distance."""
    if distance is None or distance < 0.1:
        return None, None
    w = CAN_DIAMETER_M * FOCAL_LENGTH_PX / distance
    h = CAN_HEIGHT_M * FOCAL_LENGTH_PX / distance
    return w, h


def size_matches(bbox, distance):
    """Check if bounding box size is consistent with a can at the given distance."""
    if distance is None or distance < 0.1:
        return True  # Can't verify, allow it
    
    x, y, w, h = bbox
    exp_w, exp_h = expected_size_at_distance(distance)
    
    # Use the larger dimension for comparison (viewing angle affects which we see)
    actual_size = max(w, h)
    expected_size = max(exp_w, exp_h)
    
    ratio = actual_size / expected_size
    return (1 - SIZE_TOLERANCE) < ratio < (1 + SIZE_TOLERANCE)


def get_distance_at(depth_frame, cx, cy):
    """Sample depth around a point, return median."""
    distances = []
    for dx in range(-5, 6, 2):
        for dy in range(-5, 6, 2):
            px, py = cx + dx, cy + dy
            if 0 <= px < IMAGE_WIDTH and 0 <= py < IMAGE_HEIGHT:
                d = depth_frame.get_distance(px, py)
                if 0.1 < d < 5.0:
                    distances.append(d)
    return np.median(distances) if distances else None


def boxes_close(box1, box2, margin):
    """Check if two boxes are within margin pixels of each other."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    return not (x1 + w1 + margin < x2 or 
                x2 + w2 + margin < x1 or 
                y1 + h1 + margin < y2 or 
                y2 + h2 + margin < y1)


def merge_nearby(detections, margin=MERGE_DISTANCE):
    """Merge detections of the same color that are close together."""
    if len(detections) <= 1:
        return detections
    
    # Group by color
    by_color = {}
    for d in detections:
        by_color.setdefault(d['color'], []).append(d)
    
    merged = []
    for color, dets in by_color.items():
        # Union-find to cluster nearby detections
        n = len(dets)
        parent = list(range(n))
        
        def find(i):
            if parent[i] != i:
                parent[i] = find(parent[i])
            return parent[i]
        
        def union(i, j):
            parent[find(i)] = find(j)
        
        for i in range(n):
            for j in range(i + 1, n):
                if boxes_close(dets[i]['bbox'], dets[j]['bbox'], margin):
                    union(i, j)
        
        # Group by root
        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)
        
        # Merge each group into one detection
        for indices in groups.values():
            if len(indices) == 1:
                merged.append(dets[indices[0]])
            else:
                # Combine bounding boxes
                boxes = [dets[i]['bbox'] for i in indices]
                x_min = min(b[0] for b in boxes)
                y_min = min(b[1] for b in boxes)
                x_max = max(b[0] + b[2] for b in boxes)
                y_max = max(b[1] + b[3] for b in boxes)
                
                combined_box = (x_min, y_min, x_max - x_min, y_max - y_min)
                total_area = sum(dets[i]['area'] for i in indices)
                
                # Use centroid of combined box
                cx = x_min + (x_max - x_min) // 2
                cy = y_min + (y_max - y_min) // 2
                
                # Average distance
                dists = [dets[i]['distance'] for i in indices if dets[i]['distance']]
                dist = np.median(dists) if dists else None
                
                merged.append({
                    'color': color,
                    'x': cx,
                    'y': cy,
                    'distance': dist,
                    'area': total_area,
                    'bbox': combined_box
                })
    
    return merged


def find_cans(color_image, depth_frame, target_color=None):
    """
    Find cans in the image.
    
    Returns list of dicts: {color, x, y, distance, area, bbox}
    """
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    
    # Get all colored blobs at once
    mask = get_combined_mask(hsv)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    cans = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (MIN_CONTOUR_AREA < area < MAX_CONTOUR_AREA):
            continue
        
        # Classify by dominant color
        color = classify_blob_color(hsv, contour)
        if color is None:
            continue
        
        if target_color and color != target_color:
            continue
        
        x, y, w, h = cv2.boundingRect(contour)
        cx, cy = x + w // 2, y + h // 2
        
        distance = get_distance_at(depth_frame, cx, cy)
        
        # Size check: does this blob match expected can size at this distance?
        if not size_matches((x, y, w, h), distance):
            continue
        
        cans.append({
            'color': color,
            'x': cx,
            'y': cy,
            'distance': distance,
            'area': area,
            'bbox': (x, y, w, h)
        })
    
    # Merge nearby detections of same color
    cans = merge_nearby(cans)
    
    # Sort by distance
    cans.sort(key=lambda c: c['distance'] if c['distance'] else float('inf'))
    
    return cans


def find_closest_can(target_color=None):
    init_camera()
    color_image, depth_frame = get_frames()
    if color_image is None:
        return None
    cans = find_cans(color_image, depth_frame, target_color)
    return cans[0] if cans else None


def detect_and_display(show_window=True):
    """Live detection. Press 'q' to quit."""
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
    global _pipeline
    if _pipeline:
        _pipeline.stop()
        _pipeline = None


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
