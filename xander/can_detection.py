"""
Can Detection Module
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import json
import os
import math

DEFAULT_COLORS = {
    'red': {'low': [0, 100, 100], 'high': [10, 255, 255]},
    'red2': {'low': [170, 100, 100], 'high': [180, 255, 255]},
    'green': {'low': [35, 100, 100], 'high': [85, 255, 255]},
    'yellow': {'low': [20, 100, 100], 'high': [35, 255, 255]},
}

MIN_CONTOUR_AREA = 500
MAX_CONTOUR_AREA = 50000
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

CAN_HEIGHT_M = 0.121
CAN_DIAMETER_M = 0.077
VFOV_DEG = 58.0
FOCAL_LENGTH_PX = IMAGE_HEIGHT / (2 * math.tan(math.radians(VFOV_DEG / 2)))
SIZE_TOLERANCE = 0.5

# Key parameter: merge blobs within this many pixels
MERGE_DISTANCE = 80

def load_colors():
    if os.path.exists('color_calibration.json'):
        with open('color_calibration.json', 'r') as f:
            print("Loaded color calibration from file")
            return json.load(f)
    print("Using default color values")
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


def get_combined_mask(hsv):
    """Union of all color masks."""
    c = _colors
    m_r1 = cv2.inRange(hsv, np.array(c['red']['low']), np.array(c['red']['high']))
    m_r2 = cv2.inRange(hsv, np.array(c['red2']['low']), np.array(c['red2']['high']))
    m_g = cv2.inRange(hsv, np.array(c['green']['low']), np.array(c['green']['high']))
    m_y = cv2.inRange(hsv, np.array(c['yellow']['low']), np.array(c['yellow']['high']))
    
    mask = m_r1 | m_r2 | m_g | m_y
    
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def cluster_boxes(boxes, margin):
    """
    Cluster bounding boxes that are within margin pixels.
    Returns list of lists of indices.
    """
    n = len(boxes)
    if n == 0:
        return []
    
    parent = list(range(n))
    
    def find(i):
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]
    
    def union(i, j):
        parent[find(i)] = find(j)
    
    def boxes_close(b1, b2):
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        return not (x1 + w1 + margin < x2 or 
                    x2 + w2 + margin < x1 or 
                    y1 + h1 + margin < y2 or 
                    y2 + h2 + margin < y1)
    
    for i in range(n):
        for j in range(i + 1, n):
            if boxes_close(boxes[i], boxes[j]):
                union(i, j)
    
    groups = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)
    
    return list(groups.values())


def classify_region_color(hsv, mask):
    """
    Given HSV image and a mask, determine dominant color by hue voting.
    """
    c = _colors
    pixels = hsv[mask > 0]
    if len(pixels) < 20:
        return None
    
    hues = pixels[:, 0]
    sats = pixels[:, 1]
    
    # Only count saturated pixels
    good = sats > 100
    if np.sum(good) < 20:
        return None
    hues = hues[good]
    
    # Vote
    red_lo = c['red']['high'][0]
    red_hi = c['red2']['low'][0]
    green_lo = c['green']['low'][0]
    green_hi = c['green']['high'][0]
    yellow_lo = c['yellow']['low'][0]
    yellow_hi = c['yellow']['high'][0]
    
    red_votes = np.sum((hues <= red_lo) | (hues >= red_hi))
    green_votes = np.sum((hues >= green_lo) & (hues <= green_hi))
    yellow_votes = np.sum((hues >= yellow_lo) & (hues <= yellow_hi))
    
    votes = {'red': red_votes, 'green': green_votes, 'yellow': yellow_votes}
    winner = max(votes, key=votes.get)
    
    # Must have clear majority
    total = len(hues)
    if votes[winner] < 0.3 * total:
        return None
    
    return winner


def get_distance_at(depth_frame, cx, cy):
    distances = []
    for dx in range(-5, 6, 2):
        for dy in range(-5, 6, 2):
            px, py = cx + dx, cy + dy
            if 0 <= px < IMAGE_WIDTH and 0 <= py < IMAGE_HEIGHT:
                d = depth_frame.get_distance(px, py)
                if 0.1 < d < 5.0:
                    distances.append(d)
    return np.median(distances) if distances else None


def size_ok(w, h, distance):
    """Check if size matches expected can size at distance."""
    if distance is None or distance < 0.1:
        return True
    
    exp_w = CAN_DIAMETER_M * FOCAL_LENGTH_PX / distance
    exp_h = CAN_HEIGHT_M * FOCAL_LENGTH_PX / distance
    
    # Compare largest dimension (viewing angle varies)
    actual = max(w, h)
    expected = max(exp_w, exp_h)
    
    ratio = actual / expected
    return (1 - SIZE_TOLERANCE) < ratio < (1 + SIZE_TOLERANCE)


def find_cans(color_image, depth_frame, target_color=None):
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    mask = get_combined_mask(hsv)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter small contours and get bounding boxes
    valid = [(c, cv2.boundingRect(c)) for c in contours 
             if MIN_CONTOUR_AREA < cv2.contourArea(c) < MAX_CONTOUR_AREA]
    
    if not valid:
        return []
    
    contour_list = [v[0] for v in valid]
    boxes = [v[1] for v in valid]
    
    # Cluster nearby boxes
    clusters = cluster_boxes(boxes, MERGE_DISTANCE)
    
    cans = []
    for indices in clusters:
        # Combined bounding box
        cluster_boxes = [boxes[i] for i in indices]
        x_min = min(b[0] for b in cluster_boxes)
        y_min = min(b[1] for b in cluster_boxes)
        x_max = max(b[0] + b[2] for b in cluster_boxes)
        y_max = max(b[1] + b[3] for b in cluster_boxes)
        
        w = x_max - x_min
        h = y_max - y_min
        cx = x_min + w // 2
        cy = y_min + h // 2
        
        # Create mask for this cluster's region
        cluster_mask = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
        for i in indices:
            cv2.drawContours(cluster_mask, [contour_list[i]], -1, 255, -1)
        
        # Classify color of entire cluster
        color = classify_region_color(hsv, cluster_mask)
        if color is None:
            continue
        
        if target_color and color != target_color:
            continue
        
        distance = get_distance_at(depth_frame, cx, cy)
        
        # Size check
        if not size_ok(w, h, distance):
            continue
        
        total_area = sum(cv2.contourArea(contour_list[i]) for i in indices)
        
        cans.append({
            'color': color,
            'x': cx,
            'y': cy,
            'distance': distance,
            'area': total_area,
            'bbox': (x_min, y_min, w, h)
        })
    
    cans.sort(key=lambda c: c['distance'] if c['distance'] else float('inf'))
    return cans


def find_closest_can(target_color=None):
    init_camera()
    color_image, depth_frame = get_frames()
    if color_image is None:
        return None
    cans = find_cans(color_image, depth_frame, target_color)
    return cans[0] if cans else None


def detect_and_display():
    init_camera()
    print("Press 'q' to quit")
    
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
        
        cv2.putText(display, f"Found: {len(cans)}", (10, 30),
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
