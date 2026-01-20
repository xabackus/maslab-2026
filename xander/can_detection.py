"""
Can Detection Module
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import json
import os

# Tighter HSV defaults - high saturation to reject washed-out colors
DEFAULT_COLORS = {
    'red': {'low': [0, 150, 100], 'high': [8, 255, 255]},
    'red2': {'low': [172, 150, 100], 'high': [180, 255, 255]},
    'green': {'low': [50, 150, 100], 'high': [70, 255, 255]},
    'yellow': {'low': [20, 150, 100], 'high': [35, 255, 255]},
}

MIN_CONTOUR_AREA = 800
MAX_CONTOUR_AREA = 50000
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# NMS: merge boxes with IoU > this threshold
IOU_THRESHOLD = 0.3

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


def detect_color(hsv_image, color_name):
    """Create mask for specified color with aggressive closing to merge fragments."""
    c = _colors[color_name]
    mask = cv2.inRange(hsv_image, np.array(c['low']), np.array(c['high']))
    
    if color_name == 'red' and 'red2' in _colors:
        c2 = _colors['red2']
        mask2 = cv2.inRange(hsv_image, np.array(c2['low']), np.array(c2['high']))
        mask = cv2.bitwise_or(mask, mask2)
    
    # Aggressive morphological ops to merge broken contours
    kernel_small = np.ones((5, 5), np.uint8)
    kernel_large = np.ones((15, 15), np.uint8)
    
    # Remove noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
    # Aggressively close gaps (merges split detections from specular highlights)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_large)
    # Dilate slightly to connect nearby fragments
    mask = cv2.dilate(mask, kernel_small, iterations=1)
    # Erode back to restore size
    mask = cv2.erode(mask, kernel_small, iterations=1)
    
    return mask


def iou(box1, box2):
    """Intersection over union of two boxes (x,y,w,h)."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1+w1, x2+w2)
    yi2 = min(y1+h1, y2+h2)
    
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    
    inter = (xi2 - xi1) * (yi2 - yi1)
    union = w1*h1 + w2*h2 - inter
    return inter / union if union > 0 else 0


def nms(detections, iou_thresh=IOU_THRESHOLD):
    """Non-maximum suppression: merge overlapping detections, keep largest."""
    if not detections:
        return []
    
    # Sort by area (largest first)
    detections = sorted(detections, key=lambda d: d['area'], reverse=True)
    keep = []
    
    while detections:
        best = detections.pop(0)
        keep.append(best)
        
        # Remove detections that overlap too much with best
        detections = [d for d in detections if iou(best['bbox'], d['bbox']) < iou_thresh]
    
    return keep


def find_cans(color_image, depth_frame, target_color=None):
    """Find cans using color filtering + NMS."""
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    colors_to_check = [target_color] if target_color else ['red', 'green', 'yellow']
    all_cans = []
    
    for color_name in colors_to_check:
        mask = detect_color(hsv, color_name)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (MIN_CONTOUR_AREA < area < MAX_CONTOUR_AREA):
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w // 2, y + h // 2
            
            # Sample depth
            distances = []
            for dx in range(-5, 6, 2):
                for dy in range(-5, 6, 2):
                    px, py = cx + dx, cy + dy
                    if 0 <= px < IMAGE_WIDTH and 0 <= py < IMAGE_HEIGHT:
                        d = depth_frame.get_distance(px, py)
                        if 0.1 < d < 5.0:
                            distances.append(d)
            
            all_cans.append({
                'color': color_name,
                'x': cx,
                'y': cy,
                'distance': np.median(distances) if distances else None,
                'area': area,
                'bbox': (x, y, w, h)
            })
    
    # Apply NMS to remove duplicates/overlaps
    all_cans = nms(all_cans)
    
    # Sort by distance
    all_cans.sort(key=lambda c: c['distance'] if c['distance'] else float('inf'))
    return all_cans


def find_closest_can(target_color=None):
    init_camera()
    color_image, depth_frame = get_frames()
    if color_image is None:
        return None
    cans = find_cans(color_image, depth_frame, target_color)
    return cans[0] if cans else None


def detect_and_display():
    """Live detection. Press 'q' to quit, 'm' to show masks."""
    init_camera()
    print("Press 'q' to quit, 'm' to toggle mask view")
    show_masks = False
    
    while True:
        color_image, depth_frame = get_frames()
        if color_image is None:
            continue
        
        hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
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
        
        if show_masks:
            red_mask = detect_color(hsv, 'red')
            green_mask = detect_color(hsv, 'green')
            yellow_mask = detect_color(hsv, 'yellow')
            combined = np.zeros_like(color_image)
            combined[:,:,2] = red_mask
            combined[:,:,1] = green_mask
            combined[:,:,0] = yellow_mask  # blue channel for yellow visibility
            cv2.imshow('Masks (R=red, G=green, B=yellow)', combined)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            show_masks = not show_masks
            if not show_masks:
                cv2.destroyWindow('Masks (R=red, G=green, B=yellow)')
    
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
