"""
Remote Can Detection Client (runs on Pi)
Sends frames to laptop server for YOLOv8 inference.

This is a drop-in replacement for can_detection.py - same interface,
but inference happens on your laptop instead of the Pi.

Usage:
    from remote_detection import init_camera, find_cans, find_closest_can
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import requests
import time

# Server configuration - UPDATE THIS to your laptop's IP
SERVER_URL = "http://192.168.1.100:5000"  # <-- Change this!

# Camera settings
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
JPEG_QUALITY = 80  # Balance between size and quality

# Module state
_pipeline = None
_align = None
_session = None  # Reuse HTTP connection


def init_camera():
    """Initialize RealSense camera."""
    global _pipeline, _align, _session
    
    if _pipeline is not None:
        return
    
    _pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.z16, 30)
    _pipeline.start(config)
    _align = rs.align(rs.stream.color)
    
    # Create persistent session for connection reuse
    _session = requests.Session()
    
    print("Camera initialized")
    
    # Test server connection
    try:
        resp = _session.get(f"{SERVER_URL}/health", timeout=2)
        if resp.status_code == 200:
            print(f"Connected to detection server at {SERVER_URL}")
        else:
            print(f"Warning: Server returned status {resp.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"Warning: Could not connect to server at {SERVER_URL}: {e}")
        print("Make sure detection_server.py is running on your laptop!")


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


def send_for_detection(color_image):
    """
    Send image to server and get detections.
    
    Returns:
        List of detection dicts, or empty list on error
    """
    try:
        # Encode as JPEG
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        _, jpeg_data = cv2.imencode('.jpg', color_image, encode_params)
        
        # Send to server
        resp = _session.post(
            f"{SERVER_URL}/detect",
            data=jpeg_data.tobytes(),
            headers={'Content-Type': 'application/octet-stream'},
            timeout=1.0  # 1 second timeout
        )
        
        if resp.status_code == 200:
            return resp.json()
        else:
            print(f"Server error: {resp.status_code}")
            return {'detections': [], 'count': 0}
    
    except requests.exceptions.Timeout:
        print("Detection timeout - server too slow or unreachable")
        return {'detections': [], 'count': 0}
    except requests.exceptions.RequestException as e:
        print(f"Detection request failed: {e}")
        return {'detections': [], 'count': 0}


def find_cans(color_image, depth_frame, target_color=None):
    """
    Find cans in the image using remote detection.
    
    API-compatible with can_detection.py
    
    Args:
        color_image: BGR image from RealSense
        depth_frame: Depth frame from RealSense  
        target_color: 'red', 'green', 'yellow', or None for all
    
    Returns:
        List of dicts with keys:
            'color': 'red', 'green', or 'yellow'
            'x': x pixel coordinate of center
            'y': y pixel coordinate of center
            'distance': distance in meters
            'area': approximate contour area in pixels
            'bbox': (x, y, w, h) bounding box
    """
    # Get detections from server
    result = send_for_detection(color_image)
    detections = result.get('detections', [])
    
    cans = []
    for det in detections:
        # Filter by color if specified
        det_color = det['class']  # Model outputs 'red', 'green', 'yellow'
        if target_color and det_color != target_color:
            continue
        
        bbox = det['bbox']
        cx, cy = bbox['cx'], bbox['cy']
        
        # Get distance from depth frame
        distances = []
        for dx in range(-5, 6, 2):
            for dy in range(-5, 6, 2):
                px, py = cx + dx, cy + dy
                if 0 <= px < IMAGE_WIDTH and 0 <= py < IMAGE_HEIGHT:
                    d = depth_frame.get_distance(px, py)
                    if 0.1 < d < 5.0:
                        distances.append(d)
        
        distance = np.median(distances) if distances else None
        
        # Calculate approximate area
        area = bbox['width'] * bbox['height']
        
        cans.append({
            'color': det_color,
            'x': cx,
            'y': cy,
            'distance': distance,
            'area': area,
            'bbox': (bbox['x1'], bbox['y1'], bbox['width'], bbox['height']),
            'confidence': det['confidence']
        })
    
    # Sort by distance
    cans.sort(key=lambda c: c['distance'] if c['distance'] else float('inf'))
    
    return cans


def find_closest_can(target_color=None):
    """
    Find the closest can of specified color.
    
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


def detect_and_display(show_window=True):
    """
    Continuous detection with display.
    Press 'q' to quit.
    """
    init_camera()
    
    print("Detecting cans (remote)... Press 'q' to quit")
    
    frame_times = []
    
    while True:
        start_time = time.time()
        
        color_image, depth_frame = get_frames()
        if color_image is None:
            continue
        
        cans = find_cans(color_image, depth_frame)
        
        frame_time = time.time() - start_time
        frame_times.append(frame_time)
        if len(frame_times) > 30:
            frame_times.pop(0)
        fps = 1.0 / np.mean(frame_times)
        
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
                conf_str = f"{can['confidence']:.0%}"
                label = f"{can['color']} {dist_str} {conf_str}"
                cv2.putText(display, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr, 2)
                
                cv2.circle(display, (can['x'], can['y']), 5, color_bgr, -1)
            
            # Show stats
            cv2.putText(display, f"Cans: {len(cans)} | FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.imshow('Remote Can Detection', display)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cv2.destroyAllWindows()


def cleanup():
    """Stop camera."""
    global _pipeline, _session
    if _pipeline:
        _pipeline.stop()
        _pipeline = None
    if _session:
        _session.close()
        _session = None


# Convenience functions (same as can_detection.py)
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
