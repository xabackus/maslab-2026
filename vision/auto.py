"""
Main file. 

This script implements the complete autonomous cycle:
1. Approach can (can must be within 8 inches away - encoders to drive forward a calculated 4 inches)
2. Close the claw
3. Grab the can (can must be within 2 inches away - encoders to grab the can)
4. Find zone (can must be within 2 inches away - encoders to find the zone)
5. Approach zone (zone must be within 2 inches away - encoders to approach the zone)
6. Release the can (zone must be within 2 inches away - encoders to release the can)
"""

# Imports 
import time
import sys
from pathlib import Path
import cv2
import numpy as np
import board
import busio
from raven import Raven
from adafruit_bno08x.i2c import BNO08X_I2C
from adafruit_bno08x import BNO_REPORT_ROTATION_VECTOR
import pyrealsense2 as rs
from config import (
    # Camera
    FRAME_WIDTH, FRAME_HEIGHT, FRAME_RATE, CAMERA_HEIGHT_CM, ANGLE,
    # Depth
    MIN_DEPTH_M, MAX_DEPTH_M,
    # Motor configuration
    WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV,
    TURN_MAX_SPEED, TURN_MIN_SPEED, MOVE_MAX_SPEED, MOVE_MIN_SPEED, HEADING_KP,
    # Claw configuration
    CLAW_OPEN_POSITION, CLAW_CLOSE_POSITION, CLAW_REACH_INCHES,
    # Detection thresholds
    MIN_CONFIDENCE, BBOX_MARGIN, MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX,
    # Blue boundary safety
    BLUE_SAFETY_DISTANCE_M, SAFETY_DISTANCE_M,
    # Visual servoing parameters
    STEERING_KP, MAX_STEERING, GRAB_DISTANCE_INCHES, DRIVE_SPEED, MIN_DRIVE_SPEED,
    # Approach parameters
    CAMERA_TO_FRONT_OFFSET_INCHES, APPROACH_CLOSE_THRESHOLD_INCHES,
    APPROACH_MAX_LOOPS, APPROACH_MAX_LOST_FRAMES, APPROACH_MAX_CONSECUTIVE_CAN_LOSS,
    BLIND_FINISH_MAX_DISTANCE_INCHES,
    # Main sequence distance thresholds
    APPROACH_CAN_DISTANCE_INCHES, APPROACH_CAN_MOVE_INCHES,
    GRAB_CAN_DISTANCE_INCHES, FIND_ZONE_DISTANCE_INCHES,
    APPROACH_ZONE_DISTANCE_INCHES, RELEASE_CAN_DISTANCE_INCHES,
    # Initial movement
    INITIAL_RUN_DISTANCE_INCHES, INITIAL_RUN_SPEED,
    # Timing delays
    MOTOR_STOP_DELAY, CLAW_OPERATION_DELAY, MOTOR_RECOVERY_DELAY,
    FRAME_PROCESS_DELAY, TURN_SETTLE_DELAY,
    # Frame display settings
    DISPLAY_WINDOW_NAME, SHOW_DEPTH_OVERLAY,
    # Model path
    MODEL_PATH,
)
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from motor import Motor
from claw import Claw
from utils import (
    get_horizontal_distance,
    is_fully_visible,
    is_ready_to_measure,
    get_best_can,
    blue_blocks_path,
    approach_can_iterative,
    get_bottom_midpoint_pixel,
)

# ============================================================================
# MAIN MOTOR CONTROL
# ============================================================================

def go_forward_fast(motor, distance_inches):
    """
    Go forward as fast as possible (maximum speed on both motors).
    Used for traveling long distances quickly.
    
    Args:
        motor: Motor object
        distance_inches: Distance to travel forward (inches)
    
    Returns:
        actual_distance_inches: Actual distance traveled
    """
    import math
    motor._init()
    
    # Calculate target encoder counts
    COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
    target_counts = distance_inches * COUNTS_PER_INCH
    
    # Reset encoders
    motor._raven.set_motor_encoder(motor._L, 0)
    motor._raven.set_motor_encoder(motor._R, 0)
    
    # Drive forward at maximum speed with encoder-based correction
    while True:
        left_counts = abs(motor._raven.get_motor_encoder(motor._L))
        right_counts = abs(motor._raven.get_motor_encoder(motor._R))
        avg_counts = (left_counts + right_counts) / 2
        
        if avg_counts >= target_counts:
            motor.stop()
            break
        
        # Use maximum speed with encoder correction for straight-line travel
        motor.drive_forward_continuous(MOVE_MAX_SPEED, 0)  # No steering, just encoder correction
        time.sleep(0.01)
    
    # Calculate actual distance traveled
    final_left = abs(motor._raven.get_motor_encoder(motor._L))
    final_right = abs(motor._raven.get_motor_encoder(motor._R))
    final_avg = (final_left + final_right) / 2
    actual_distance = final_avg / COUNTS_PER_INCH
    
    return actual_distance


def approach_can(motor, camera, yolo_detector, can_detection=None):
    """
    Approach a can assuming it's within APPROACH_CAN_DISTANCE_INCHES (8 inches).
    Uses encoders to help move towards it precisely.
    
    Args:
        motor: Motor object
        camera: Camera object with get_depth() method
        yolo_detector: YOLODetector object
        can_detection: Optional initial can detection (if None, will detect from frame)
    
    Returns:
        (success: bool, final_distance_inches: float, message: str)
    """
    motor._init()
    
    # Reset encoders for precise tracking
    motor._raven.set_motor_encoder(motor._L, 0)
    motor._raven.set_motor_encoder(motor._R, 0)
    
    # Get initial can detection if not provided, always pick closest can
    if can_detection is None:
        img, _ = camera.get_frames()
        if img is None:
            return False, 0, "No camera frame"
        dets = yolo_detector.detect(img, camera.get_depth_at_box)
        cans = [d for d in dets if d.is_can and d.depth_m > 0]
        if not cans:
            return False, 0, "No can detected"
        # Pick the closest can (smallest depth)
        can_detection = min(cans, key=lambda c: c.depth_m)
    
    original_can_color = can_detection.class_name if can_detection.is_can else None
    
    # Target distance: APPROACH_CAN_MOVE_INCHES (4 inches) from robot front
    TARGET_DISTANCE_INCHES = APPROACH_CAN_MOVE_INCHES
    DISTANCE_TOLERANCE_INCHES = 0.5
    
    last_distance = None
    
    max_loops = 100  # Safety limit
    loop_count = 0
    
    while loop_count < max_loops:
        loop_count += 1
        
        # Get fresh frame and detect can
        img, _ = camera.get_frames()
        if img is None:
            motor.stop()
            return False, last_distance or 0, "Lost camera feed"
        
        dets = yolo_detector.detect(img, camera.get_depth_at_box)
        
        # Find the closest can (prefer same color if available, otherwise any closest can)
        cans_with_depth = [d for d in dets if d.is_can and d.depth_m > 0]
        
        if not cans_with_depth:
            # Lost sight of can - if we're close enough, use encoder-based finish
            if last_distance is not None and last_distance <= APPROACH_CAN_DISTANCE_INCHES:
                remaining = last_distance - TARGET_DISTANCE_INCHES
                if remaining > 0:
                    motor.stop()
                    time.sleep(MOTOR_STOP_DELAY)
                    actual_move = motor.move(remaining)
                    return True, last_distance - actual_move, f"Blind finish: moved {actual_move:.1f}in"
            motor.stop()
            return False, last_distance or 0, "Lost sight of can"
        
        # Prefer same color can if available, otherwise pick closest
        same_color_cans = [d for d in cans_with_depth if original_can_color and d.class_name == original_can_color]
        if same_color_cans:
            can = min(same_color_cans, key=lambda c: c.depth_m)
        else:
            # Pick closest can regardless of color
            can = min(cans_with_depth, key=lambda c: c.depth_m)
        
        # Get distance to can using bottom midpoint pixel
        bottom_px, bottom_py = get_bottom_midpoint_pixel(can)
        depth_m = camera.get_depth(bottom_px, bottom_py)
        
        if depth_m <= 0:
            time.sleep(FRAME_PROCESS_DELAY)
            continue
        
        # Calculate horizontal distance
        horiz_cm = get_horizontal_distance(depth_m * 100)
        horiz_in = horiz_cm / 2.54
        robot_front_distance = horiz_in - CAMERA_TO_FRONT_OFFSET_INCHES
        
        last_distance = robot_front_distance
        
        # Check if we're close enough
        error = robot_front_distance - TARGET_DISTANCE_INCHES
        abs_error = abs(error)
        
        if abs_error <= DISTANCE_TOLERANCE_INCHES:
            motor.stop()
            return True, robot_front_distance, f"Reached target distance: {robot_front_distance:.1f}in"
        
        if error <= 0:
            motor.stop()
            return True, robot_front_distance, f"Past target: {robot_front_distance:.1f}in"
        
        # Calculate steering correction based on x-offset
        x_offset = can.center[0] - FRAME_WIDTH // 2
        steering = -x_offset * STEERING_KP
        steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
        
        # Calculate speed based on error (slow down as approaching)
        base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, abs_error * 2))
        
        # Drive forward with steering correction and encoder correction
        motor.drive_forward_continuous(base_speed, steering)
        
        time.sleep(FRAME_PROCESS_DELAY)
    
    # Max loops reached
    motor.stop()
    return False, last_distance or 0, f"Max loops reached, final distance: {last_distance:.1f}in"


def approach_zone(motor, camera, yolo_detector, hsv_detector, zone_color=None, initial_drive_inches=12):
    """
    Approach a zone by:
    1. Turning around (180 degrees)
    2. Driving forward at max speed for a short time
    3. Calculating the middle point of the zone box
    4. Approaching until 8 inches from the midpoint
    5. Calculating safe entry point: (closest boundary pixel + farthest boundary pixel) / 2
    6. Traveling that straight line distance using encoders
    
    Args:
        motor: Motor object
        camera: Camera object with get_depth() method
        yolo_detector: YOLODetector object
        hsv_detector: BlueBoundaryDetector object
        zone_color: Optional zone color to look for (e.g., 'red', 'green', 'yellow')
        initial_drive_inches: Distance to drive forward initially (default: 12 inches)
    
    Returns:
        (success: bool, final_distance_inches: float, message: str)
    """
    import math
    
    motor._init()
    
    # Step 1: Turn around (180 degrees)
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    motor.turn(180)
    time.sleep(TURN_SETTLE_DELAY)
    
    # Step 2: Drive forward at max speed for short time
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    go_forward_fast(motor, initial_drive_inches)
    time.sleep(MOTOR_STOP_DELAY)
    
    # Step 3: Detect zone and calculate midpoint
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    
    img, _ = camera.get_frames()
    if img is None:
        return False, 0, "No camera frame"
    
    dets = yolo_detector.detect(img, camera.get_depth_at_box)
    zones = [d for d in dets if d.is_zone and d.depth_m > 0]
    
    # Filter by color if specified
    if zone_color:
        zones = [z for z in zones if zone_color in z.class_name]
    
    if not zones:
        return False, 0, f"No zone detected (color: {zone_color or 'any'})"
    
    # Pick closest zone
    zone = min(zones, key=lambda z: z.depth_m)
    
    # Calculate zone midpoint (center of bbox)
    x, y, w, h = zone.bbox
    zone_midpoint_x = x + w // 2
    zone_midpoint_y = y + h // 2
    
    # Step 4: Approach until 8 inches from midpoint
    TARGET_DISTANCE_FROM_MIDPOINT = APPROACH_ZONE_DISTANCE_INCHES  # 8 inches
    DISTANCE_TOLERANCE_INCHES = 0.5
    
    motor._init()
    motor._raven.set_motor_encoder(motor._L, 0)
    motor._raven.set_motor_encoder(motor._R, 0)
    
    max_loops = 100
    loop_count = 0
    last_distance = None
    
    while loop_count < max_loops:
        loop_count += 1
        
        img, _ = camera.get_frames()
        if img is None:
            motor.stop()
            return False, last_distance or 0, "Lost camera feed"
        
        dets = yolo_detector.detect(img, camera.get_depth_at_box)
        zones = [d for d in dets if d.is_zone and d.depth_m > 0]
        
        if zone_color:
            zones = [z for z in zones if zone_color in z.class_name]
        
        if not zones:
            motor.stop()
            return False, last_distance or 0, "Lost sight of zone"
        
        # Find same zone (by color and proximity)
        current_zone = None
        for z in zones:
            if zone_color and zone_color in z.class_name:
                current_zone = z
                break
        
        if current_zone is None:
            current_zone = min(zones, key=lambda z: z.depth_m)
        
        # Recalculate midpoint
        x, y, w, h = current_zone.bbox
        zone_midpoint_x = x + w // 2
        zone_midpoint_y = y + h // 2
        
        # Get distance to midpoint
        depth_m = camera.get_depth(zone_midpoint_x, zone_midpoint_y)
        if depth_m <= 0:
            time.sleep(FRAME_PROCESS_DELAY)
            continue
        
        horiz_cm = get_horizontal_distance(depth_m * 100)
        horiz_in = horiz_cm / 2.54
        robot_front_distance = horiz_in - CAMERA_TO_FRONT_OFFSET_INCHES
        last_distance = robot_front_distance
        
        # Check if close enough
        error = robot_front_distance - TARGET_DISTANCE_FROM_MIDPOINT
        abs_error = abs(error)
        
        if abs_error <= DISTANCE_TOLERANCE_INCHES:
            motor.stop()
            break
        
        if error <= 0:
            motor.stop()
            break
        
        # Calculate steering to center on zone midpoint
        x_offset = zone_midpoint_x - FRAME_WIDTH // 2
        steering = -x_offset * STEERING_KP
        steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
        
        # Calculate speed
        base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, abs_error * 2))
        
        motor.drive_forward_continuous(base_speed, steering)
        time.sleep(FRAME_PROCESS_DELAY)
    
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    
    # Step 5: Calculate safe entry point using boundary
    # Get fresh frame with blue boundary detection
    img, _ = camera.get_frames()
    if img is None:
        return False, last_distance or 0, "No frame for boundary calculation"
    
    blue_dets = hsv_detector.detect(img, camera.get_depth)
    
    if not blue_dets:
        return False, last_distance or 0, "No blue boundary detected"
    
    # Find boundary points relative to zone
    # Get zone bbox again
    dets = yolo_detector.detect(img, camera.get_depth_at_box)
    zones = [d for d in dets if d.is_zone and d.depth_m > 0]
    if zone_color:
        zones = [z for z in zones if zone_color in z.class_name]
    
    if not zones:
        return False, last_distance or 0, "Zone lost during boundary calculation"
    
    zone = min(zones, key=lambda z: z.depth_m)
    x, y, w, h = zone.bbox
    zone_center_x = x + w // 2
    zone_center_y = y + h // 2
    
    # Calculate closest and farthest boundary points from robot's perspective
    # Robot is at center bottom of frame (approximately)
    robot_pixel_x = FRAME_WIDTH // 2
    robot_pixel_y = FRAME_HEIGHT - 1
    
    closest_boundary_point = None
    farthest_boundary_point = None
    closest_distance = float('inf')
    farthest_distance = 0
    
    # Sample boundary points from blue detections
    for blue_det in blue_dets:
        bx, by = blue_det.center
        # Calculate distance from robot to boundary point
        pixel_distance = math.sqrt((bx - robot_pixel_x)**2 + (by - robot_pixel_y)**2)
        
        if pixel_distance < closest_distance:
            closest_distance = pixel_distance
            closest_boundary_point = (bx, by)
        
        if pixel_distance > farthest_distance:
            farthest_distance = pixel_distance
            farthest_boundary_point = (bx, by)
    
    if closest_boundary_point is None or farthest_boundary_point is None:
        return False, last_distance or 0, "Could not calculate boundary points"
    
    # Calculate safe entry point: midpoint between closest and farthest boundary points
    safe_entry_x = (closest_boundary_point[0] + farthest_boundary_point[0]) // 2
    safe_entry_y = (closest_boundary_point[1] + farthest_boundary_point[1]) // 2
    
    # Get depth at safe entry point
    safe_entry_depth_m = camera.get_depth(safe_entry_x, safe_entry_y)
    if safe_entry_depth_m <= 0:
        return False, last_distance or 0, "No depth at safe entry point"
    
    # Calculate distance to safe entry point
    safe_entry_horiz_cm = get_horizontal_distance(safe_entry_depth_m * 100)
    safe_entry_horiz_in = safe_entry_horiz_cm / 2.54
    safe_entry_distance = safe_entry_horiz_in - CAMERA_TO_FRONT_OFFSET_INCHES
    
    # Step 6: Travel to safe entry point using encoders
    if safe_entry_distance > last_distance:
        # Need to move forward
        move_distance = safe_entry_distance - last_distance
    else:
        # Need to move backward
        move_distance = safe_entry_distance - last_distance
    
    if abs(move_distance) > 0.5:  # Only move if meaningful distance
        actual_move = motor.move(move_distance)
        final_distance = last_distance + actual_move
        return True, final_distance, f"Reached safe entry point, moved {actual_move:.1f}in"
    
    return True, last_distance or 0, f"Already at safe entry point: {last_distance:.1f}in"


# ============================================================================
# FUNCTION FOR FIRST CAN SEQUENCE
# ============================================================================

def first_can_sequence(camera=None, motor=None, claw=None, yolo_detector=None, hsv_detector=None):
    """
    Complete first can sequence:
    1. Go forward fast (initial run - 2 meters)
    2. Approach can (within 8 inches, approach to 4 inches)
    3. Grab can (close claw)
    4. Approach zone (turn around, drive forward, approach zone)
    5. Release can (open claw)
    
    Args:
        camera: Optional RealSenseCamera object (creates if None)
        motor: Optional Motor object (creates if None)
        claw: Optional Claw object (creates if None)
        yolo_detector: Optional YOLODetector object (creates if None)
        hsv_detector: Optional BlueBoundaryDetector object (creates if None)
    
    Returns:
        (success: bool, message: str)
    """
    # Initialize components if not provided
    if camera is None:
        camera = RealSenseCamera()
        camera.start()
        # Warm up camera
        for _ in range(10):
            img, _ = camera.get_frames()
            if img is not None:
                break
            time.sleep(0.1)
    
    if motor is None:
        motor = Motor()
    
    if claw is None:
        claw = Claw()
    
    if yolo_detector is None:
        yolo_detector = YOLODetector()
    
    if hsv_detector is None:
        hsv_detector = BlueBoundaryDetector()
    
    print("\n" + "="*50)
    print("STARTING FIRST CAN SEQUENCE")
    print("="*50)
    
    # Step 1: Go forward fast (initial run - 2 meters)
    print(f"\n[STEP 1] Going forward fast for {INITIAL_RUN_DISTANCE_INCHES:.1f} inches ({INITIAL_RUN_DISTANCE_INCHES/39.37:.2f} meters)...")
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    actual_distance = go_forward_fast(motor, INITIAL_RUN_DISTANCE_INCHES)
    print(f"[STEP 1] ✓ Traveled {actual_distance:.1f} inches")
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    
    # Step 2: Approach can
    print(f"\n[STEP 2] Approaching can (target: {APPROACH_CAN_MOVE_INCHES} inches from robot front)...")
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    success, final_distance, message = approach_can(motor, camera, yolo_detector)
    if not success:
        motor.stop()
        return False, f"Step 2 failed (approach can): {message}"
    print(f"[STEP 2] ✓ {message}")
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    
    # Step 3: Grab can
    print(f"\n[STEP 3] Grabbing can...")
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    claw.grab()
    print(f"[STEP 3] ✓ Can grabbed successfully")
    time.sleep(MOTOR_RECOVERY_DELAY)
    
    # Step 4: Approach zone
    print(f"\n[STEP 4] Approaching zone...")
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    
    # Detect can color to find matching zone
    img, _ = camera.get_frames()
    if img is None:
        motor.stop()
        return False, "Step 4 failed: No camera frame for zone detection"
    
    dets = yolo_detector.detect(img, camera.get_depth_at_box)
    cans = [d for d in dets if d.is_can]
    
    zone_color = None
    if cans:
        held_can = min(cans, key=lambda c: c.depth_m if c.depth_m > 0 else float('inf'))
        zone_color = held_can.class_name.replace('_can', '')
        print(f"[STEP 4] Detected can color: {zone_color}, looking for {zone_color}_zone")
    
    success, final_distance, message = approach_zone(
        motor, camera, yolo_detector, hsv_detector, 
        zone_color=zone_color, 
        initial_drive_inches=12
    )
    if not success:
        motor.stop()
        return False, f"Step 4 failed (approach zone): {message}"
    print(f"[STEP 4] ✓ {message}")
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    
    # Step 5: Release can
    print(f"\n[STEP 5] Releasing can...")
    motor.stop()
    time.sleep(MOTOR_STOP_DELAY)
    claw.release()
    print(f"[STEP 5] ✓ Can released successfully")
    
    print("\n" + "="*50)
    print("FIRST CAN SEQUENCE COMPLETE!")
    print("="*50 + "\n")
    
    motor.stop()
    return True, "First can sequence completed successfully"


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import threading
    
    # Initialize components
    print("Initializing components...")
    camera = RealSenseCamera()
    motor = Motor()
    claw = Claw()
    yolo_detector = YOLODetector()
    hsv_detector = BlueBoundaryDetector()
    
    # Start camera
    print("Starting camera...")
    camera.start()
    
    # Warm up camera
    print("Warming up camera...")
    for i in range(10):
        img, _ = camera.get_frames()
        if img is not None:
            print(f"  Frame {i+1}/10 received")
        time.sleep(0.1)
    
    print("Camera ready!\n")
    
    # Status for display
    status_msg = "Ready - Press SPACE to start autonomous sequence"
    sequence_running = False
    sequence_complete = False
    sequence_result = None
    show_depth = SHOW_DEPTH_OVERLAY  # Local variable for toggling
    
    # Create display window
    cv2.namedWindow(DISPLAY_WINDOW_NAME)
    
    # FPS tracking
    fps = 0
    fps_count = 0
    fps_time = time.time()
    
    print("="*60)
    print("AUTONOMOUS FIRST CAN SEQUENCE")
    print("="*60)
    print(f"Window: {DISPLAY_WINDOW_NAME}")
    print("Controls:")
    print("  SPACE - Start autonomous sequence")
    print("  q/ESC - Quit")
    print("  s     - Save screenshot")
    print("  d     - Toggle depth overlay")
    print("="*60 + "\n")
    
    try:
        while True:
            # Get frame
            color_img, depth_img = camera.get_frames()
            if color_img is None:
                time.sleep(0.1)
                continue
            
            # Detect objects
            yolo_dets = yolo_detector.detect(color_img, camera.get_depth_at_box)
            blue_dets = hsv_detector.detect(color_img, camera.get_depth)
            
            # Update FPS
            fps_count += 1
            if time.time() - fps_time >= 1.0:
                fps = fps_count
                fps_count = 0
                fps_time = time.time()
            
            # Draw detections
            display = color_img.copy()
            display = yolo_detector.draw(display, yolo_dets)
            display = hsv_detector.draw(display, blue_dets)
            
            # Add depth overlay if enabled
            if show_depth and depth_img is not None and depth_img.max() > 0:
                depth_vis = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth_img, alpha=0.03), 
                    cv2.COLORMAP_JET
                )
                small = cv2.resize(depth_vis, (depth_vis.shape[1]//4, depth_vis.shape[0]//4))
                h_disp, w_disp = display.shape[:2]
                y_offset = 10
                x_offset = w_disp - small.shape[1] - 10
                if y_offset + small.shape[0] < h_disp and x_offset >= 0:
                    display[y_offset:y_offset+small.shape[0], x_offset:x_offset+small.shape[1]] = small
            
            # Add status overlay
            h, w = display.shape[:2]
            
            # Top bar
            cv2.rectangle(display, (0, 0), (w, 50), (40, 40, 40), -1)
            cv2.putText(display, f"FPS: {fps} | YOLO: {len(yolo_dets)} | BLUE: {len(blue_dets)}", 
                       (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Status message
            if sequence_running:
                status_color = (0, 255, 255)  # Yellow - running
                status_text = "AUTONOMOUS SEQUENCE RUNNING..."
            elif sequence_complete:
                if sequence_result and sequence_result[0]:
                    status_color = (0, 255, 0)  # Green - success
                    status_text = f"SUCCESS: {sequence_result[1]}"
                else:
                    status_color = (0, 0, 255)  # Red - failed
                    status_text = f"FAILED: {sequence_result[1] if sequence_result else 'Unknown error'}"
            else:
                status_color = (255, 255, 255)  # White - ready
                status_text = status_msg
            
            cv2.putText(display, status_text, (10, 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            
            # Highlight closest can
            cans = [d for d in yolo_dets if d.is_can and d.depth_m > 0]
            if cans:
                closest_can = min(cans, key=lambda c: c.depth_m)
                x, y, w_box, h_box = closest_can.bbox
                cv2.rectangle(display, (x-3, y-3), (x+w_box+3, y+h_box+3), (0, 255, 255), 3)
                label = f"{closest_can.class_name} {closest_can.depth_m*100:.0f}cm"
                cv2.putText(display, label, (x, y-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            # Highlight zones
            zones = [d for d in yolo_dets if d.is_zone]
            for zone in zones:
                x, y, w_box, h_box = zone.bbox
                cv2.rectangle(display, (x-2, y-2), (x+w_box+2, y+h_box+2), (0, 255, 0), 2)
            
            # Show display
            cv2.imshow(DISPLAY_WINDOW_NAME, display)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key in (ord('q'), 27):  # q or ESC
                print("\nQuitting...")
                break
            elif key == ord(' '):  # SPACE - start sequence
                if not sequence_running and not sequence_complete:
                    print("\nStarting autonomous sequence...")
                    sequence_running = True
                    status_msg = "Starting sequence..."
                    
                    # Run sequence in a thread so display can continue updating
                    def run_sequence():
                        global sequence_running, sequence_complete, sequence_result
                        sequence_result = first_can_sequence(
                            camera=camera,
                            motor=motor,
                            claw=claw,
                            yolo_detector=yolo_detector,
                            hsv_detector=hsv_detector
                        )
                        sequence_complete = True
                        sequence_running = False
                    
                    thread = threading.Thread(target=run_sequence, daemon=True)
                    thread.start()
            elif key == ord('s'):  # Save screenshot
                filename = f'autonomous_snap_{int(time.time())}.png'
                cv2.imwrite(filename, display)
                print(f"Saved screenshot: {filename}")
            elif key == ord('d'):  # Toggle depth overlay
                show_depth = not show_depth
                print(f"Depth overlay: {'ON' if show_depth else 'OFF'}")
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        print("\nCleaning up...")
        motor.stop()
        camera.stop()
        cv2.destroyAllWindows()
        print("Done!")
