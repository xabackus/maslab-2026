"""
Autonomous Strategy System for MASLAB 2026

This module provides strategy classes for autonomous can collection and navigation.
Each strategy is a self-contained object that can be called with run().

Usage:
    from strategies import ThreeCanStrategy, FullCycleStrategy
    
    strategy = ThreeCanStrategy(camera, motor, claw, yolo, hsv)
    success, result = strategy.run()
"""

import time
import sys
import cv2
import numpy as np
from typing import Tuple, Dict

from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from motor import Motor
from claw import Claw
from utils import blue_blocks_path, get_best_can, approach_can_iterative, get_horizontal_distance

# ============================================================================
# CONSTANTS
# ============================================================================

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_RATE = 30
CAMERA_HEIGHT_CM = 51
ANGLE_WITH_X = 58.5

MIN_DEPTH_M = 0.2
MAX_DEPTH_M = 3.0

WHEEL_DIAMETER_INCHES = 3.875
ENCODER_COUNTS_PER_REV = 3200
TURN_MAX_SPEED = 40
TURN_MIN_SPEED = 10
MOVE_MAX_SPEED = 40
MOVE_MIN_SPEED = 15
HEADING_KP = 0.02

CLAW_OPEN_POSITION = -70
CLAW_CLOSE_POSITION = 90
CLAW_REACH_INCHES = 8

MIN_CONFIDENCE = 0.50
BBOX_MARGIN = 10
MIN_CAN_HEIGHT_PX = 50
MAX_CAN_HEIGHT_PX = 300
CENTER_TOLERANCE_PX = 100

BLUE_H_MIN = 90
BLUE_H_MAX = 120
BLUE_S_MIN = 100
BLUE_S_MAX = 255
BLUE_V_MIN = 100
BLUE_V_MAX = 255

BLUE_MIN_AREA = 300
BLUE_MIN_ELONGATION = 3.0

STEERING_KP = 0.15
MAX_STEERING = 10
GRAB_DISTANCE_INCHES = 5.0
DRIVE_SPEED = 20
MIN_DRIVE_SPEED = 12

CAMERA_TO_FRONT_OFFSET_INCHES = 1.3
APPROACH_CLOSE_THRESHOLD_INCHES = 12.0
APPROACH_MAX_LOOPS = 200
APPROACH_MAX_LOST_FRAMES = 5
APPROACH_MAX_CONSECUTIVE_CAN_LOSS = 3
BLIND_FINISH_MAX_DISTANCE_INCHES = 20.0

ROBOT_LENGTH_CM = 27.0
ROBOT_LENGTH_INCHES = ROBOT_LENGTH_CM / 2.54
BLUE_CROSSING_MARGIN_CM = ROBOT_LENGTH_CM / 2.0
BLUE_CROSSING_MARGIN_INCHES = BLUE_CROSSING_MARGIN_CM / 2.54
BLUE_TAPE_WIDTH_CM = 5.08

BLUE_SAFETY_DISTANCE_M = (ROBOT_LENGTH_CM + BLUE_CROSSING_MARGIN_CM + BLUE_TAPE_WIDTH_CM) / 100.0

MOTOR_STOP_BEFORE_CLAW_DELAY = 0.2
CLAW_OPEN_RECOVERY_DELAY = 0.8
CLAW_CLOSE_RECOVERY_DELAY = 0.5
CLAW_GRAB_TOTAL_DELAY = 1.3
CLAW_GRAB_ADDITIONAL_RECOVERY = 0.5

MOTOR_RECOVERY_AFTER_SERVO_DELAY = 0.5
MOTOR_RECOVERY_AFTER_SERVO_BACKWARD_DELAY = 0.8
MOTOR_REINIT_DELAY = 0.2
MOTOR_REINIT_BACKWARD_DELAY = 0.3

MOTOR_STARTUP_DELAY = 0.3
MOTOR_STARTUP_MOVEMENT_DELAY = 0.4

FRAME_PROCESS_DELAY = 0.1
TURN_SETTLE_DELAY = 0.3
MOTOR_STOP_DELAY = 0.2

APPROACH_PATH_MARGIN_INCHES = 2.0

SEARCH_FORWARD_SPEED = 20  # Speed for continuous forward movement
SEARCH_TURN_ANGLE = 30  # Reduced from 45 - smaller turns
SEARCH_MOVE_DISTANCE = 6  # Small forward increments during continuous search
SEARCH_BACKUP_DISTANCE = 12
MAX_SEARCH_ATTEMPTS = 20
SEARCH_FORWARD_BEFORE_TURN = 20  # Move forward MANY times before turning (rarely turn)
SEARCH_CONTINUOUS_FORWARD_TIME = 2.0  # Move forward continuously for N seconds before checking

MULTI_CAN_BACKUP_DISTANCE_INCHES = 18
MULTI_CAN_SEARCH_TURN_ANGLE = 30
MULTI_CAN_SEARCH_TURNS = 12
MULTI_CAN_MIN_DISTANCE_INCHES = 24

ZONE_APPROACH_DISTANCE_INCHES = 6
ZONE_SEARCH_TURNS = 12
ZONE_TURN_ANGLE = 30


# ============================================================================
# BLUE BOUNDARY GUARD
# ============================================================================

class BlueBoundaryGuard:
    """Monitor and enforce blue boundary safety limits.
    
    Continuously tracks the nearest blue boundary point and prevents
    robot from getting too close. Used by all strategies that move forward.
    """
    
    def __init__(self, camera, hsv_detector, safety_distance_m=None):
        """Initialize blue boundary guard.
        
        Args:
            camera: RealSenseCamera object
            hsv_detector: BlueBoundaryDetector object
            safety_distance_m: Safety distance in meters (defaults to BLUE_SAFETY_DISTANCE_M)
        """
        self.camera = camera
        self.hsv = hsv_detector
        self.safety_distance_m = safety_distance_m or BLUE_SAFETY_DISTANCE_M
        self.nearest_blue_distance = float('inf')
        self.nearest_blue_pixel = None
        
    def update(self):
        """Update blue boundary detection and tracking."""
        # Ensure camera is started before use
        if self.camera._pipeline is None:
            self.camera.start()
        
        img, _ = self.camera.get_frames()
        if img is None:
            return
        
        blue_dets = self.hsv.detect(img, self.camera.get_depth)
        
        if not blue_dets:
            self.nearest_blue_distance = float('inf')
            self.nearest_blue_pixel = None
            return
        
        nearest_blue = min(blue_dets, key=lambda b: b.depth_m if b.depth_m > 0 else float('inf'))
        
        if nearest_blue.depth_m > 0 and nearest_blue.depth_m < self.nearest_blue_distance:
            self.nearest_blue_distance = nearest_blue.depth_m
            self.nearest_blue_pixel = nearest_blue.center
    
    def is_safe_to_advance(self):
        """Check if safe to move forward.
        
        Returns:
            True if safe to advance, False if too close to blue boundary
        """
        self.update()
        if self.nearest_blue_distance == float('inf'):
            return True
        return self.nearest_blue_distance > self.safety_distance_m
    


# ============================================================================
# BASE STRATEGY
# ============================================================================

class BaseStrategy:
    """Base class for all autonomous strategies.
    
    Provides common functionality: state management, pause/resume, error handling.
    Subclasses must implement _execute() method.
    """
    
    def __init__(self, camera, motor, claw, yolo, hsv):
        """Initialize base strategy.
        
        Args:
            camera: RealSenseCamera object
            motor: Motor object
            claw: Claw object
            yolo: YOLODetector object
            hsv: BlueBoundaryDetector object
        """
        self.camera = camera
        self.motor = motor
        self.claw = claw
        self.yolo = yolo
        self.hsv = hsv
        self.state = 'idle'
        self.current_step = 0
        self.result = None
        
    def run(self) -> Tuple[bool, Dict]:
        """Execute the strategy.
        
        Returns:
            (success: bool, result: dict)
        """
        self.state = 'running'
        result = self._execute()
        self.state = 'completed'
        self.result = result
        return True, result
    
    def _execute(self) -> Dict:
        """Execute the strategy logic. Override in subclasses.
        
        Returns:
            Dictionary with strategy results
        """
        raise NotImplementedError("Subclasses must implement _execute()")
    
    def pause(self):
        """Pause strategy execution."""
        if self.state == 'running':
            self.motor.stop()
            self.state = 'paused'
    
    def resume(self):
        """Resume paused strategy."""
        if self.state == 'paused':
            self.state = 'running'
    
    def stop(self):
        """Stop strategy execution."""
        self.motor.stop()
        self.state = 'idle'
    
    def _get_frame(self):
        """Get frame with detections. Common helper for all strategies.
        
        Returns:
            (img, yolo_dets, hsv_dets) tuple
            Returns (None, [], []) if camera frame is None
        """
        # Ensure camera is started before use
        if self.camera._pipeline is None:
            self.camera.start()
        
        img, _ = self.camera.get_frames()
        if img is None:
            return None, [], []
        yolo_dets = self.yolo.detect(img, self.camera.get_depth_at_box)
        hsv_dets = self.hsv.detect(img, self.camera.get_depth)
        return img, yolo_dets, hsv_dets
    
    def _check_path_clear(self, blues, target, margin_inches=None):
        """Check if path to target is clear using blue_blocks_path.
        
        Args:
            blues: List of blue boundary detections
            target: Target detection (can or zone)
            margin_inches: Additional margin (default: APPROACH_PATH_MARGIN_INCHES)
        
        Returns:
            (clear: bool, reason: str)
        """
        if not target:
            return False, "No target"
        
        if blue_blocks_path(blues, target):
            return False, "Blue blocks path"
        
        if blues:
            nearest_blue = min(blues, key=lambda b: b.depth_m if b.depth_m > 0 else float('inf'))
            if nearest_blue.depth_m > 0:
                target_distance_m = target.depth_m if hasattr(target, 'depth_m') and target.depth_m > 0 else float('inf')
                if target_distance_m < float('inf'):
                    robot_length_m = ROBOT_LENGTH_CM / 100.0
                    margin_m = (margin_inches or APPROACH_PATH_MARGIN_INCHES) / 39.37
                    if nearest_blue.depth_m < (target_distance_m - robot_length_m - margin_m):
                        return False, "Too close to blue considering robot length"
        
        return True, "Path clear"
    
    def _prepare_motor_after_servo(self, is_backward=False):
        """Prepare motor for operation after servo (voltage recovery pattern)."""
        self.motor.stop()
        recovery_delay = MOTOR_RECOVERY_AFTER_SERVO_BACKWARD_DELAY if is_backward else MOTOR_RECOVERY_AFTER_SERVO_DELAY
        time.sleep(recovery_delay)
        self.motor._raven = None
        reinit_delay = MOTOR_REINIT_BACKWARD_DELAY if is_backward else MOTOR_REINIT_DELAY
        time.sleep(reinit_delay)
    
    def _is_claw_available(self):
        """Check if claw hardware is available.
        
        Returns:
            True if claw can be initialized, False otherwise
        """
        try:
            if self.claw._raven is None:
                self.claw._init()
            return self.claw._raven is not None
        except Exception:
            return False
    
    def _grab_can_with_recovery(self):
        """Grab can with proper voltage recovery delays.
        
        If claw is not available, waits for synchronization time without operating claw.
        """
        self.motor.stop()
        time.sleep(MOTOR_STOP_BEFORE_CLAW_DELAY)
        
        if self._is_claw_available():
            self.claw.grab()
            time.sleep(CLAW_GRAB_ADDITIONAL_RECOVERY)
        else:
            # Claw not available - wait for synchronization time
            # grab() = open() + 0.5s + close() + 0.8s = ~1.3s total
            time.sleep(CLAW_GRAB_TOTAL_DELAY + CLAW_GRAB_ADDITIONAL_RECOVERY)
    
    def _handle_blue_boundary(self):
        """Back up and turn away from blue boundary."""
        self.motor.stop()
        time.sleep(MOTOR_STOP_DELAY)
        self.motor.move(-6)
        time.sleep(MOTOR_STOP_DELAY)
        self.motor.turn(90)
        time.sleep(TURN_SETTLE_DELAY)
    
    def _search_pattern_turn(self, angle):
        """Execute search pattern turn and return frame."""
        self.motor.stop()
        time.sleep(MOTOR_STOP_DELAY)
        self.motor.turn(angle)
        time.sleep(TURN_SETTLE_DELAY)
        return self._get_frame()


# ============================================================================
# FIND FIRST CAN STRATEGY
# ============================================================================

class FindFirstCanStrategy(BaseStrategy):
    """Find and grab the first can encountered.
    
    Behavior:
    - Continuously moves forward while scanning for cans
    - Checks blue boundary before advancing (doesn't cross)
    - When can detected, approaches and grabs it
    - Tracks can color for future matching
    - Synchronizes after claw closes (waits for grab confirmation)
    
    Returns:
        {
            'success': bool,
            'can_color': str,  # e.g., 'red', 'green', 'yellow'
            'final_distance': float  # Final distance to can (inches)
        }
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.first_can_color = None
        self.blue_guard = BlueBoundaryGuard(self.camera, self.hsv)
        self.show_display = True  # Show LIDAR display window
        if self.show_display:
            cv2.namedWindow('First Can Search - LIDAR', cv2.WINDOW_NORMAL)
        
    def _draw_lidar_info(self, display, dets, blues):
        """Draw LIDAR/depth information on display."""
        if display is None:
            return None
        
        h, w = display.shape[:2]
        
        # Draw LIDAR info for cans
        cans = [d for d in dets if d.is_can]
        if cans:
            best_can = get_best_can(dets)
            if best_can:
                x, y, bw, bh = best_can.bbox
                if hasattr(best_can, 'depth_m') and best_can.depth_m > 0:
                    depth_cm = best_can.depth_m * 100
                    horiz_cm = get_horizontal_distance(depth_cm)
                    horiz_in = horiz_cm / 2.54
                    
                    # Draw info box
                    cv2.rectangle(display, (0, h - 100), (w, h), (30, 30, 30), -1)
                    cv2.putText(display, f"CAN DETECTED: {best_can.class_name}", (10, h-75), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(display, f"Depth: {depth_cm:.1f}cm | Horizontal: {horiz_cm:.1f}cm ({horiz_in:.1f}in)", 
                               (10, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    cv2.putText(display, f"Confidence: {best_can.confidence:.0%}", (10, h-25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw status
        cv2.rectangle(display, (0, 0), (w, 30), (40, 40, 40), -1)
        cv2.putText(display, f"SEARCHING FOR FIRST CAN | Cans: {len(cans)} | Blue: {len(blues)}", 
                   (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        return display
    
    def _execute(self) -> Dict:
        """Execute find first can strategy.
        
        Strategy: Move forward continuously, check for cans every frame.
        Only turn rarely (every 20 forward movements) if no can found.
        """
        search_loops = 0
        max_search_loops = 500  # Increased since we're moving forward continuously
        forward_count = 0  # Track forward movements before turning
        
        print("[SEARCH] Starting first can search - moving forward continuously, turning rarely...")
        
        while search_loops < max_search_loops:
            search_loops += 1
            
            if not self.blue_guard.is_safe_to_advance():
                self._handle_blue_boundary()
                forward_count = 0  # Reset after handling boundary
                continue
            
            img, dets, blues = self._get_frame()
            if img is None:
                time.sleep(FRAME_PROCESS_DELAY)
                continue
            
            # Display LIDAR info
            if self.show_display and img is not None:
                display = self.yolo.draw(img.copy())
                display = self.hsv.draw(display)
                display = self._draw_lidar_info(display, dets, blues)
                
                # Add depth visualization
                depth_img = self.camera.depth_image
                if depth_img is not None and depth_img.max() > 0:
                    dv = cv2.applyColorMap(cv2.convertScaleAbs(depth_img, alpha=0.03), cv2.COLORMAP_JET)
                    small = cv2.resize(dv, (dv.shape[1]//4, dv.shape[0]//4))
                    display[10:10+small.shape[0], -small.shape[1]-10:-10] = small
                
                cv2.imshow('First Can Search - LIDAR', display)
                cv2.waitKey(1)
            
            # Log depth/LIDAR info for detected objects
            cans = [d for d in dets if d.is_can]
            if cans:
                best_can = get_best_can(dets)
                if best_can and hasattr(best_can, 'depth_m') and best_can.depth_m > 0:
                    depth_cm = best_can.depth_m * 100
                    horiz_cm = get_horizontal_distance(depth_cm)
                    print(f"[LIDAR] Can detected: depth={depth_cm:.1f}cm, horizontal={horiz_cm:.1f}cm ({horiz_cm/2.54:.1f}in)")
            
            can = get_best_can(dets)
            if can:
                clear, _ = self._check_path_clear(blues, can, APPROACH_PATH_MARGIN_INCHES)
                if clear:
                    self.first_can_color = can.class_name.replace('_can', '')
                    self.motor.stop()  # Stop forward movement when can found
                    print(f"[SEARCH] Can found! Color: {self.first_can_color}")
                    break
            
            # PRIORITY: Move forward continuously, only turn rarely
            if forward_count < SEARCH_FORWARD_BEFORE_TURN:
                # Move forward continuously - this is the main behavior
                self.motor.drive_forward_continuous(SEARCH_FORWARD_SPEED, 0)
                forward_count += 1
                time.sleep(FRAME_PROCESS_DELAY)
            else:
                # Only after moving forward MANY times (20), do a quick scan
                print(f"[SEARCH] Moved forward {forward_count} times, doing quick scan...")
                self.motor.stop()
                forward_count = 0
                
                # Quick scan: turn left 30°, check, turn right 30°, check, return to center
                for angle in [SEARCH_TURN_ANGLE, -SEARCH_TURN_ANGLE]:
                    img, dets, blues = self._search_pattern_turn(angle)
                    can = get_best_can(dets) if img is not None else None
                    if can:
                        clear, _ = self._check_path_clear(blues, can, APPROACH_PATH_MARGIN_INCHES)
                        if clear:
                            self.first_can_color = can.class_name.replace('_can', '')
                            self.motor.stop()
                            print(f"[SEARCH] Can found during scan! Color: {self.first_can_color}")
                            break
                    if self.first_can_color:
                        break
                
                # Return to forward direction
                if not self.first_can_color:
                    self.motor.turn(-SEARCH_TURN_ANGLE)  # Return to forward (net 0°)
                    time.sleep(TURN_SETTLE_DELAY)
                    print("[SEARCH] Scan complete, resuming forward movement...")
        
        if self.show_display:
            cv2.destroyWindow('First Can Search - LIDAR')
        
        if self.first_can_color is None:
            return {'success': False, 'reason': 'No can found after maximum search attempts'}
        
        # Re-acquire can detection for approach
        img, dets, blues = self._get_frame()
        can = get_best_can(dets) if img is not None else None
        if can is None:
            return {'success': False, 'reason': 'Lost can detection before approach'}
        
        # Log initial depth/LIDAR reading
        if hasattr(can, 'depth_m') and can.depth_m > 0:
            depth_cm = can.depth_m * 100
            horiz_cm = get_horizontal_distance(depth_cm)
            print(f"[LIDAR] Approaching can: depth={depth_cm:.1f}cm, horizontal={horiz_cm:.1f}cm ({horiz_cm/2.54:.1f}in)")
        elif hasattr(self.camera, 'get_horizontal_distance'):
            x, y, w, h = can.bbox
            px, py = x + w // 2, y + h // 2
            horiz_cm = self.camera.get_horizontal_distance(px, py)
            if horiz_cm > 0:
                print(f"[LIDAR] Approaching can (LIDAR): horizontal={horiz_cm:.1f}cm ({horiz_cm/2.54:.1f}in)")
        
        success, final_dist, msg = approach_can_iterative(
            can, 
            self.camera, 
            self.motor, 
            self._get_frame,
            offset_inches=CAMERA_TO_FRONT_OFFSET_INCHES,
            close_threshold_inches=APPROACH_CLOSE_THRESHOLD_INCHES
        )
        
        print(f"[LIDAR] Approach complete: final_distance={final_dist:.1f}in, success={success}")
        
        if not success:
            return {'success': False, 'reason': msg, 'can_color': self.first_can_color}
        
        self._grab_can_with_recovery()
        
        return {
            'success': True,
            'can_color': self.first_can_color,
            'final_distance': final_dist
        }


# ============================================================================
# FIND MATCHING CANS STRATEGY
# ============================================================================

class FindMatchingCansStrategy(BaseStrategy):
    """Find and grab cans matching a target color.
    
    Behavior:
    - Moves back from current position to get better view
    - Searches for cans matching target_color
    - Approaches and grabs each matching can found
    - Continues until target_count cans are grabbed
    
    Args:
        target_color: Color to match (e.g., 'red', 'green', 'yellow')
        target_count: Number of matching cans to find (default: 2)
    
    Returns:
        {
            'success': bool,
            'cans_grabbed': int,
            'target_color': str,
            'target_count': int
        }
    """
    
    def __init__(self, target_color, target_count=2, *args, **kwargs):
        """Initialize find matching cans strategy.
        
        Args:
            target_color: Color to match (e.g., 'red', 'green', 'yellow')
            target_count: Number of matching cans to find
        """
        super().__init__(*args, **kwargs)
        self.target_color = target_color
        self.target_count = target_count
        self.cans_grabbed = 0
        self.blue_guard = BlueBoundaryGuard(self.camera, self.hsv)
        
    def _execute(self) -> Dict:
        """Execute find matching cans strategy."""
        if self.cans_grabbed == 0:
            self.motor.stop()
            time.sleep(MOTOR_STOP_DELAY)
            self.motor.move(-SEARCH_BACKUP_DISTANCE)
            time.sleep(TURN_SETTLE_DELAY)
        
        search_attempts = 0
        
        while self.cans_grabbed < self.target_count and search_attempts < MAX_SEARCH_ATTEMPTS:
            search_attempts += 1
            
            if not self.blue_guard.is_safe_to_advance():
                self._handle_blue_boundary()
                continue
            
            img, dets, blues = self._get_frame()
            if img is None:
                time.sleep(FRAME_PROCESS_DELAY)
                continue
            
            matching_can = self._find_matching_can(dets)
            
            if matching_can:
                clear, _ = self._check_path_clear(blues, matching_can, APPROACH_PATH_MARGIN_INCHES)
                if not clear:
                    continue
                
                success, final_dist, msg = approach_can_iterative(
                    matching_can,
                    self.camera,
                    self.motor,
                    self._get_frame,
                    offset_inches=CAMERA_TO_FRONT_OFFSET_INCHES,
                    close_threshold_inches=APPROACH_CLOSE_THRESHOLD_INCHES
                )
                
                if success:
                    self._grab_can_with_recovery()
                    self.cans_grabbed += 1
                    
                    if self.cans_grabbed < self.target_count:
                        self._prepare_motor_after_servo(is_backward=True)
                        self.motor.move(-MULTI_CAN_BACKUP_DISTANCE_INCHES)
                        time.sleep(MOTOR_RECOVERY_AFTER_SERVO_BACKWARD_DELAY)
                        
                        matching_can = None
                        for _ in range(MULTI_CAN_SEARCH_TURNS):
                            img, dets, blues = self._get_frame()
                            if img is None:
                                continue
                            
                            matching_can = self._find_matching_can(dets)
                            if matching_can and matching_can.depth_m > 0:
                                can_distance_inches = (matching_can.depth_m * 100) / 2.54
                                if can_distance_inches >= MULTI_CAN_MIN_DISTANCE_INCHES:
                                    clear, _ = self._check_path_clear(blues, matching_can, APPROACH_PATH_MARGIN_INCHES)
                                    if clear:
                                        break
                            
                            self.motor.turn(MULTI_CAN_SEARCH_TURN_ANGLE)
                            time.sleep(TURN_SETTLE_DELAY)
                        
                        if matching_can:
                            continue
                    
                    break
            
            # Move forward more before turning
            self.motor.move(SEARCH_MOVE_DISTANCE)
            time.sleep(FRAME_PROCESS_DELAY)
            
            # Only turn occasionally, not every loop
            if search_attempts % 3 == 0:  # Turn every 3rd attempt
                for angle in [SEARCH_TURN_ANGLE, -SEARCH_TURN_ANGLE]:
                    img, dets, blues = self._search_pattern_turn(angle)
                    matching_can = self._find_matching_can(dets) if img is not None else None
                    if matching_can:
                        clear, _ = self._check_path_clear(blues, matching_can, APPROACH_PATH_MARGIN_INCHES)
                        if clear:
                            break
                # Return to forward
                self.motor.turn(-SEARCH_TURN_ANGLE)
                time.sleep(TURN_SETTLE_DELAY)
        
        return {
            'success': self.cans_grabbed >= self.target_count,
            'cans_grabbed': self.cans_grabbed,
            'target_color': self.target_color,
            'target_count': self.target_count
        }
    
    def _find_matching_can(self, dets):
        """Find matching can in detections. Yellow constraint: yellow cans only go in yellow zone."""
        for det in dets:
            if not det.is_can or self.target_color not in det.class_name:
                continue
            if self.target_color == 'yellow' and 'yellow' in det.class_name:
                return det
            elif self.target_color != 'yellow' and 'yellow' not in det.class_name:
                return det
        return None


# ============================================================================
# TWO CAN STRATEGY
# ============================================================================

class TwoCanStrategy(BaseStrategy):
    """Find first can, then find 1 matching can (total: 2 cans).
    
    Composed strategy that chains:
    - FindFirstCanStrategy → FindMatchingCansStrategy(target_count=1)
    
    Returns:
        {
            'success': bool,
            'cans_collected': int,  # Should be 2
            'first_can_color': str,
            'first_can_result': dict,
            'matching_cans_result': dict
        }
    """
    
    def _execute(self) -> Dict:
        """Execute two can strategy."""
        results = {}
        
        find_first = FindFirstCanStrategy(
            self.camera, self.motor, self.claw, self.yolo, self.hsv
        )
        success, result = find_first.run()
        
        if not success:
            return {
                'success': False,
                'phase': 'find_first',
                'error': result,
                'cans_collected': 0
            }
        
        first_can_color = result['can_color']
        results['first_can'] = result
        
        find_matching = FindMatchingCansStrategy(
            first_can_color,
            target_count=1,
            camera=self.camera,
            motor=self.motor,
            claw=self.claw,
            yolo=self.yolo,
            hsv=self.hsv
        )
        success, result = find_matching.run()
        
        if not success:
            return {
                'success': False,
                'phase': 'find_matching',
                'error': result,
                'cans_collected': 1,
                'first_can_color': first_can_color,
                'first_can_result': results['first_can']
            }
        
        results['matching_cans'] = result
        
        return {
            'success': True,
            'cans_collected': 1 + result['cans_grabbed'],
            'first_can_color': first_can_color,
            'first_can_result': results['first_can'],
            'matching_cans_result': results['matching_cans']
        }


# ============================================================================
# THREE CAN STRATEGY
# ============================================================================

class ThreeCanStrategy(BaseStrategy):
    """Find first can, then find matching cans (total: 1-3 cans).
    
    Composed strategy that chains:
    - FindFirstCanStrategy → FindMatchingCansStrategy → NavigateToZoneStrategy
    
    CRITICAL: Yellow cans can only go in yellow zone. Green/red cans can be stacked.
    If first can is yellow, only collect yellow cans. If first can is green/red, can collect matching for stacking.
    
    Args:
        target_count: Number of additional matching cans to find after first (default: 0 for one-can mode)
                     0 = one can total, 2 = three cans total
    
    Returns:
        {
            'success': bool,
            'cans_collected': int,  # 1 + target_count
            'first_can_color': str,
            'first_can_result': dict,
            'matching_cans_result': dict,
            'zone_result': dict
        }
    """
    
    def __init__(self, target_count=0, *args, **kwargs):
        """Initialize three can strategy.
        
        Args:
            target_count: Number of additional matching cans to find after first (default: 0)
        """
        super().__init__(*args, **kwargs)
        self.target_count = target_count
    
    def _execute(self) -> Dict:
        """Execute three can strategy."""
        results = {}
        
        find_first = FindFirstCanStrategy(
            self.camera, self.motor, self.claw, self.yolo, self.hsv
        )
        success, result = find_first.run()
        
        if not success:
            return {
                'success': False,
                'phase': 'find_first',
                'error': result,
                'cans_collected': 0
            }
        
        first_can_color = result['can_color']
        results['first_can'] = result
        
        if self.target_count > 0:
            find_matching = FindMatchingCansStrategy(
                first_can_color,
                target_count=self.target_count,
                camera=self.camera,
                motor=self.motor,
                claw=self.claw,
                yolo=self.yolo,
                hsv=self.hsv
            )
            success, result = find_matching.run()
            
            if not success:
                return {
                    'success': False,
                    'phase': 'find_matching',
                    'error': result,
                    'cans_collected': 1,
                    'first_can_color': first_can_color,
                    'first_can_result': results['first_can']
                }
            
            results['matching_cans'] = result
            cans_collected = 1 + result['cans_grabbed']
        else:
            cans_collected = 1
        
        navigate_zone = NavigateToZoneStrategy(
            first_can_color,
            camera=self.camera,
            motor=self.motor,
            claw=self.claw,
            yolo=self.yolo,
            hsv=self.hsv
        )
        success, result = navigate_zone.run()
        
        if not success:
            return {
                'success': False,
                'phase': 'navigate_zone',
                'error': result,
                'cans_collected': cans_collected,
                'first_can_color': first_can_color,
                'first_can_result': results['first_can'],
                'matching_cans_result': results['matching_cans']
            }
        
        results['zone'] = result
        
        return {
            'success': True,
            'cans_collected': cans_collected,
            'first_can_color': first_can_color,
            'first_can_result': results['first_can'],
            'matching_cans_result': results['matching_cans'],
            'zone_result': results['zone']
        }


# ============================================================================
# NAVIGATE TO ZONE STRATEGY
# ============================================================================

class NavigateToZoneStrategy(BaseStrategy):
    """Navigate to zone matching can color and release cans.
    
    Behavior:
    - Searches for zone matching the can color (e.g., 'red' → 'red_zone')
    - Approaches zone using visual servoing
    - Releases cans when at zone
    
    Args:
        can_color: Color of collected cans (e.g., 'red', 'green', 'yellow')
    
    Returns:
        {
            'success': bool,
            'zone_color': str,
            'final_distance': float,
            'cans_released': bool
        }
    """
    
    def __init__(self, can_color, *args, **kwargs):
        """Initialize navigate to zone strategy.
        
        Args:
            can_color: Color of collected cans
        """
        super().__init__(*args, **kwargs)
        self.can_color = can_color
        self.blue_guard = BlueBoundaryGuard(self.camera, self.hsv)
        
    def _blind_finish(self, last_distance, close_threshold_inches):
        """Attempt blind finish when target is lost but close enough."""
        if last_distance is None or last_distance > BLIND_FINISH_MAX_DISTANCE_INCHES:
            return None
        remaining = last_distance - close_threshold_inches
        if remaining <= 0:
            return True, last_distance, f"Already close enough ({last_distance:.1f}in)"
        actual_move = self.motor.move(remaining)
        final_distance = last_distance - actual_move
        return True, final_distance, f"Blind finish: moved {actual_move:.1f}in, final: {final_distance:.1f}in"
    
    def _get_zone_distance(self, zone_det):
        """Get robot front distance to zone center."""
        x, y, w, h = zone_det.bbox
        depth_m = zone_det.depth_m if hasattr(zone_det, 'depth_m') and zone_det.depth_m > 0 else self.camera.get_depth(x + w // 2, y + h // 2)
        if depth_m <= 0:
            return None
        horiz_in = get_horizontal_distance(depth_m * 100) / 2.54
        return horiz_in - CAMERA_TO_FRONT_OFFSET_INCHES
    
    def _approach_zone_iterative(self, zone_det, close_threshold_inches=None):
        """Approach zone center using visual servoing."""
        close_threshold_inches = close_threshold_inches or ZONE_APPROACH_DISTANCE_INCHES
        
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        original_zone_color = zone_det.class_name if zone_det.is_zone else None
        last_robot_front_distance = None
        loop_count = lost_frames = consecutive_zone_loss = 0
        
        while loop_count < APPROACH_MAX_LOOPS:
            loop_count += 1
            img, dets, _ = self._get_frame()
            
            if img is None:
                lost_frames += 1
                if lost_frames >= APPROACH_MAX_LOST_FRAMES:
                    self.motor.stop()
                    result = self._blind_finish(last_robot_front_distance, close_threshold_inches)
                    return result if result else (False, 0, "Lost camera feed")
                time.sleep(0.05)
                continue
            
            lost_frames = 0
            
            new_zone_det = next((d for d in dets if d.is_zone and (not original_zone_color or d.class_name == original_zone_color)), 
                               next((d for d in dets if d.is_zone), None))
            
            if new_zone_det is None:
                consecutive_zone_loss += 1
                if consecutive_zone_loss >= APPROACH_MAX_CONSECUTIVE_CAN_LOSS:
                    self.motor.stop()
                    result = self._blind_finish(last_robot_front_distance, close_threshold_inches)
                    return result if result else (False, 0, "Lost sight of zone")
                if last_robot_front_distance is not None:
                    error_inches = last_robot_front_distance - close_threshold_inches
                    base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error_inches * 2))
                    self.motor.drive_forward_continuous(base_speed, 0)
                time.sleep(0.05)
                continue
            
            consecutive_zone_loss = 0
            zone_det = new_zone_det
            robot_front_distance = self._get_zone_distance(zone_det)
            
            if robot_front_distance is None:
                self.motor.stop()
                return False, 0, "No depth reading"
            
            last_robot_front_distance = robot_front_distance
            
            if robot_front_distance <= close_threshold_inches:
                self.motor.stop()
                return True, robot_front_distance, f"Close enough ({robot_front_distance:.1f}in)"
            
            error_inches = robot_front_distance - close_threshold_inches
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error_inches * 2))
            x_offset = zone_det.center[0] - FRAME_WIDTH // 2
            steering = max(-MAX_STEERING, min(MAX_STEERING, -x_offset * STEERING_KP))
            self.motor.drive_forward_continuous(base_speed, steering)
            time.sleep(0.05)
        
        self.motor.stop()
        img, dets, _ = self._get_frame()
        final_zone_det = next((d for d in dets if d.is_zone), None) if img and dets else None
        if final_zone_det:
            final_distance = self._get_zone_distance(final_zone_det)
            if final_distance is not None:
                return False, final_distance, f"Max loops reached, final: {final_distance:.1f}in"
        return False, 0, "Max loops reached, lost zone"
    
    def _execute(self) -> Dict:
        """Execute navigate to zone strategy."""
        self._prepare_motor_after_servo(is_backward=False)
        self.motor.turn(180)
        time.sleep(TURN_SETTLE_DELAY)
        
        zone_det = None
        for _ in range(ZONE_SEARCH_TURNS):
            if not self.blue_guard.is_safe_to_advance():
                self._handle_blue_boundary()
                continue
            
            img, dets, blues = self._get_frame()
            if img is None:
                time.sleep(FRAME_PROCESS_DELAY)
                continue
            
            zone_det = next((d for d in dets if d.is_zone and self.can_color in d.class_name and d.depth_m > 0), None)
            if zone_det:
                break
            
            img, _, _ = self._search_pattern_turn(ZONE_TURN_ANGLE)
        
        if not zone_det:
            return {'success': False, 'reason': f'Zone {self.can_color}_zone not found', 'zone_color': f'{self.can_color}_zone'}
        
        img, _, blues = self._get_frame()
        clear, reason = self._check_path_clear(blues, zone_det, APPROACH_PATH_MARGIN_INCHES)
        if not clear:
            return {'success': False, 'reason': f'Path blocked: {reason}', 'zone_color': f'{self.can_color}_zone'}
        
        success, final_dist, msg = self._approach_zone_iterative(zone_det, ZONE_APPROACH_DISTANCE_INCHES)
        if not success:
            return {'success': False, 'reason': msg, 'zone_color': f'{self.can_color}_zone'}
        
        self.motor.stop()
        time.sleep(MOTOR_STOP_BEFORE_CLAW_DELAY)
        
        if self._is_claw_available():
            self.claw.open()
            time.sleep(CLAW_OPEN_RECOVERY_DELAY)
        else:
            # Claw not available - wait for synchronization time
            # open() typically takes ~0.2-0.3s + recovery delay
            time.sleep(CLAW_OPEN_RECOVERY_DELAY)
        self._prepare_motor_after_servo(is_backward=True)
        self.motor.move(-6)
        time.sleep(MOTOR_RECOVERY_AFTER_SERVO_BACKWARD_DELAY)
        
        return {'success': True, 'zone_color': f'{self.can_color}_zone', 'final_distance': final_dist, 'cans_released': True}


# ============================================================================
# FULL CYCLE STRATEGY
# ============================================================================

class FullCycleStrategy(BaseStrategy):
    """Complete autonomous cycle: 3 cans → zone → release.
    
    Note: This is redundant with ThreeCanStrategy(target_count=2) which already includes zone navigation.
    Kept for backward compatibility.
    """
    
    def _execute(self) -> Dict:
        """Execute full cycle strategy."""
        strategy = ThreeCanStrategy(target_count=2, camera=self.camera, motor=self.motor, 
                                   claw=self.claw, yolo=self.yolo, hsv=self.hsv)
        success, result = strategy.run()
        if success:
            return {'success': True, 'cans_collected': result['cans_collected'], 
                   'can_color': result['first_can_color'], 'results': result}
        return {'success': False, 'error': result, 'cans_collected': result['cans_collected']}


if __name__ == "__main__":
    print("=" * 60)
    print("MASLAB 2026 - Autonomous Cycle")
    print("=" * 60)
    
    print("\nInitializing components...")
    camera = RealSenseCamera()
    camera.start()  # Start camera pipeline before use
    yolo = YOLODetector()
    hsv = BlueBoundaryDetector()
    motor = Motor()
    claw = Claw()
    print("Components initialized successfully.\n")
    
    print("Starting autonomous cycle...")
    print("-" * 60)
    
    strategy = FullCycleStrategy(camera, motor, claw, yolo, hsv)
    success, result = strategy.run()
    
    print("-" * 60)
    print("\n" + "=" * 60)
    if success:
        print("✓ AUTONOMOUS CYCLE COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print(f"Cans collected: {result['cans_collected']}")
        print(f"Can color: {result['can_color']}")
        print(f"\nPhase results:")
        tc = result['results']['three_cans']
        print(f"  - Three cans: {tc['cans_collected']} cans collected")
        z = result['results']['zone']
        print(f"  - Zone navigation: {'Success' if z['success'] else 'Failed'}")
        print(f"    Final distance: {z['final_distance']:.1f} inches")
    else:
        print("✗ AUTONOMOUS CYCLE FAILED")
        print("=" * 60)
        print(f"Error: {result['error']}")
        print(f"Failed at phase: {result['phase']}")
        print(f"Partial success: {result['cans_collected']} cans collected")
    
    print("=" * 60)

