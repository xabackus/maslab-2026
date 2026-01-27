"""Fast Autonomous Sequence - Full cycle with continuous frame display

This module provides an autonomous runner that executes a complete cycle:
Search → Approach → Grab → Find Zone → Approach Zone → Release

Key features:
- Continuous live feed display
- Manual override controls
- Proper error handling and recovery
- Hybrid blind finish for alignment
- Thread-safe operation
"""
import cv2
import time
import numpy as np
import threading
from config import (FRAME_WIDTH, FRAME_HEIGHT, MIN_CONFIDENCE,
                    MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX,
                    BLUE_SAFETY_DISTANCE_M, CLAW_REACH_INCHES, STEERING_KP, MAX_STEERING,
                    DRIVE_SPEED, MIN_DRIVE_SPEED, WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV,
                    HEADING_KP)
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from motor import Motor
from claw import Claw
from utils import (get_horizontal_distance, is_fully_visible, is_ready_to_measure,
                   get_best_can, blue_blocks_path, approach_can_iterative, get_bottom_midpoint_pixel)

# Constants for search and movement patterns (from strategies.py)
SEARCH_FORWARD_SPEED = 20
SEARCH_BACKUP_DISTANCE = 12  # inches
MULTI_CAN_BACKUP_DISTANCE_INCHES = 18
FRAME_PROCESS_DELAY = 0.1
MOTOR_STOP_DELAY = 0.2
TURN_SETTLE_DELAY = 0.3
SEARCH_FORWARD_BEFORE_TURN = 20  # iterations
MOTOR_RECOVERY_AFTER_SERVO_DELAY = 0.5
MOTOR_RECOVERY_AFTER_SERVO_BACKWARD_DELAY = 0.8
MOTOR_REINIT_DELAY = 0.2
MOTOR_REINIT_BACKWARD_DELAY = 0.3


class BlueBoundaryGuard:
    """Monitor and enforce blue boundary safety limits.
    
    Adapted from strategies.py to work with auto.py's camera interface.
    """
    
    def __init__(self, camera, hsv_detector, safety_distance_m=None):
        self.camera = camera
        self.hsv = hsv_detector
        self.safety_distance_m = safety_distance_m or BLUE_SAFETY_DISTANCE_M
        self.nearest_blue_distance = float('inf')
        self.nearest_blue_pixel = None
        
    def update(self):
        """Update blue boundary detection and tracking."""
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
        """Check if safe to move forward."""
        self.update()
        if self.nearest_blue_distance == float('inf'):
            return True
        return self.nearest_blue_distance > self.safety_distance_m


class AutonomousRunner:
    """Fast autonomous sequence runner with continuous frame display.
    
    This class manages the complete autonomous cycle with proper error handling,
    recovery delays, and thread-safe operation. It provides manual override
    capabilities and continuous visual feedback.
    """
    
    def __init__(self):
        """Initialize all components."""
        self.cam = RealSenseCamera()
        self.yolo = YOLODetector()
        self.hsv = BlueBoundaryDetector()
        self.motor = Motor()
        self.claw = Claw()
        self.status = ""
        self.abort = False
        self.can_color = None
        self.display_window = 'Autonomous'
        self._fps = 0  # FPS counter for display
        self._lock = threading.Lock()  # Thread safety for shared state
        self.blue_guard = BlueBoundaryGuard(self.cam, self.hsv)  # Blue boundary monitoring
        
    def frame(self):
        """Get current frame with detections. Returns (img, yolo_dets, hsv_dets).
        
        What is `img`?
        - `img` is a numpy array containing the color image from the RealSense camera
        - It's a 3D array: height × width × 3 color channels (BGR: Blue, Green, Red)
        - Shape: (480, 640, 3) - 480 rows, 640 columns, 3 color channels
        
        Why check `img is None`?
        - Sometimes the camera fails to capture a frame (camera error, not initialized, etc.)
        - If `img` is None, we can't process it - would crash if we tried
        - We check `img is not None` BEFORE using it to avoid crashes
        - If img is None, we return early with empty detections
        """
        try:
            img, _ = self.cam.get_frames()
            if img is None: 
                return None, [], []
            # Process detections
            yolo_dets = self.yolo.detect(img, self.cam.get_depth_at_box)
            hsv_dets = self.hsv.detect(img, self.cam.get_depth)
            return img, yolo_dets, hsv_dets
        except Exception as e:
            print(f"[ERROR] Frame capture failed: {e}")
            return None, [], []
    
    def blue_safe(self, blues):
        """Check if blue boundaries are safe to approach."""
        if not blues: 
            return True, 999
        nearest = min((b.depth_m for b in blues if b.depth_m > 0), default=999)
        return nearest > BLUE_SAFETY_DISTANCE_M, nearest
    
    def log(self, msg):
        """Log message and update status (thread-safe)."""
        print(f"  {msg}")
        with self._lock:
            self.status = msg
    
    def _prepare_motor_after_servo(self, is_backward=False):
        """Prepare motor for operation after servo (voltage recovery pattern).
        
        Adapted from strategies.py BaseStrategy._prepare_motor_after_servo()
        """
        self.motor.stop()
        recovery_delay = MOTOR_RECOVERY_AFTER_SERVO_BACKWARD_DELAY if is_backward else MOTOR_RECOVERY_AFTER_SERVO_DELAY
        time.sleep(recovery_delay)
        self.motor._raven = None
        reinit_delay = MOTOR_REINIT_BACKWARD_DELAY if is_backward else MOTOR_REINIT_DELAY
        time.sleep(reinit_delay)
        
        if is_backward:
            time.sleep(0.2)
    
    def _handle_blue_boundary(self):
        """Back up and turn away from blue boundary.
        
        Adapted from strategies.py BaseStrategy._handle_blue_boundary()
        """
        self.motor.stop()
        time.sleep(MOTOR_STOP_DELAY)
        try:
            self.motor.move(-6)
            time.sleep(MOTOR_STOP_DELAY)
            self.motor.turn(90)
            time.sleep(TURN_SETTLE_DELAY)
            # Reset encoders for new direction
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)
        except Exception as e:
            self.log(f"Blue boundary avoidance error: {e}")
    
    def _check_keyboard_input(self):
        """Check for keyboard input and handle manual override commands.
        
        Returns:
            str: Command key pressed, or None if no command
        """
        try:
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q') or k == ord('Q'):
                return 'quit'
            elif k == 27:  # ESC
                return 'abort'
            elif k == ord('1'):
                return 'open_claw'
            elif k == ord('2'):
                return 'close_claw'
            elif k == ord('3'):
                return 'forward'
            elif k == ord('b') or k == ord('B'):
                return 'backward'
            elif k == ord('4'):
                return 'turn'
            elif k == ord('5'):
                return 'approach'
            elif k == ord('7'):
                return 'grab'
            elif k == ord('8'):
                return 'search'
            elif k == ord('9'):
                return 'find_zone'
            return None
        except Exception:
            return None
    
    def _handle_manual_command(self, command):
        """Handle manual override commands with proper error handling."""
        try:
            if command == 'quit':
                self.abort = True
                return True
            elif command == 'abort':
                self.abort = True
                self.motor.stop()
                return True
            elif command == 'open_claw':
                self.motor.stop()
                time.sleep(0.2)  # Recovery delay before servo operation
                self.claw.open()
                time.sleep(0.8)  # Extended recovery delay after servo operation
                self.log("Manual: Claw opened")
                return True
            elif command == 'close_claw':
                self.motor.stop()
                time.sleep(0.2)  # Recovery delay before servo operation
                self.claw.close()
                time.sleep(0.5)  # Recovery delay after servo operation
                self.log("Manual: Claw closed")
                return True
            elif command == 'forward':
                self.motor.stop()
                time.sleep(0.5)  # Recovery delay after servo operations
                # Force motor reinitialization if needed
                if hasattr(self.motor, '_raven') and self.motor._raven is None:
                    self.motor._raven = None  # Force reinit
                    time.sleep(0.2)
                self.motor.move(6)
                self.log("Manual: Moved forward 6in")
                return True
            elif command == 'backward':
                self.motor.stop()
                time.sleep(0.8)  # Extended recovery delay after servo operations
                # Force motor reinitialization if needed
                if hasattr(self.motor, '_raven') and self.motor._raven is None:
                    self.motor._raven = None  # Force reinit
                    time.sleep(0.3)
                try:
                    self.motor.move(-6)
                    self.log("Manual: Moved backward 6in")
                except Exception as e:
                    self.log(f"Manual backward error: {e}")
                    # Retry after longer delay
                    time.sleep(1.0)
                    self.motor.move(-6)
                    self.log("Manual: Moved backward 6in (retry)")
                return True
            elif command == 'turn':
                self.motor.stop()
                time.sleep(0.8)  # Extended recovery delay after servo operations
                # Force motor reinitialization if needed
                if hasattr(self.motor, '_raven') and self.motor._raven is None:
                    self.motor._raven = None  # Force reinit
                    time.sleep(0.3)
                self.motor.turn(90)
                self.log("Manual: Turned 90deg")
                return True
            elif command == 'approach':
                self.motor.stop()
                time.sleep(0.1)
                img, dets, _ = self.frame()
                if img is not None and dets is not None and len(dets) > 0:
                    can = get_best_can(dets)
                    if can:
                        self.log("Manual: Approaching can...")
                        return self._approach_can(can)
                self.log("Manual: No can to approach")
                return False
            elif command == 'grab':
                self.log("Manual: Grabbing...")
                return self._grab_can()
            elif command == 'search':
                self.log("Manual: Searching...")
                can = self._continuous_search()
                if can:
                    return self._approach_can(can)
                return False
            elif command == 'find_zone':
                self.log("Manual: Finding zone...")
                zone = self._find_zone()
                if zone:
                    return self._approach_zone(zone)
                return False
            return False
        except Exception as e:
            self.log(f"Manual command error: {e}")
            return False
    
    def _display_frame(self, img, dets, blues, phase_name, highlight_can=None, highlight_zone=None):
        """Display frame with current phase status - always visible."""
        if img is None:
            return
        
        try:
            # Draw detections
            disp = self.yolo.draw(img.copy())
            disp = self.hsv.draw(disp)
            
            # Highlight can if provided
            if highlight_can:
                x, y, w, h = highlight_can.bbox
                cv2.rectangle(disp, (x-5, y-5), (x+w+5, y+h+5), (0, 255, 0), 4)
                cv2.putText(disp, f"TARGET: {highlight_can.class_name}", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.circle(disp, highlight_can.center, 8, (0, 255, 0), -1)
            
            # Highlight zone if provided
            if highlight_zone:
                x, y, w, h = highlight_zone.bbox
                cv2.rectangle(disp, (x-5, y-5), (x+w+5, y+h+5), (255, 0, 255), 4)
                cv2.putText(disp, f"ZONE: {highlight_zone.class_name}", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
            
            # Status overlay
            cv2.rectangle(disp, (0, 0), (640, 80), (40, 40, 40), -1)
            cv2.putText(disp, f"PHASE: {phase_name}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            with self._lock:
                status_text = self.status
            cv2.putText(disp, status_text, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # FPS counter (if available)
            if hasattr(self, '_fps'):
                cv2.putText(disp, f"FPS: {self._fps}", (550, 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Info overlay
            cv2.rectangle(disp, (0, 400), (640, 480), (30, 30, 30), -1)
            cans_count = len([d for d in dets if d.is_can])
            zones_count = len([d for d in dets if d.is_zone])
            blues_count = len(blues)
            cv2.putText(disp, f"Cans: {cans_count} | Zones: {zones_count} | Blue: {blues_count}", 
                       (10, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            with self._lock:
                can_color = self.can_color
            if can_color:
                cv2.putText(disp, f"Holding: {can_color}", (10, 450), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Manual override keys overlay
            cv2.rectangle(disp, (400, 35), (635, 220), (30, 30, 30), -1)
            key_texts = [
                "[1]Open [2]Close",
                "[3]Fwd [B]Back [4]Turn",
                "[5]Approach [7]Grab",
                "[8]Search [9]Zone",
                "[Q]Quit [ESC]Abort"
            ]
            for i, txt in enumerate(key_texts):
                cv2.putText(disp, txt, (405, 52+i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
            
            cv2.imshow(self.display_window, disp)
            cv2.waitKey(1)  # Update display immediately (non-blocking)
        except Exception as e:
            print(f"[ERROR] Display error: {e}")
    
    def _blind_finish_with_alignment(self, remaining_distance, last_steering, last_encoder_diff, last_x_offset):
        """
        Hybrid blind finish ensuring can stays centered (from run_tests.py).
        
        Strategy:
        1. Encoder-based heading maintenance (always active) - ensures straight movement
        2. First 40%: Apply reduced steering correction (maintains last alignment)
        3. Remaining 60%: Pure encoder-based (straight line)
        4. Final verification: Check encoder_diff to ensure we stayed straight
        
        Args:
            remaining_distance: Distance to move (inches)
            last_steering: Last steering correction applied before losing sight
            last_encoder_diff: Last encoder differential before losing sight
            last_x_offset: Last x_offset in pixels before losing sight
        
        Returns:
            (success: bool, final_alignment_error_px: float)
        """
        import math
        
        if remaining_distance <= 0:
            return True, abs(last_x_offset)
        
        # Calculate phases
        phase1_distance = remaining_distance * 0.4  # First 40%
        phase2_distance = remaining_distance * 0.6  # Remaining 60%
        
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
        
        # Get initial encoder state
        initial_left = abs(self.motor._raven.get_motor_encoder(self.motor._L))
        initial_right = abs(self.motor._raven.get_motor_encoder(self.motor._R))
        initial_encoder_diff = initial_right - initial_left
        
        # Phase 1: Steering fade with encoder correction - actively center the can
        if phase1_distance > 0.5:  # Only if meaningful distance
            # Calculate steering needed to center based on last_x_offset
            centering_steering = -last_x_offset * STEERING_KP
            centering_steering = max(-MAX_STEERING, min(MAX_STEERING, centering_steering))
            
            self.log(f"  Blind finish Phase 1: {phase1_distance:.1f}in centering (last_x_offset: {last_x_offset:+d}px)")
            phase1_counts = phase1_distance * COUNTS_PER_INCH
            
            # Drive phase1_distance using drive_forward_continuous with steering fade
            while True:
                if self.abort:
                    self.motor.stop()
                    return False, abs(last_x_offset)
                
                left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
                right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
                avg_counts = (left_counts + right_counts) / 2
                
                if avg_counts >= phase1_counts:
                    break
                
                # Fade from centering steering to reduced last steering
                progress = avg_counts / phase1_counts
                current_steering = centering_steering * (1.0 - progress) + (last_steering * 0.5) * progress
                
                # Base speed decreases as we approach end of phase
                base_speed = max(12, min(20, (1.0 - progress) * 20 + 12))
                _, _, _ = self.motor.drive_forward_continuous(base_speed, current_steering)
                time.sleep(0.01)
            
            self.motor.stop()
            time.sleep(0.1)
        
        # Phase 2: Pure encoder-based movement
        if phase2_distance > 0.5:
            self.log(f"  Blind finish Phase 2: {phase2_distance:.1f}in pure encoder-based")
            try:
                self.motor.move(phase2_distance)
            except Exception as e:
                self.log(f"  Blind finish Phase 2 error: {e}")
                return False, abs(last_x_offset)
        
        # Final verification
        final_left = abs(self.motor._raven.get_motor_encoder(self.motor._L))
        final_right = abs(self.motor._raven.get_motor_encoder(self.motor._R))
        final_encoder_diff = final_right - final_left
        
        # Calculate encoder drift during blind finish
        encoder_drift = abs(final_encoder_diff - initial_encoder_diff)
        
        # Estimate final alignment error based on encoder drift
        estimated_alignment_error = abs(last_x_offset) + (encoder_drift / 10.0)
        
        # Try to verify alignment if can reappears
        time.sleep(0.2)
        img, dets, _ = self.frame()
        if img is not None and dets:
            can = None
            for d in dets:
                if d.is_can:
                    can = d
                    break
            
            if can:
                final_x_offset = can.center[0] - FRAME_WIDTH // 2
                self.log(f"  Can reappeared! Final x_offset: {final_x_offset:+d}px")
                return True, abs(final_x_offset)
        
        # If can didn't reappear, use estimated error
        if encoder_drift < 50:  # Good - stayed straight
            self.log(f"  Blind finish complete. Encoder drift: {encoder_drift:.0f} counts (good)")
            return True, estimated_alignment_error
        else:
            self.log(f"  Blind finish complete. Encoder drift: {encoder_drift:.0f} counts (may have drifted)")
            return True, estimated_alignment_error
    
    def _continuous_search(self):
        """Fast continuous search - moves forward instantly at max speed while detecting cans.
        
        Enhanced with BlueBoundaryGuard to prevent crossing blue lines.
        Pattern matches run_tests.py t8() - moves forward continuously, processing frames while moving.
        """
        self.log("SEARCHING - Moving forward instantly while detecting...")
        
        # Quick initialization - get one frame to verify camera (matching t8())
        img, dets, blues = self.frame()
        if img is None:
            self.log("Failed to get camera frames")
            return None
        
        try:
            self.motor._init()
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)
        except Exception as e:
            self.log(f"Motor initialization error: {e}")
            return None
        
        import math
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
        search_speed = 40  # Fast search speed (matching t8())
        max_search_distance_inches = 60  # Maximum distance to search before giving up
        max_search_counts = max_search_distance_inches * COUNTS_PER_INCH
        
        can_found = None
        consecutive_detections = 0
        required_consecutive = 2
        forward_count = 0  # Track forward iterations before turn
        
        loop_count = 0
        while True:
            if self.abort:
                self.motor.stop()
                return None
            
            loop_count += 1
            
            # Check blue guard BEFORE moving (like strategies.py)
            if not self.blue_guard.is_safe_to_advance():
                self.motor.stop()
                self.log("Blue boundary detected - avoiding")
                self._handle_blue_boundary()
                forward_count = 0  # Reset forward count after avoidance
                continue
            
            # Move forward FIRST (instantly, like user requested)
            # This ensures robot starts moving immediately
            if forward_count < SEARCH_FORWARD_BEFORE_TURN:
                try:
                    _, _, _ = self.motor.drive_forward_continuous(search_speed, 0)
                    forward_count += 1
                except Exception as e:
                    self.log(f"Drive error: {e}")
                    self.motor.stop()
                    time.sleep(0.1)
                    continue
            
            # Get frame and process WHILE moving (continuous live feed)
            img, dets, blues = self.frame()
            
            # Always display frame
            self._display_frame(img, dets or [], blues, "SEARCHING", None, None)
            
            # Check for keyboard input (manual override)
            command = self._check_keyboard_input()
            if command:
                if command == 'abort' or command == 'quit':
                    self.abort = True
                    self.motor.stop()
                    return None
                else:
                    # Manual override - stop autonomous and execute command
                    self.motor.stop()
                    self.log(f"Manual override: {command}")
                    self._handle_manual_command(command)
                    # After manual command, continue search
                    continue
            
            # Check encoder distance (matching t8() pattern)
            try:
                left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
                right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
                avg_counts = (left_counts + right_counts) / 2
                distance_moved = avg_counts / COUNTS_PER_INCH
            except Exception as e:
                self.log(f"Encoder read error: {e}")
                time.sleep(0.02)
                continue
            
            # Check if we've searched far enough (matching t8())
            if avg_counts >= max_search_counts:
                self.motor.stop()
                self.log(f"Max search distance reached ({distance_moved:.1f}in) - no can found")
                return None
            
            # Look for cans while moving (matching t8() pattern)
            if img is not None and dets:
                t = get_best_can(dets)
                
                if t and t.confidence >= MIN_CONFIDENCE:
                    # Check if blue blocks path to can (matching t8())
                    if not blue_blocks_path(blues, t):
                        consecutive_detections += 1
                        
                        # Display search status (matching t8() logging pattern)
                        if loop_count % 10 == 0:  # Log every 10th frame
                            self.log(f"Searching... {distance_moved:.1f}in | Can detected: {t.class_name} ({consecutive_detections}/{required_consecutive})")
                        
                        if consecutive_detections >= required_consecutive:
                            # Can locked on! Start fast approach phase
                            can_found = t
                            self.motor.stop()  # Stop immediately when can is locked (matching t8())
                            self.log(f"🔒 LOCKED ON: {t.class_name} at {distance_moved:.1f}in! Starting fast approach...")
                            
                            # Fast approach phase: go straight/fast to can
                            # Transition to slow approach when close (~12 inches)
                            FAST_APPROACH_SPEED = 45
                            TRANSITION_DISTANCE_INCHES = 12.0  # Transition to slow approach at this distance
                            offset_inches = 1.3
                            
                            original_can_color = t.class_name if t.is_can else None
                            
                            # Fast approach loop
                            while True:
                                if self.abort:
                                    self.motor.stop()
                                    return None
                                
                                # Check blue guard
                                if not self.blue_guard.is_safe_to_advance():
                                    self.motor.stop()
                                    self.log("Blue boundary during fast approach - avoiding")
                                    self._handle_blue_boundary()
                                    continue
                                
                                # Get frame
                                img, dets, blues = self.frame()
                                if img is None:
                                    self.log("Lost frame during fast approach")
                                    time.sleep(0.02)
                                    continue
                                
                                self._display_frame(img, dets or [], blues, "FAST APPROACH", t, None)
                                
                                # Find can
                                current_can = None
                                if dets:
                                    if original_can_color:
                                        for d in dets:
                                            if d.is_can and d.class_name == original_can_color:
                                                current_can = d
                                                break
                                    if current_can is None:
                                        for d in dets:
                                            if d.is_can:
                                                current_can = d
                                                break
                                
                                # If lost sight and close enough, transition to slow approach
                                if current_can is None:
                                    # Check if we're close enough to transition
                                    # Use last known distance or estimate
                                    self.log("Lost sight during fast approach - transitioning to slow approach")
                                    break
                                
                                # Measure distance
                                bottom_px, bottom_py = get_bottom_midpoint_pixel(current_can)
                                depth_m = self.cam.get_depth(bottom_px, bottom_py)
                                
                                if depth_m <= 0:
                                    # No depth, but can visible - continue fast approach
                                    x_offset = current_can.center[0] - FRAME_WIDTH // 2
                                    steering = -x_offset * STEERING_KP
                                    steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
                                    try:
                                        _, _, _ = self.motor.drive_forward_continuous(FAST_APPROACH_SPEED, steering)
                                    except Exception as e:
                                        self.log(f"Fast approach drive error: {e}")
                                    time.sleep(0.02)
                                    continue
                                
                                # Calculate distance
                                horiz_cm = get_horizontal_distance(depth_m * 100)
                                horiz_in = horiz_cm / 2.54
                                robot_front_distance_inches = horiz_in - offset_inches
                                
                                # Check if close enough to transition to slow approach
                                if robot_front_distance_inches <= TRANSITION_DISTANCE_INCHES:
                                    self.motor.stop()
                                    self.log(f"Close enough ({robot_front_distance_inches:.1f}in) - transitioning to slow approach")
                                    break
                                
                                # Fast approach: move fast with steering to center can
                                x_offset = current_can.center[0] - FRAME_WIDTH // 2
                                steering = -x_offset * STEERING_KP
                                steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
                                
                                try:
                                    _, _, _ = self.motor.drive_forward_continuous(FAST_APPROACH_SPEED, steering)
                                except Exception as e:
                                    self.log(f"Fast approach drive error: {e}")
                                    self.motor.stop()
                                    time.sleep(0.1)
                                
                                self.log(f"Fast approach: {robot_front_distance_inches:.1f}in | steering: {steering:.1f}")
                                time.sleep(0.02)  # Fast loop
                            
                            # Transition complete - can_found is set, will call _approach_can() next
                            break
                    else:
                        consecutive_detections = 0  # Reset if blue blocks path (matching t8())
                else:
                    consecutive_detections = 0  # Reset if no good can (matching t8())
            else:
                consecutive_detections = 0  # Reset if no detections (matching t8())
            
            # Continue moving forward while searching (matching t8() pattern)
            try:
                _, _, _ = self.motor.drive_forward_continuous(search_speed, 0)  # Straight line, encoder correction only
            except Exception as e:
                self.log(f"Drive error: {e}")
                self.motor.stop()
                time.sleep(0.1)
            
            time.sleep(0.02)  # Fast loop - 20ms (~50fps processing, matching t8())
        
        # Can found! Transition immediately to approach (matching t8() pattern)
        if can_found is None:
            self.motor.stop()
            self.log("Search complete - no can found")
            return None
        
        # Show can found briefly (matching t8())
        img, dets, blues = self.frame()
        if img is not None:
            # Display found can (similar to t8()'s _show_can_found)
            self._display_frame(img, dets or [], blues, "CAN FOUND", can_found, None)
        time.sleep(0.5)  # Brief visual confirmation (matching t8())
        
        # Reset encoders for approach (matching t8())
        try:
            self.motor._init()
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)
        except Exception as e:
            self.log(f"Motor reinit error: {e}")
        
        return can_found
    
    def _approach_can(self, can):
        """Approach can using initial detection and encoder-based distance tracking.
        
        Matches run_tests.py t5() exactly for tested reliability.
        """
        self.abort = False
        
        # Initial frame validation (matching t5())
        print("Getting initial frame...")
        img, dets, blues = self.frame()
        if img is None:
            self.log("No frame")
            return False
        
        # Use the provided can, but validate it's still visible
        t = get_best_can(dets)
        if not t:
            self.log("No can")
            return False
        
        # Check if blue blocks path (matching t5())
        if blue_blocks_path(blues, t):
            self.log("Blue blocks path")
            return False
        
        original_can_color = t.class_name if t.is_can else None
        
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        STEERING_KP = 0.15
        MAX_STEERING = 10
        TARGET_DISTANCE_INCHES = 4
        DRIVE_SPEED = 20
        MIN_DRIVE_SPEED = 12
        offset_inches = 1.3
        
        # Stopping conditions
        DISTANCE_TOLERANCE_INCHES = 0.5  # Stop when within ±0.5 inches of target
        MIN_ERROR_TO_MOVE = 0.3  # Don't move if error < 0.3 inches (prevents overshoot)
        
        last_distance = None
        last_was_centered = False
        last_steering = 0
        last_x_offset = 0
        last_encoder_diff = 0
        
        # Track distance history to detect oscillation
        distance_history = []
        max_history = 5
        
        self.log(f"Approaching can (target: {TARGET_DISTANCE_INCHES} inches, tolerance: ±{DISTANCE_TOLERANCE_INCHES}in)...")
        
        while True:
            if self.abort:
                self.motor.stop()
                return False
            
            img, dets, blues = self.frame()
            if img is None:
                self.log("Lost camera feed, stopping...")
                self.motor.stop()
                return False
            
            # Always display frame
            can = None
            if original_can_color:
                for d in dets:
                    if d.is_can and d.class_name == original_can_color:
                        can = d
                        break
            
            if can is None:
                for d in dets:
                    if d.is_can:
                        can = d
                        break
            
            self._display_frame(img, dets or [], blues, "APPROACHING", can, None)
            
            # Check for keyboard input (manual override)
            command = self._check_keyboard_input()
            if command:
                if command == 'abort' or command == 'quit':
                    self.abort = True
                else:
                    # Manual override - stop autonomous and execute command
                    self.motor.stop()
                    self.log(f"Manual override: {command}")
                    self._handle_manual_command(command)
                    # After manual command, continue approach
                    continue
            
            if can is None:
                # Enhanced blind finish - works even if not perfectly centered (if close enough)
                SAFE_BLIND_FINISH_THRESHOLD = 12.0  # inches - safe to do blind finish if within this distance
                if last_distance is not None and last_distance <= SAFE_BLIND_FINISH_THRESHOLD:
                    remaining = last_distance - TARGET_DISTANCE_INCHES
                    if remaining > 0:
                        self.log(f"Lost sight at {last_distance:.1f}in, using hybrid blind finish ({remaining:.1f}in remaining)...")
                        self.motor.stop()
                        time.sleep(0.2)
                        success, final_alignment_error = self._blind_finish_with_alignment(
                            remaining_distance=remaining,
                            last_steering=last_steering,
                            last_encoder_diff=last_encoder_diff,
                            last_x_offset=last_x_offset
                        )
                        if success:
                            self.log(f"Blind finish complete! Final alignment error: {final_alignment_error:.1f}px")
                            return True
                        else:
                            self.log(f"Blind finish failed")
                            return False
                self.log("Lost sight of can (too far or no distance info), stopping...")
                self.motor.stop()
                return False
            
            bottom_px, bottom_py = get_bottom_midpoint_pixel(can)
            depth_m = self.cam.get_depth(bottom_px, bottom_py)
            
            if depth_m <= 0:
                self.log("No valid depth at bottom pixel, continuing...")
                time.sleep(0.05)
                continue
            
            horiz_cm = get_horizontal_distance(depth_m * 100)
            horiz_in = horiz_cm / 2.54
            robot_front_distance_inches = horiz_in - offset_inches
            
            error = robot_front_distance_inches - TARGET_DISTANCE_INCHES
            abs_error = abs(error)
            
            # Track distance history for oscillation detection
            distance_history.append(robot_front_distance_inches)
            if len(distance_history) > max_history:
                distance_history.pop(0)
            
            x_offset = can.center[0] - FRAME_WIDTH // 2
            last_was_centered = abs(x_offset) < CENTER_TOLERANCE_PX
            
            # Stopping conditions (multiple checks to prevent overshoot):
            # 1. Within tolerance (±0.5 inches)
            # 2. OR close AND centered (within 0.7 inches AND centered)
            # 3. OR error is negative (past target)
            should_stop = False
            stop_reason = ""
            
            if abs_error <= DISTANCE_TOLERANCE_INCHES:
                should_stop = True
                stop_reason = f"within tolerance (±{DISTANCE_TOLERANCE_INCHES}in)"
            elif abs_error <= 0.7 and last_was_centered:
                # Close enough and centered - stop to prevent overshoot
                should_stop = True
                stop_reason = f"close ({abs_error:.1f}in) and centered"
            elif error <= 0:
                # Past target
                should_stop = True
                stop_reason = "past target"
            
            if should_stop:
                self.motor.stop()
                time.sleep(0.1)  # Brief pause to ensure motors stopped
                self.log(f"Done! Distance: {robot_front_distance_inches:.1f}in (target: {TARGET_DISTANCE_INCHES}in) - {stop_reason}")
                return True
            
            # Don't move if error is too small (prevents overshoot from noise)
            if abs_error < MIN_ERROR_TO_MOVE:
                self.motor.stop()
                self.log(f"Error too small ({abs_error:.2f}in < {MIN_ERROR_TO_MOVE}in) - stopping to prevent overshoot")
                time.sleep(0.1)
                # Check one more time after brief pause
                img, dets, _ = self.frame()
                if img is not None and dets is not None and len(dets) > 0:
                    can_check = None
                    if original_can_color:
                        for d in dets:
                            if d.is_can and d.class_name == original_can_color:
                                can_check = d
                                break
                    if can_check is None:
                        for d in dets:
                            if d.is_can:
                                can_check = d
                                break
                    
                    if can_check:
                        bottom_px, bottom_py = get_bottom_midpoint_pixel(can_check)
                        depth_m_check = self.cam.get_depth(bottom_px, bottom_py)
                        if depth_m_check > 0:
                            horiz_cm_check = get_horizontal_distance(depth_m_check * 100)
                            horiz_in_check = horiz_cm_check / 2.54
                            robot_front_distance_check = horiz_in_check - offset_inches
                            error_check = robot_front_distance_check - TARGET_DISTANCE_INCHES
                            
                            if abs(error_check) <= DISTANCE_TOLERANCE_INCHES or error_check <= 0:
                                self.log(f"Final check: Distance: {robot_front_distance_check:.1f}in - stopping")
                                return True
                
                # If still need to move, continue
                self.log(f"Resuming - error: {abs_error:.2f}in")
            
            # Check blue guard BEFORE moving forward
            if not self.blue_guard.is_safe_to_advance():
                self.log("Blue boundary detected during approach - stopping")
                self.motor.stop()
                self._handle_blue_boundary()
                # After avoiding blue, try to continue approach
                continue
            
            # Calculate speed - reduce speed when very close to prevent overshoot
            if abs_error < 1.0:
                # Very close - use slower speed
                base_speed = max(8, min(DRIVE_SPEED, error * 1.5))  # Slower multiplier when close
            else:
                base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error * 2))
            
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
            
            last_distance = robot_front_distance_inches
            
            # Get actual speeds including encoder correction
            left_speed, right_speed, encoder_diff = self.motor.drive_forward_continuous(base_speed, steering)
            
            # Track alignment state for blind finish
            last_steering = steering
            last_x_offset = x_offset
            last_encoder_diff = encoder_diff
            
            centered_str = "CENTERED" if last_was_centered else f"off by {x_offset:+d}px"
            self.log(f"Bottom dist: {robot_front_distance_inches:.1f}in (target: {TARGET_DISTANCE_INCHES}in) | {centered_str} | L:{left_speed:.0f} R:{right_speed:.0f} | enc_diff:{encoder_diff:+d}")
            
            time.sleep(0.05)  # Match t5() timing exactly
    
    def _grab_can(self):
        """Grab sequence matching run_tests.py t7() exactly for tested reliability."""
        img, dets, _ = self.frame()
        self._display_frame(img, dets or [], [], "GRABBING", None, None)
        
        t = get_best_can(dets)
        if not t:
            self.log("No can")
            return False
        
        ready, reason = is_ready_to_measure(t)
        if not ready:
            self.log(f"Not ready: {reason}")
            return False
        
        # Use detection depth if available, otherwise get depth at center pixel
        if hasattr(t, 'depth_m') and t.depth_m > 0:
            d = t.depth_m
        else:
            x, y, w, h = t.bbox
            px, py = x + w // 2, y + h // 2
            d = self.cam.get_depth(px, py)
        
        if d <= 0:
            self.log("Bad depth")
            return False
        
        h_in = get_horizontal_distance(d * 100) / 2.54
        self.log(f"Dist: {h_in:.1f}in")
        move = h_in - CLAW_REACH_INCHES
        
        if move > 1:
            self.motor.move(move)
            time.sleep(0.3)
        
        # Stop motors before claw operation to prevent voltage sag
        self.motor.stop()
        time.sleep(0.1)
        
        # Match t7() timing exactly: time.sleep(0.5); open(); time.sleep(0.5); close(); time.sleep(0.5)
        time.sleep(0.5)
        self.claw.open()
        time.sleep(0.5)
        self.claw.close()
        time.sleep(0.5)
        
        # Extended recovery delay after closing to ensure power supply stabilizes
        # This is critical for subsequent motor operations (turns, moves)
        time.sleep(0.5)
        
        with self._lock:
            self.can_color = t.class_name.replace('_can', '')
        self.log(f"Grabbed {self.can_color}!")
        return True
    
    def _find_zone(self):
        """Fast zone search with frame display."""
        with self._lock:
            color = self.can_color or 'green'
        
        self.log(f"FINDING ZONE ({color})...")
        
        # Ensure motors are stopped and power supply has recovered (especially after grab)
        self.motor.stop()
        time.sleep(0.3)  # Recovery delay - critical if called after grab
        
        # Turn around first
        try:
            self.motor.turn(180)
            time.sleep(0.3)  # Let things settle after turn
        except Exception as e:
            self.log(f"Turn error: {e}")
            return None
        
        # Search for zone
        for search_iter in range(12):
            if self.abort:
                return None
            
            img, dets, _ = self.frame()
            self._display_frame(img, dets or [], [], "FINDING ZONE", None, None)
            
            if img is None:
                time.sleep(0.1)  # Matching t9() timing
                continue
            
            zones = [d for d in dets if d.is_zone and color in d.class_name and d.depth_m > 0]
            if zones:
                zone = zones[0]
                h_in = get_horizontal_distance(zone.depth_m * 100) / 2.54
                self.log(f"Found {zone.class_name} at {h_in:.1f}in")
                return zone
            
            if search_iter < 11:
                self.motor.stop()
                time.sleep(0.1)
                try:
                    self.motor.turn(30)
                    time.sleep(0.3)
                except Exception as e:
                    self.log(f"Search turn error: {e}")
        
        self.log("Zone not found")
        return None
    
    def _approach_zone(self, zone):
        """Fast approach to zone with frame display."""
        self.log(f"APPROACHING ZONE...")
        
        TARGET_DISTANCE_INCHES = 6
        offset_inches = 1.3
        
        try:
            self.motor._init()
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)
        except Exception as e:
            self.log(f"Motor initialization error: {e}")
            return False
        
        original_zone_color = zone.class_name if zone.is_zone else None
        
        while True:
            if self.abort:
                self.motor.stop()
                return False
            
            img, dets, _ = self.frame()
            
            # Find zone
            current_zone = None
            if img is not None and dets:
                if original_zone_color:
                    for d in dets:
                        if d.is_zone and d.class_name == original_zone_color:
                            current_zone = d
                            break
                if current_zone is None:
                    for d in dets:
                        if d.is_zone:
                            current_zone = d
                            break
            
            self._display_frame(img, dets or [], [], "APPROACHING ZONE", None, current_zone)
            
            # Check for keyboard input (manual override)
            command = self._check_keyboard_input()
            if command:
                if command == 'abort' or command == 'quit':
                    self.abort = True
                else:
                    # Manual override - stop autonomous and execute command
                    self.motor.stop()
                    self.log(f"Manual override: {command}")
                    self._handle_manual_command(command)
                    # After manual command, continue zone approach
                    continue
            
            if current_zone is None:
                self.log("Lost zone")
                self.motor.stop()
                return False
            
            if current_zone.depth_m <= 0:
                time.sleep(0.03)
                continue
            
            try:
                horiz_cm = get_horizontal_distance(current_zone.depth_m * 100)
                horiz_in = horiz_cm / 2.54
                robot_front_distance_inches = horiz_in - offset_inches
            except Exception as e:
                self.log(f"Distance calculation error: {e}")
                time.sleep(0.03)
                continue
            
            error = robot_front_distance_inches - TARGET_DISTANCE_INCHES
            
            if error <= 0.5:
                self.motor.stop()
                self.log(f"Zone approach complete: {robot_front_distance_inches:.1f}in")
                return True
            
            # Check blue guard BEFORE moving forward
            if not self.blue_guard.is_safe_to_advance():
                self.log("Blue boundary detected during zone approach - stopping")
                self.motor.stop()
                self._handle_blue_boundary()
                # After avoiding blue, try to continue zone approach
                continue
            
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error * 2))
            x_offset = current_zone.center[0] - FRAME_WIDTH // 2
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
            
            try:
                self.motor.drive_forward_continuous(base_speed, steering)
            except Exception as e:
                self.log(f"Drive error: {e}")
                self.motor.stop()
                time.sleep(0.1)
            time.sleep(0.03)
    
    def _release_can(self):
        """Release can and back up with proper recovery delays (matching t0() pattern)."""
        self.log("RELEASING...")
        
        img, dets, _ = self.frame()
        self._display_frame(img, dets or [], [], "RELEASING", None, None)
        
        # Stop motors before opening claw, then add recovery delay (matching t0())
        self.motor.stop()
        time.sleep(0.1)
        
        try:
            self.claw.open()
            time.sleep(0.5)  # Recovery delay after claw operation
            time.sleep(0.2)  # Additional recovery delay (matching t0())
            self.motor.move(-6)
        except Exception as e:
            self.log(f"Release error: {e}")
            return False
        
        with self._lock:
            self.can_color = None
        self.log("Released!")
        return True
    
    def run_full_cycle(self):
        """Run complete autonomous cycle: Search → Approach → Grab → Find Zone → Approach Zone → Release
        
        Note: Display is handled by run_continuous_display() which runs this function.
        This function focuses on the autonomous logic while display runs continuously.
        """
        self.abort = False
        with self._lock:
            self.can_color = None
        
        try:
            # Phase 1: Search for can
            can = self._continuous_search()
            if not can:
                self.log("No can found during search")
                return False
            
            # Phase 2: Approach can
            if not self._approach_can(can):
                self.log("Approach failed")
                return False
            
            # Phase 3: Grab can
            if not self._grab_can():
                self.log("Grab failed")
                return False
            
            # Phase 3.5: Move back after grab (like strategies.py FindMatchingCansStrategy)
            # This provides clearance and allows rechecking frame for next can or zone
            self.log("Moving back after grab...")
            try:
                self._prepare_motor_after_servo(is_backward=True)
                
                # Move back fixed distance (from strategies.py)
                max_retries = 2
                for retry in range(max_retries):
                    try:
                        self.motor.move(-SEARCH_BACKUP_DISTANCE)
                        break
                    except RuntimeError as e:
                        if "stuck" in str(e).lower() and retry < max_retries - 1:
                            self.log(f"Motors stuck on backup, retrying ({retry+1}/{max_retries})...")
                            self.motor.stop()
                            self.motor._raven = None
                            time.sleep(1.5)
                            continue
                        else:
                            raise
                
                # Wait for frame to stabilize after move-back
                time.sleep(TURN_SETTLE_DELAY)
                
                # Recheck frame - see what's visible now
                img, dets, blues = self.frame()
                if img is not None:
                    self.log("Frame recheck after move-back complete")
                    # Frame is displayed by continuous display loop, so we just log
                else:
                    self.log("No frame after move-back (continuing anyway)")
                    
            except Exception as e:
                self.log(f"Move-back error: {e} (continuing to zone search)")
                # Continue even if move-back fails
            
            # Phase 4: Find zone
            zone = self._find_zone()
            if not zone:
                self.log("Zone not found")
                return False
            
            # Phase 5: Approach zone
            if not self._approach_zone(zone):
                self.log("Zone approach failed")
                return False
            
            # Phase 6: Release can
            if not self._release_can():
                self.log("Release failed")
                return False
            
            self.log("✅ FULL CYCLE COMPLETE!")
            return True
            
        except KeyboardInterrupt:
            self.log("Interrupted by user")
            return False
        except Exception as e:
            self.log(f"Cycle error: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_continuous_display(self):
        """Run with continuous frame display - shows live feed at all times."""
        print("\n" + "="*50)
        print("AUTONOMOUS RUNNER - Continuous Display")
        print("Manual Override Keys:")
        print("  [1] Open Claw  [2] Close Claw")
        print("  [3] Forward 6in  [B] Backward 6in  [4] Turn 90deg")
        print("  [5] Approach Can  [7] Grab Can")
        print("  [8] Search Mode  [9] Find Zone")
        print("  [Q] Quit  [ESC] Abort Current Phase")
        print("="*50 + "\n")
        
        # Initialize camera
        print("Initializing camera...")
        try:
            self.cam.start()
        except Exception as e:
            print(f"[ERROR] Camera initialization failed: {e}")
            return False
        
        print("Warming up camera (waiting for frames to stabilize)...")
        for i in range(10):
            try:
                img, _ = self.cam.get_frames()
                if img is not None:
                    print(f"  Frame {i+1}/10 received")
            except Exception as e:
                print(f"  Frame {i+1}/10 error: {e}")
            time.sleep(0.1)
        print("Camera ready!\n")
        
        cv2.namedWindow(self.display_window)
        
        # Track cycle state
        cycle_running = False
        cycle_success = False
        
        # Start autonomous cycle in background thread
        def run_cycle():
            nonlocal cycle_running, cycle_success
            cycle_running = True
            try:
                cycle_success = self.run_full_cycle()
            except Exception as e:
                self.log(f"Cycle error: {e}")
                import traceback
                traceback.print_exc()
                cycle_success = False
            finally:
                cycle_running = False
        
        cycle_thread = threading.Thread(target=run_cycle, daemon=True)
        cycle_thread.start()
        
        # Main display loop - always shows live feed
        fps, fc, ft = 0, 0, time.time()
        last_display_img = None
        
        try:
            while True:
                # Get frame and process detections
                img, dets, blues = self.frame()
                
                if img is None:
                    # If no new frame, use last frame if available
                    if last_display_img is not None:
                        img = last_display_img
                    else:
                        print("[WARNING] No frame received, retrying...")
                        time.sleep(0.1)
                        continue
                else:
                    last_display_img = img.copy()
                
                # Calculate FPS
                fc += 1
                if time.time() - ft >= 1.0:
                    fps, fc, ft = fc, 0, time.time()
                
                # Store FPS for display method
                self._fps = fps
                
                # Determine current phase for display
                if cycle_running:
                    # Extract phase name from status
                    with self._lock:
                        phase_name = self.status
                    if not phase_name or phase_name == "":
                        phase_name = "AUTONOMOUS"
                else:
                    if cycle_success:
                        phase_name = "COMPLETE ✅"
                    else:
                        phase_name = "READY"
                
                # Get best can for highlighting (if not already highlighted by phase)
                best_can = get_best_can(dets) if dets else None
                
                # Display frame with current status - this updates the window continuously
                # This ensures live feed is always visible
                self._display_frame(img, dets or [], blues, phase_name, best_can, None)
                
                # Check for keyboard input
                command = self._check_keyboard_input()
                if command:
                    if command == 'quit':
                        self.abort = True
                        break
                    elif command == 'abort':
                        self.abort = True
                        self.motor.stop()
                        # Wait for cycle to finish aborting
                        time.sleep(0.2)
                    else:
                        # Manual override - execute command
                        self._handle_manual_command(command)
                
                # Small delay for display update
                time.sleep(0.033)  # ~30fps display rate
                
        except KeyboardInterrupt:
            self.abort = True
            self.log("Interrupted")
        except Exception as e:
            self.log(f"Display loop error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.abort = True
            self.motor.stop()
            # Wait for cycle thread to finish
            cycle_thread.join(timeout=2.0)
            try:
                self.cam.stop()
            except Exception:
                pass
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


if __name__ == "__main__":
    runner = AutonomousRunner()
    runner.run_continuous_display()
