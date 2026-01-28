"""Test Runner. Keys: 1-9,0 for tests, a=turn around, b=backward, q=quit, ESC=abort, s=save"""
import cv2
import time
import numpy as np
from config import (FRAME_WIDTH, FRAME_HEIGHT, MIN_CONFIDENCE,
                    MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX,
                    BLUE_SAFETY_DISTANCE_M, CLAW_REACH_INCHES, MOVE_MAX_SPEED,
                    STEERING_KP, MAX_STEERING, DRIVE_SPEED, MIN_DRIVE_SPEED,
                    APPROACH_CAN_DISTANCE_INCHES, CAMERA_TO_FRONT_OFFSET_INCHES)
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from motor import Motor
from claw import Claw
from utils import (get_horizontal_distance, is_fully_visible, is_ready_to_measure,
                   get_best_can, blue_blocks_path, approach_can_iterative)


class TestRunner:
    def __init__(self):
        self.cam = RealSenseCamera()
        self.yolo = YOLODetector()
        self.hsv = BlueBoundaryDetector()
        self.motor = Motor()
        self.claw = Claw()
        self.status = ""
        self.abort = False
        self.can_color = None
        self.clicked_pixel = None  # (x, y) for click-to-measure in test 8
        self.clicked_depth_info = None  # (depth_m, horiz_in, horiz_cm) for display

    def frame(self):
        """Get current frame with detections. Returns (img, yolo_dets, hsv_dets)."""
        img, _ = self.cam.get_frames()
        if img is None: 
            return None, [], []
        # Process detections
        yolo_dets = self.yolo.detect(img, self.cam.get_depth_at_box)
        hsv_dets = self.hsv.detect(img, self.cam.get_depth)
        return img, yolo_dets, hsv_dets

    def blue_safe(self, blues):
        if not blues: return True, 999
        nearest = min((b.depth_m for b in blues if b.depth_m > 0), default=999)
        return nearest > BLUE_SAFETY_DISTANCE_M, nearest

    def log(self, msg):
        print(f"  {msg}")
        self.status = msg

    def _mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for click-to-measure depth in test 8."""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Get depth at clicked pixel
            depth_m = self.cam.get_depth(x, y)
            if depth_m > 0:
                # Calculate horizontal distance (same as in t5)
                horiz_cm = get_horizontal_distance(depth_m * 100)
                horiz_in = horiz_cm / 2.54
                
                # Check if LIDAR is available (camera has get_horizontal_distance method)
                lidar_horiz_cm = None
                if hasattr(self.cam, 'get_horizontal_distance'):
                    lidar_horiz_cm = self.cam.get_horizontal_distance(x, y)
                    if lidar_horiz_cm <= 0:
                        lidar_horiz_cm = None
                
                self.clicked_pixel = (x, y)
                self.clicked_depth_info = (depth_m, horiz_in, horiz_cm, lidar_horiz_cm)
                
                print(f"\n  [CLICK] Pixel ({x}, {y}):")
                print(f"    Raw Depth (diagonal): {depth_m*100:.1f}cm ({depth_m:.3f}m)")
                print(f"    Horizontal Distance: {horiz_in:.1f}in ({horiz_cm:.1f}cm)")
                if lidar_horiz_cm is not None:
                    lidar_horiz_in = lidar_horiz_cm / 2.54
                    print(f"    LIDAR Horizontal: {lidar_horiz_in:.1f}in ({lidar_horiz_cm:.1f}cm)")
            else:
                self.clicked_pixel = (x, y)
                self.clicked_depth_info = None
                print(f"\n  [CLICK] Pixel ({x}, {y}): No valid depth")

    def _display_search_frame(self, img, dets, blues, check_count, distance_moved):
        """Display frame during search with search status."""
        if img is None:
            return
        
        # Draw detections
        disp = self.yolo.draw(img.copy())
        disp = self.hsv.draw(disp)
        
        # Draw clicked pixel marker and info if available
        if self.clicked_pixel is not None:
            px, py = self.clicked_pixel
            # Draw crosshair at clicked pixel
            cv2.line(disp, (px-10, py), (px+10, py), (0, 255, 255), 2)
            cv2.line(disp, (px, py-10), (px, py+10), (0, 255, 255), 2)
            cv2.circle(disp, (px, py), 3, (0, 255, 255), -1)
            
            # Display depth info near clicked pixel
            if self.clicked_depth_info:
                depth_m, horiz_in, horiz_cm = self.clicked_depth_info[:3]
                lidar_horiz_cm = self.clicked_depth_info[3] if len(self.clicked_depth_info) > 3 else None
                depth_cm = depth_m * 100
                
                # Build text lines
                lines = []
                lines.append(f"Raw Depth (diagonal): {depth_cm:.1f}cm ({depth_m:.3f}m)")
                lines.append(f"Horizontal Distance: {horiz_in:.1f}in ({horiz_cm:.1f}cm)")
                if lidar_horiz_cm is not None:
                    lidar_horiz_in = lidar_horiz_cm / 2.54
                    lines.append(f"LIDAR Horizontal: {lidar_horiz_in:.1f}in ({lidar_horiz_cm:.1f}cm)")
                
                # Calculate text sizes
                text_sizes = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0] for line in lines]
                max_width = max(size[0] for size in text_sizes)
                line_height = text_sizes[0][1]
                total_height = len(lines) * (line_height + 2) - 2
                
                # Position text above clicked pixel
                text_x = max(5, min(px - max_width//2, 640 - max_width - 5))
                text_y = max(total_height + 5, py - 10)
                
                # Draw background rectangle
                cv2.rectangle(disp, (text_x-3, text_y-total_height-3), 
                            (text_x+max_width+3, text_y+3), (0, 0, 0), -1)
                cv2.rectangle(disp, (text_x-3, text_y-total_height-3), 
                            (text_x+max_width+3, text_y+3), (0, 255, 255), 1)
                
                # Draw text lines
                for i, line in enumerate(lines):
                    y_pos = text_y - (len(lines) - i - 1) * (line_height + 2)
                    cv2.putText(disp, line, (text_x, y_pos), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            else:
                # No valid depth
                info_text = f"({px},{py}): No depth"
                text_size = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                text_x = max(5, min(px - text_size[0]//2, 640 - text_size[0] - 5))
                text_y = max(20, py - 15)
                cv2.rectangle(disp, (text_x-2, text_y-text_size[1]-2), 
                            (text_x+text_size[0]+2, text_y+2), (0, 0, 0), -1)
                cv2.putText(disp, info_text, (text_x, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
        
        # Add search status overlay
        cv2.rectangle(disp, (0, 0), (640, 60), (40, 40, 40), -1)
        cv2.putText(disp, f"SEARCHING - Forward check {check_count}", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(disp, f"Cans: {len([d for d in (dets or []) if d.is_can])} | Blue: {len(blues)}", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Add click instruction
        cv2.putText(disp, "Click pixel to measure depth", (400, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 255), 1)
        
        # Highlight any cans found
        if dets:
            for d in dets:
                if d.is_can:
                    x, y, w, h = d.bbox
                    cv2.rectangle(disp, (x-3, y-3), (x+w+3, y+h+3), (0, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Tests', disp)
        cv2.waitKey(1)  # Update display

    def _show_can_found(self, img, dets, can):
        """Display frame with found can highlighted."""
        if img is None:
            return
        
        # Draw detections
        disp = self.yolo.draw(img.copy())
        disp = self.hsv.draw(disp)
        
        # Highlight the found can
        if can:
            x, y, w, h = can.bbox
            # Draw bright green rectangle around found can
            cv2.rectangle(disp, (x-5, y-5), (x+w+5, y+h+5), (0, 255, 0), 4)
            cv2.putText(disp, f"FOUND: {can.class_name} {can.confidence:.0%}", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            # Draw center point
            cv2.circle(disp, can.center, 8, (0, 255, 0), -1)
            cv2.circle(disp, can.center, 8, (255, 255, 255), 2)
        
        # Add status overlay
        cv2.rectangle(disp, (0, 0), (640, 60), (0, 150, 0), -1)
        cv2.putText(disp, "CAN FOUND!", (10, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(disp, "Preparing to approach...", (10, 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)
        
        # Show frame and keep it visible
        cv2.imshow('Tests', disp)
        cv2.waitKey(100)  # Brief display update

    # Level 1: Unit
    def t1(self):
        print("\n=== [1] Claw Open ===")
        # Stop motors before opening claw
        self.motor.stop()
        time.sleep(0.2)
        self.claw.open()
        # Extended recovery delay after ANY servo operation - Raven board needs time
        time.sleep(0.8)  # Increased recovery delay for voltage/power stabilization
        self.log("Opened")

    def t2(self):
        print("\n=== [2] Claw Close ===")
        # Stop motors before closing to prevent voltage sag
        self.motor.stop()
        time.sleep(0.2)  # Ensure motors are fully stopped
        self.claw.close()
        # Extended recovery delay after closing - critical for power supply to stabilize
        time.sleep(0.5)
        self.log("Closed")

    def t3(self):
        print("\n=== [3] Motor Fwd 6in ===")
        # Ensure motors are stopped and power supply has fully recovered
        # After ANY servo operation, we need extended recovery time
        self.motor.stop()
        time.sleep(0.5)  # Extended recovery delay - Raven board needs time after servo ops
        # Force motor reinitialization to ensure clean state
        print("  Reinitializing motors after servo operation...")
        self.motor._raven = None  # Force reinit
        time.sleep(0.2)
        self.log(f"Moved {self.motor.move(6):.1f}in")

    def t3b(self):
        print("\n=== [B] Motor Backward 6in ===")
        # Ensure motors are stopped and power supply has fully recovered
        # This is especially critical after claw operations
        print("  Stopping motors...")
        self.motor.stop()
        time.sleep(0.8)  # Extended recovery delay - Raven board needs time after servo ops
        # Force motor reinitialization to ensure clean state
        print("  Reinitializing motors after servo operation...")
        self.motor._raven = None  # Force reinit
        time.sleep(0.3)
        print("  Attempting backward movement...")
        try:
            result = self.motor.move(-6)
            self.log(f"Moved {result:.1f}in")
        except Exception as e:
            print(f"  ERROR during backward movement: {e}")
            self.log(f"ERROR: {e}")
            # Try stopping again and wait even longer
            self.motor.stop()
            self.motor._raven = None  # Force reinit again
            time.sleep(1.0)  # Even longer delay
            print("  Retrying after extended delay...")
            result = self.motor.move(-6)
            self.log(f"Moved {result:.1f}in (retry)")

    def t4(self):
        print("\n=== [4] Motor Turn 90 ===")
        # Ensure motors are stopped and power supply has fully recovered
        # After ANY servo operation, we need extended recovery time
        self.motor.stop()
        time.sleep(0.8)  # Extended recovery delay - Raven board needs time after servo ops
        # Force motor reinitialization to ensure clean state
        print("  Reinitializing motors after servo operation...")
        self.motor._raven = None  # Force reinit
        time.sleep(0.3)
        self.log(f"Turned {self.motor.turn(90):.1f}deg")

    def _blind_finish_with_alignment(self, remaining_distance, last_steering, last_encoder_diff, last_x_offset):
        """
        Hybrid blind finish ensuring can stays centered.
        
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
        from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV, HEADING_KP
        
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
            # If can was off-center, apply correction to center it
            STEERING_KP = 0.15  # Same as t5()
            MAX_STEERING = 10
            # Calculate steering correction needed to center (opposite of offset)
            centering_steering = -last_x_offset * STEERING_KP
            centering_steering = max(-MAX_STEERING, min(MAX_STEERING, centering_steering))
            
            # Blend: use last_steering (what we were doing) + centering correction
            # Start with more centering, fade to maintaining last steering
            self.log(f"  Blind finish Phase 1: {phase1_distance:.1f}in centering (last_x_offset: {last_x_offset:+d}px)")
            phase1_counts = phase1_distance * COUNTS_PER_INCH
            
            # Drive phase1_distance using drive_forward_continuous with steering fade
            while True:
                left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
                right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
                avg_counts = (left_counts + right_counts) / 2
                
                if avg_counts >= phase1_counts:
                    break
                
                # Fade from centering steering to reduced last steering
                progress = avg_counts / phase1_counts
                # Start with centering correction, fade to reduced last steering
                # Early: use centering_steering, Late: use reduced last_steering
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
            self.motor.move(phase2_distance)
        
        # Final verification
        final_left = abs(self.motor._raven.get_motor_encoder(self.motor._L))
        final_right = abs(self.motor._raven.get_motor_encoder(self.motor._R))
        final_encoder_diff = final_right - final_left
        
        # Calculate encoder drift during blind finish
        encoder_drift = abs(final_encoder_diff - initial_encoder_diff)
        
        # Estimate final alignment error based on encoder drift
        # Rough estimate: 1 pixel per 10 encoder counts difference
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

    # Level 2: Integration
    def t5(self):
        """Approach can using initial detection and encoder-based distance tracking."""
        print("\n=== [5] Approach Can ===")
        self.abort = False
        
        print("Getting initial frame...")
        img, dets, blues = self.frame()
        if img is None:
            self.log("No frame"); return False
        t = get_best_can(dets)
        if not t: self.log("No can"); return False
        if blue_blocks_path(blues, t): self.log("Blue blocks path"); return False
        
        from utils import get_bottom_midpoint_pixel, get_horizontal_distance
        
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
        # CENTER_TOLERANCE_PX is imported from config (line 6)
        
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
            
            img, dets, _ = self.frame()
            if img is None:
                self.log("Lost camera feed, stopping...")
                self.motor.stop()
                return False
            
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
                if img and dets:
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
            
            time.sleep(0.05)

    def t6(self):
        print("\n=== [6] Blue Avoidance ===")
        _, _, blues = self.frame()
        safe, dist = self.blue_safe(blues)
        if safe: self.log(f"Safe, blue at {dist*100:.0f}cm")
        else:
            self.log(f"Blue at {dist*100:.0f}cm! Avoiding")
            # Ensure motors are stopped and power supply has recovered
            self.motor.stop()
            time.sleep(0.2)
            self.motor.move(-6)
            time.sleep(0.2)  # Recovery delay before turn
            self.motor.stop()
            time.sleep(0.1)
            self.motor.turn(90)

    def t7(self):
        print("\n=== [7] Grab Sequence ===")
        _, dets, _ = self.frame()
        t = get_best_can(dets)
        if not t: self.log("No can"); return False
        ready, reason = is_ready_to_measure(t)
        if not ready: self.log(f"Not ready: {reason}"); return False
        # Use detection depth if available, otherwise get depth at center pixel
        if hasattr(t, 'depth_m') and t.depth_m > 0:
            d = t.depth_m
        else:
            x, y, w, h = t.bbox
            px, py = x + w // 2, y + h // 2
            d = self.cam.get_depth(px, py)
        if d <= 0: self.log("Bad depth"); return False
        h_in = get_horizontal_distance(d * 100) / 2.54
        self.log(f"Dist: {h_in:.1f}in")
        move = h_in - CLAW_REACH_INCHES
        if move > 1: self.motor.move(move); time.sleep(0.3)
        # Stop motors before claw operation to prevent voltage sag
        self.motor.stop()
        time.sleep(0.1)
        time.sleep(0.5); self.claw.open(); time.sleep(0.5); self.claw.close(); time.sleep(0.5)
        # Extended recovery delay after closing to ensure power supply stabilizes
        # This is critical for subsequent motor operations (turns, moves)
        time.sleep(0.5)
        self.can_color = t.class_name.replace('_can', '')
        self.log(f"Grabbed {self.can_color}!")
        return True

    # Level 3: Behavior
    def t8(self):
        """Fast continuous search - moves forward while detecting cans, locks on instantly when found."""
        print("\n=== [8] Search Mode (Continuous) ===")
        print("  Click on any pixel to measure depth!")
        self.abort = False
        
        # Set up mouse callback for click-to-measure
        self.clicked_pixel = None
        self.clicked_depth_info = None
        cv2.setMouseCallback('Tests', self._mouse_callback)
        
        # Quick initialization - get one frame to verify camera
        img, dets, blues = self.frame()
        if img is None:
            self.log("Failed to get camera frames")
            cv2.setMouseCallback('Tests', lambda *args: None)  # Clear callback
            return False
        
        # Initialize motors and reset encoders
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        # Search parameters
        import math
        from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
        search_speed = 40  # Fast search speed
        max_search_distance_inches = 60  # Maximum distance to search before giving up
        max_search_counts = max_search_distance_inches * COUNTS_PER_INCH
        
        # Continuous search loop - move forward while detecting
        self.log("Starting continuous search - moving forward while detecting...")
        can_found = None
        consecutive_detections = 0
        required_consecutive = 2  # Need 2 consecutive detections to lock on (reduces false positives)
        
        loop_count = 0
        while True:
            if self.abort:
                self.motor.stop()
                cv2.setMouseCallback('Tests', lambda *args: None)  # Clear callback
                return False
            
            loop_count += 1
            
            # Get frame and process detections (while moving!)
            img, dets, blues = self.frame()
            
            # Check encoder distance
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2
            distance_moved = avg_counts / COUNTS_PER_INCH
            
            # Check if we've searched far enough
            if avg_counts >= max_search_counts:
                self.motor.stop()
                self.log(f"Max search distance reached ({distance_moved:.1f}in) - no can found")
                cv2.setMouseCallback('Tests', lambda *args: None)  # Clear callback
                return False
            
            # Check for blue boundaries (safety check)
            if blues:
                safe, nearest_blue_dist = self.blue_safe(blues)
                if not safe:
                    # Blue boundary too close - stop and avoid
                    self.motor.stop()
                    nearest_blue_cm = nearest_blue_dist * 100
                    self.log(f"⚠️ BLUE BOUNDARY at {nearest_blue_cm:.0f}cm! Avoiding...")
                    
                    # Back up and turn
                    time.sleep(0.2)
                    try:
                        self.motor.move(-6)
                        time.sleep(0.2)
                        self.motor.turn(90)
                        time.sleep(0.2)
                        # Reset encoders after turn
                        self.motor._raven.set_motor_encoder(self.motor._L, 0)
                        self.motor._raven.set_motor_encoder(self.motor._R, 0)
                    except Exception as e:
                        self.log(f"Blue avoidance error: {e}")
                    continue
            
            # Display frame with search status and clicked pixel info
            if img is not None:
                self._display_search_frame(img, dets, blues, loop_count, distance_moved)
            
            # Look for cans while moving
            if img is not None and dets:
                t = get_best_can(dets)
                
                if t and t.confidence >= MIN_CONFIDENCE:
                    # Check if blue blocks path to can
                    if not blue_blocks_path(blues, t):
                        consecutive_detections += 1
                        
                        # Display search status
                        if loop_count % 10 == 0:  # Log every 10th frame
                            self.log(f"Searching... {distance_moved:.1f}in | Can detected: {t.class_name} ({consecutive_detections}/{required_consecutive})")
                        
                        # Lock on when we have consecutive detections
                        if consecutive_detections >= required_consecutive:
                            can_found = t
                            self.motor.stop()  # Stop immediately when can is locked
                            self.log(f"🔒 LOCKED ON: {t.class_name} at {distance_moved:.1f}in!")
                            break
                    else:
                        consecutive_detections = 0  # Reset if blue blocks path
                else:
                    consecutive_detections = 0  # Reset if no good can
            else:
                consecutive_detections = 0  # Reset if no detections
            
            # Continue moving forward while searching
            _, _, _ = self.motor.drive_forward_continuous(search_speed, 0)  # Straight line, encoder correction only
            time.sleep(0.02)  # Fast loop - 20ms (~50fps processing)
        
        # Can found! Transition immediately to approach (no pause)
        if can_found is None:
            self.motor.stop()
            self.log("Search complete - no can found")
            cv2.setMouseCallback('Tests', lambda *args: None)  # Clear callback
            return False
        
        # Show can found briefly
        img, dets, blues = self.frame()
        if img is not None:
            self._show_can_found(img, dets, can_found)
        time.sleep(0.5)  # Brief visual confirmation
        
        # Immediately transition to approach - seamless connection
        self.log("Transitioning to approach...")
        
        # Reset encoders for approach
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        # Clear callback before transitioning to approach
        cv2.setMouseCallback('Tests', lambda *args: None)
        
        # Call t5() approach - it will handle the rest
        return self.t5()

    def t9(self):
        print("\n=== [9] Find Zone ===")
        self.abort = False
        # Ensure motors are stopped and power supply has recovered (especially after grab)
        self.motor.stop()
        time.sleep(0.3)  # Recovery delay - critical if called after t7 (grab)
        color = self.can_color or 'green'
        self.log(f"Looking for {color}_zone")
        for _ in range(12):
            if self.abort: return False
            img, dets, _ = self.frame()
            if img is None:
                time.sleep(0.1)
                continue
            zones = [d for d in dets if d.is_zone and color in d.class_name and d.depth_m > 0]
            if zones:
                self.log(f"Found {zones[0].class_name}"); return True
            # Ensure motors are stopped before each turn
            self.motor.stop()
            time.sleep(0.1)
            self.motor.turn(30); time.sleep(0.3)
        self.log("Zone not found"); return False

    def t10(self):
        print("\n=== [A] Turn Around and Find Zone ===")
        """Turn around 180 degrees and search for matching zone (assumes can is already grabbed)."""
        self.abort = False
        # Ensure motors are stopped and power supply has recovered (especially after grab)
        self.motor.stop()
        time.sleep(0.3)  # Recovery delay - critical if called after t7 (grab)
        
        color = self.can_color or 'green'
        self.log(f"Turning around 180 degrees to face zone direction ({color} zone)...")
        
        # Turn 180 degrees to face opposite direction (towards zone)
        actual_turn = self.motor.turn(180)
        self.log(f"Turned {actual_turn:.1f}deg")
        
        # Let things settle after turn
        time.sleep(0.3)
        
        # Enhanced zone search - similar to t9 but after turning
        self.log(f"Searching for {color}_zone...")
        for search_iter in range(12):
            if self.abort:
                return False
            
            img, dets, _ = self.frame()
            if img is None:
                time.sleep(0.1)
                continue
            
            # Look for matching zone
            zones = [d for d in dets if d.is_zone and color in d.class_name and d.depth_m > 0]
            if zones:
                zone = zones[0]
                # Measure distance to zone
                h_in = get_horizontal_distance(zone.depth_m * 100) / 2.54
                self.log(f"Found {zone.class_name} at {h_in:.1f}in")
                
                # Visual feedback - highlight zone
                if img is not None:
                    disp = self.yolo.draw(img.copy())
                    x, y, w, h = zone.bbox
                    cv2.rectangle(disp, (x-5, y-5), (x+w+5, y+h+5), (0, 255, 0), 4)
                    cv2.putText(disp, f"ZONE: {zone.class_name}", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(disp, f"Distance: {h_in:.1f}in", (x, y+h+20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    cv2.imshow('Tests', disp)
                    cv2.waitKey(500)
                
                return True
            
            # Turn 30 degrees to search
            if search_iter < 11:  # Don't turn on last iteration
                self.motor.stop()
                time.sleep(0.1)
                self.motor.turn(30)
                time.sleep(0.3)
        
        self.log("Zone not found after search")
        return False

    def t12(self):
        """Back up fast, detect another can, and approach it. Assumes claw has already gripped a can."""
        print("\n=== [C] Back Up and Approach Another Can ===")
        self.abort = False
        
        # Phase 1: Fast backward movement using motor.move() (simpler and more reliable)
        self.log("Phase 1: Fast backward movement...")
        self.motor.stop()
        time.sleep(0.2)
        
        target_inches = 30
        self.log(f"Backing up {target_inches} inches...")
        
        # Use motor.move() with negative value for backward movement
        # This uses encoder-based correction automatically
        try:
            actual_move = self.motor.move(-target_inches)
            self.log(f"Backed up {abs(actual_move):.1f} inches")
        except Exception as e:
            self.log(f"Error during backward movement: {e}")
            return False
        
        time.sleep(0.3)
        
        # Phase 2: Stop and scan for can
        self.log("Phase 2: Stopped - scanning FOV for another can...")
        self.motor.stop()
        time.sleep(0.3)  # Let robot settle
        
        # Get frame and detect cans
        img, dets, blues = self.frame()
        if img is None:
            self.log("No frame after stop")
            return False
        
        # Display frame
        self._display_search_frame(img, dets or [], blues, 0, 0)
        
        # Look for can in FOV (try to exclude the one we're holding if possible)
        if not dets:
            dets = []
        
        # Find best can (get_best_can will filter appropriately)
        t = get_best_can(dets)
        if not t or t.confidence < MIN_CONFIDENCE:
            self.log("No can found in FOV after backing up")
            return False
        
        self.log(f"Found {t.class_name} in FOV!")
        self._show_can_found(img, dets, t)
        time.sleep(1.5)
        
        # Phase 3: Approach the new can using t5() logic
        self.log("Phase 3: Approaching new can...")
        # Reset encoders before approach to ensure clean baseline
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        # Call t5() approach logic
        return self.t5()

    def t0(self):
        print("\n" + "="*40 + "\n=== [0] FULL CYCLE ===\n" + "="*40)
        self.abort = False; self.can_color = None
        if not self.t8(): return False
        if self.abort: return False
        if not self.t5(): return False
        if self.abort: return False
        if not self.t7(): return False
        if self.abort: return False
        if not self.t9(): return False
        if self.abort: return False
        _, dets, _ = self.frame()
        zones = [d for d in dets if d.is_zone and self.can_color in d.class_name and d.depth_m > 0]
        if zones:
            h_in = get_horizontal_distance(zones[0].depth_m * 100) / 2.54
            if h_in > 6: 
                self.motor.stop()
                time.sleep(0.2)
                self.motor.move(h_in - 6); time.sleep(0.3)
        # Stop motors before opening claw, then add recovery delay
        self.motor.stop()
        time.sleep(0.1)
        self.claw.open(); time.sleep(0.5)
        time.sleep(0.2)  # Recovery delay after claw operation
        self.motor.move(-6)
        self.log("COMPLETE!"); return True

    def run(self):
        print("Initializing camera...")
        self.cam.start()
        print("Warming up camera (waiting for frames to stabilize)...")
        # Flush initial frames and wait for stable stream
        for i in range(10):
            img, _ = self.cam.get_frames()
            if img is not None:
                print(f"  Frame {i+1}/10 received")
            time.sleep(0.1)
        print("Camera ready!\n")
        
        cv2.namedWindow('Tests')
        fps, fc, ft = 0, 0, time.time()
        try:
            while True:
                img, dets, blues = self.frame()
                if img is None: 
                    print("[WARNING] No frame received, retrying...")
                    time.sleep(0.1)
                    continue
                t = get_best_can(dets)
                fc += 1
                if time.time() - ft >= 1: fps, fc, ft = fc, 0, time.time()
                disp = self.yolo.draw(img.copy())
                disp = self.hsv.draw(disp)
                cv2.rectangle(disp, (0,0), (640,30), (40,40,40), -1)
                cv2.putText(disp, f"FPS:{fps} Y:{len(dets)} B:{len(blues)}", (10,22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
                if t:
                    x,y,w,h = t.bbox
                    ready, _ = is_ready_to_measure(t)
                    cv2.rectangle(disp, (x-2,y-2), (x+w+2,y+h+2), (0,255,0) if ready else (0,165,255), 3)
                    cv2.circle(disp, (x+w//2, y+h), 5, (255,0,255), -1)
                if self.status:
                    cv2.putText(disp, self.status, (10,460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
                cv2.rectangle(disp, (480,35), (635,225), (30,30,30), -1)
                for i, txt in enumerate(["[1]Open [2]Close","[3]Fwd [B]Back [4]Turn","[5]Approach","[6]Blue [7]Grab","[8]Search [9]Zone","[A]Turn+Zone [C]Back+Can","[0] FULL CYCLE"]):
                    cv2.putText(disp, txt, (485, 52+i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
                cv2.imshow('Tests', disp)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'): break
                elif k == 27: self.abort = True
                elif k == ord('1'): self.t1()
                elif k == ord('2'): self.t2()
                elif k == ord('3'): self.t3()
                elif k == ord('b') or k == ord('B'): self.t3b()
                elif k == ord('4'): self.t4()
                elif k == ord('5'): self.t5()
                elif k == ord('6'): self.t6()
                elif k == ord('7'): self.t7()
                elif k == ord('8'): self.t8()
                elif k == ord('9'): self.t9()
                elif k == ord('a') or k == ord('A'): self.t10()
                elif k == ord('c') or k == ord('C'): self.t12()
                elif k == ord('0'): self.t0()
                elif k == ord('s'): cv2.imwrite(f'snap_{int(time.time())}.png', disp)
        finally:
            self.motor.stop(); self.cam.stop(); cv2.destroyAllWindows()

if __name__ == "__main__":
    TestRunner().run()
