"""Test Runner. Keys: 1-9,0 for tests, a=turn around, b=backward, q=quit, ESC=abort, s=save"""
import cv2
import time
import numpy as np
from config import (FRAME_WIDTH, FRAME_HEIGHT, MIN_CONFIDENCE,
                    MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX,
                    BLUE_SAFETY_DISTANCE_M, CLAW_REACH_INCHES)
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

    def _display_search_frame(self, img, dets, blues, check_count, distance_moved):
        """Display frame during search with search status."""
        if img is None:
            return
        
        # Draw detections
        disp = self.yolo.draw(img.copy())
        disp = self.hsv.draw(disp)
        
        # Add search status overlay
        cv2.rectangle(disp, (0, 0), (640, 60), (40, 40, 40), -1)
        cv2.putText(disp, f"SEARCHING - Forward check {check_count}", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(disp, f"Cans: {len([d for d in (dets or []) if d.is_can])} | Blue: {len(blues)}", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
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
        print("\n=== [8] Search Mode ===")
        self.abort = False
        
        # Ensure we have fresh frames before starting
        print("Getting initial frame...")
        img = None
        for _ in range(5):
            img, dets, blues = self.frame()
            if img is not None:
                print("  Frame received")
                break
            time.sleep(0.1)
        if img is None:
            self.log("Failed to get camera frames"); return False
        
        # Phase 1: Fast initial forward movement (straight line, very fast)
        self.log("Phase 1: Fast forward movement (straight line)...")
        self.motor.stop()
        time.sleep(0.3)  # Longer pause before starting movement
        
        # Move forward quickly at higher speed using drive_forward_continuous
        # Reset encoders for distance tracking
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        target_inches = 30
        # Calculate COUNTS_PER_INCH (same as motor.py)
        import math
        from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
        target_counts = target_inches * COUNTS_PER_INCH
        fast_speed = 45  # Higher speed for fast initial movement (default is 20)
        
        self.log(f"Moving forward quickly ({target_inches} inches at speed {fast_speed})...")
        
        # Drive forward at high speed until target distance reached
        # Check for blue boundaries periodically during movement using HSV detection
        blue_check_counter = 0
        blue_check_interval = 15  # Check every 15 iterations (~150ms) - balance between safety and performance
        blue_encountered = False
        actual_inches = 0
        
        while True:
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2
            
            if avg_counts >= target_counts:
                break
            
            # Check for blue boundaries periodically (not every loop for performance)
            blue_check_counter += 1
            if blue_check_counter >= blue_check_interval:
                blue_check_counter = 0
                
                # Get frame and detect blue boundaries using HSV
                img, dets, blues = self.frame()
                
                if blues:
                    # Check if blue boundary is too close using existing blue_safe function
                    safe, nearest_blue_dist = self.blue_safe(blues)
                    
                    if not safe:
                        # Blue boundary too close - stop immediately
                        self.motor.stop()
                        blue_encountered = True
                        nearest_blue_cm = nearest_blue_dist * 100
                        actual_inches = avg_counts / COUNTS_PER_INCH
                        
                        self.log(f"⚠️ BLUE BOUNDARY DETECTED at {nearest_blue_cm:.0f}cm! Stopping movement...")
                        self.log(f"Movement stopped early at {actual_inches:.1f}in (target: {target_inches}in)")
                        
                        # Back up for safety margin
                        time.sleep(0.2)
                        backup_inches = 6
                        self.log(f"Backing up {backup_inches} inches for safety...")
                        try:
                            backup_actual = self.motor.move(-backup_inches)
                            self.log(f"Backed up {abs(backup_actual):.1f} inches")
                            time.sleep(0.3)
                        except Exception as e:
                            self.log(f"Backup error: {e}")
                        
                        # Turn to avoid blue boundary and continue search
                        self.log("Turning 90 degrees to avoid blue boundary...")
                        time.sleep(0.2)
                        try:
                            turn_actual = self.motor.turn(90)
                            self.log(f"Turned {turn_actual:.1f} degrees")
                            time.sleep(0.3)
                        except Exception as e:
                            self.log(f"Turn error: {e}")
                        
                        break
            
            # Drive forward at high speed with encoder-based straight-line correction
            _, _, _ = self.motor.drive_forward_continuous(fast_speed, 0)  # No visual steering, just encoder correction
            time.sleep(0.01)
        
        self.motor.stop()
        
        # Verify movement accuracy
        if not blue_encountered:
            final_left = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            final_right = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            final_avg = (final_left + final_right) / 2
            actual_inches = final_avg / COUNTS_PER_INCH
            encoder_diff = abs(final_right - final_left)
            
            self.log(f"Movement complete: {actual_inches:.1f}in (target: {target_inches}in) | Encoder diff: {encoder_diff:.0f}")
        else:
            # Already logged above when blue was encountered
            encoder_diff = abs(abs(self.motor._raven.get_motor_encoder(self.motor._R)) - 
                             abs(self.motor._raven.get_motor_encoder(self.motor._L)))
            self.log(f"Movement stopped due to blue boundary | Final encoder diff: {encoder_diff:.0f}")
        
        # Longer pause for robot to fully settle after fast movement
        time.sleep(0.8)  # Increased from 0.3s - robot needs time to settle
        
        # Phase 2: Stop and check FOV for can (with multiple frame verification)
        self.log("Phase 2: Stopped - scanning FOV for can...")
        self.motor.stop()
        time.sleep(0.5)  # Increased from 0.3s - let robot fully settle
        
        # Get multiple frames to verify can detection (more accurate)
        can_detections = []
        for check_attempt in range(3):
            img, dets, blues = self.frame()
            if img is None:
                self.log(f"  Check {check_attempt+1}/3: No frame"); 
                time.sleep(0.2)
                continue
            
            # Display frame
            self._display_search_frame(img, dets or [], blues, check_attempt+1, actual_inches)
            
            # Look for can in FOV
            if not dets:
                dets = []
            
            t = get_best_can(dets)
            if t and t.confidence >= MIN_CONFIDENCE:
                can_detections.append(t)
                self.log(f"  Check {check_attempt+1}/3: Found {t.class_name} (conf: {t.confidence:.0%})")
            else:
                self.log(f"  Check {check_attempt+1}/3: No can detected")
            
            time.sleep(0.3)  # Pause between checks
        
        # Verify we consistently found a can
        if not can_detections:
            self.log("No can found in FOV after fast movement (checked 3 times)")
            return False
        
        # Use the can with highest confidence from all detections
        t = max(can_detections, key=lambda d: d.confidence)
        self.log(f"Found {t.class_name} in FOV! (best of {len(can_detections)} detections, conf: {t.confidence:.0%})")
        
        # Get final frame and show can found
        img, dets, blues = self.frame()
        if img is not None:
            self._show_can_found(img, dets, t)
        
        # Longer pause before approach to ensure everything is settled
        time.sleep(2.0)  # Increased from 1.5s - more time to verify and prepare
        
        # Phase 3: Approach the can directly (t5 handles alignment internally)
        self.log("Phase 3: Approaching can...")
        
        # Verify can is still visible before approach
        img, dets, _ = self.frame()
        if img is None:
            self.log("No frame before approach"); return False
        
        # Re-check can is still there
        approach_can = None
        if dets:
            for d in dets:
                if d.is_can and (not approach_can or d.confidence > approach_can.confidence):
                    approach_can = d
        
        if not approach_can or approach_can.confidence < MIN_CONFIDENCE:
            self.log("Can disappeared before approach - aborting")
            return False
        
        self.log(f"Can verified before approach: {approach_can.class_name} (conf: {approach_can.confidence:.0%})")
        time.sleep(0.5)  # Final pause before approach
        
        # Reset encoders before approach to ensure clean baseline
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        # Call approach directly - it will handle alignment and approach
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
