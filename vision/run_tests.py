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

    def _display_search_frame(self, img, dets, blues, turn_count, total_turned):
        """Display frame during search with search status."""
        if img is None:
            return
        
        # Draw detections
        disp = self.yolo.draw(img.copy())
        disp = self.hsv.draw(disp)
        
        # Add search status overlay
        cv2.rectangle(disp, (0, 0), (640, 60), (40, 40, 40), -1)
        cv2.putText(disp, f"SEARCHING - Turn {turn_count} ({total_turned:.0f}deg)", (10, 25), 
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

    def align_straight_line(self, target_detection=None, max_attempts=10, threshold_px=5):
        """Align robot perfectly straight towards can (straight line alignment).
        
        Ensures the can is directly in the middle of the robot's path.
        Uses aggressive KP-based turning to center the can.
        
        Args:
            target_detection: Optional Detection object to align to. If None, finds best can.
            max_attempts: Maximum alignment attempts
            threshold_px: Pixel threshold for considering aligned (default: 5px)
        
        Returns:
            bool: True if aligned successfully, False otherwise
        """
        self.log("Straight line alignment: centering can...")
        
        for attempt in range(max_attempts):
            # Get fresh frame BEFORE checking position
            img, dets, _ = self.frame()
            if img is None:
                time.sleep(0.1)
                continue
            
            if dets is None:
                dets = []
            
            # Find target can - always get fresh detection
            can = target_detection if target_detection else get_best_can(dets)
            if not can:
                self.log("No can found for alignment")
                return False
            
            # Calculate offset from center
            x_offset = can.center[0] - FRAME_WIDTH // 2
            
            # Check if aligned (within threshold)
            if abs(x_offset) <= threshold_px:
                self.log(f"Aligned! Can offset: {x_offset:.0f}px")
                return True
            
            # Calculate turn angle - use MUCH more aggressive KP for better centering
            # Convert pixel offset to turn angle
            # Camera FOV ~60 degrees, 640px width
            # More aggressive: use higher multiplier for faster convergence
            pixel_to_angle_ratio = 60.0 / FRAME_WIDTH  # ~0.094 degrees per pixel
            
            # MUCH more aggressive KP: larger offset = VERY large turn
            # Increased multipliers significantly to ensure large turns
            if abs(x_offset) > 50:
                # Far off center - use VERY large turn
                turn_kp = 4.0  # Much more aggressive - 4x multiplier
            elif abs(x_offset) > 30:
                # Medium-large offset - large turn
                turn_kp = 3.0  # Increased from 1.5
            elif abs(x_offset) > 20:
                # Medium offset - moderate-large turn
                turn_kp = 2.5  # Increased from 1.2
            else:
                # Close to center - still use significant turn
                turn_kp = 2.0  # Increased from 0.8
            
            turn_angle = x_offset * pixel_to_angle_ratio * turn_kp
            # Increased limit significantly to allow much larger turns
            turn_angle = max(-45, min(45, turn_angle))  # Limit to ±45 degrees per adjustment
            
            self.log(f"Align attempt {attempt+1}: {turn_angle:.1f}deg (offset: {x_offset:.0f}px, KP: {turn_kp:.1f})")
            
            # Perform the turn
            self.motor.turn(turn_angle)
            
            # Wait for turn to complete AND settle
            time.sleep(0.5)  # Increased wait time for better settling
            
            # Get fresh frame AFTER turn to check new position
            # Always get fresh detection, don't reuse target_detection
            img, dets, _ = self.frame()
            if img is not None and dets:
                # Always get fresh can detection after turn
                can_after = get_best_can(dets)
                if can_after:
                    new_offset = can_after.center[0] - FRAME_WIDTH // 2
                    improvement = abs(x_offset) - abs(new_offset)
                    self.log(f"After turn: new offset {new_offset:.0f}px (improved by {improvement:.0f}px)")
                    
                    # If we're getting worse or not improving, try larger turn next time
                    if improvement < 5 and abs(new_offset) > threshold_px:
                        self.log(f"Limited improvement, will use larger turn next attempt")
        
        self.log("Alignment incomplete after max attempts")
        return False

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

    # Level 2: Integration
    def t5(self):
        print("\n=== [5] Approach Can ===")
        self.abort = False
        # Get fresh frame
        print("Getting initial frame...")
        img, dets, blues = self.frame()
        if img is None:
            self.log("No frame"); return False
        t = get_best_can(dets)
        if not t: self.log("No can"); return False
        if blue_blocks_path(blues, t): self.log("Blue blocks path"); return False
        
        # Initial alignment: ensure robot is straight towards can before starting approach
        self.log("Initial alignment: ensuring straight line to can...")
        self.align_straight_line(t, max_attempts=8, threshold_px=8)
        
        if t.bbox[3] > MAX_CAN_HEIGHT_PX:
            self.log("Too close, backing up with alignment...")
            # Align before backing up
            self.align_straight_line(t, max_attempts=5, threshold_px=10)
            self.motor.move(-6)
            # Re-align after backing up
            time.sleep(0.2)
            img, dets, _ = self.frame()
            if img is not None and dets:
                t = get_best_can(dets)
                if t:
                    self.align_straight_line(t, max_attempts=5, threshold_px=10)
        
        # Use two-phase approach: visual servoing + blind finish
        # Phase 1: Continuously drive forward while correcting heading (visual + encoder)
        # Phase 2: If can disappears, finish using encoder-based movement
        # Increased close threshold to allow more distance
        success, final_dist, msg = approach_can_iterative(
            t, self.cam, self.motor, self.frame, close_threshold_inches=8.0
        )
        self.log(msg)
        if success:
            self.log(f"Approach complete - final distance: {final_dist:.1f}in")
            
            # Final alignment: ensure robot is perfectly straight towards can
            # Use aggressive straight-line alignment to center the can
            img, dets, _ = self.frame()
            if img is not None and dets:
                can = get_best_can(dets)
                if can:
                    self.align_straight_line(can, max_attempts=10, threshold_px=5)
            
            # Add forward movement to help can fall into claw
            time.sleep(0.2)  # Brief pause after alignment
            self.log(f"Moving forward 4.5in (to help can fall in)...")
            self.motor.move(4.5)
            self.log(f"Forward movement complete")
        return success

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
        
        # Phase 1: Fast initial forward movement
        self.log("Phase 1: Fast initial forward movement...")
        self.motor.stop()
        time.sleep(0.2)
        
        # Move forward quickly - longer distance to cover ground fast
        self.log("Moving forward quickly (24 inches)...")
        self.motor.move(24)  # Longer initial movement
        self.motor.stop()
        time.sleep(0.3)
        
        # Phase 2: Stop and search around environment
        self.log("Phase 2: Stopping and searching around environment...")
        self.motor.stop()
        time.sleep(0.2)
        
        # Check for cans immediately after fast movement
        img, dets, blues = self.frame()
        if img is not None:
            self._display_search_frame(img, dets or [], blues, 0, 0)
            if dets:
                t = get_best_can(dets)
                if t and t.confidence >= MIN_CONFIDENCE:
                    self.log(f"Found {t.class_name} after fast movement!")
                    self._show_can_found(img, dets, t)
                    time.sleep(2.0)
                    self.log("Approaching can...")
                    return self.t5()
        
        # Search around: turn and look in different directions
        self.log("Searching around: turning to scan environment...")
        turn_angle = 90
        turn_direction = 1
        search_turns = 0
        max_search_turns = 8
        
        while search_turns < max_search_turns:
            if self.abort:
                return False
            
            # Perform sharp turn to look around
            current_turn = turn_angle * turn_direction
            self.log(f"Search turn {search_turns+1}: {current_turn}deg")
            self.motor.turn(current_turn)
            time.sleep(0.5)  # Wait for turn to settle
            
            # Check for cans after turn
            img, dets, blues = self.frame()
            if img is not None:
                self._display_search_frame(img, dets or [], blues, search_turns+1, abs(current_turn) * (search_turns+1))
                
                if dets:
                    t = get_best_can(dets)
                    if t and t.confidence >= MIN_CONFIDENCE:
                        self.log(f"Found {t.class_name} during search!")
                        self._show_can_found(img, dets, t)
                        time.sleep(2.0)
                        self.log("Approaching can...")
                        return self.t5()
            
            # Alternate direction
            turn_direction *= -1
            search_turns += 1
        
        # Phase 3: Continue forward while checking frames until can detected
        self.log("Phase 3: Continuing forward while monitoring frames...")
        self.motor.stop()
        time.sleep(0.2)
        
        # Reset to forward direction
        if search_turns > 0:
            # Turn back to roughly forward
            self.motor.turn(-turn_angle * turn_direction)
            time.sleep(0.3)
        
        # Continuous forward movement with frame checking
        forward_distance_per_check = 6  # Move 6 inches at a time
        max_forward_checks = 20  # Maximum forward movement attempts
        check_count = 0
        
        while check_count < max_forward_checks:
            if self.abort:
                return False
            
            # Check blue safety before moving
            img, dets, blues = self.frame()
            if img is not None:
                safe, _ = self.blue_safe(blues)
                if not safe:
                    self.log("Blue boundary detected, avoiding...")
                    self.motor.stop()
                    time.sleep(0.2)
                    self.motor.move(-6)
                    time.sleep(0.2)
                    self.motor.turn(90)
                    continue
                
                # Display frame during forward movement
                self._display_search_frame(img, dets or [], blues, check_count, 0)
                
                # Check for cans BEFORE moving
                if dets:
                    t = get_best_can(dets)
                    if t and t.confidence >= MIN_CONFIDENCE:
                        self.log(f"Found {t.class_name} during forward movement!")
                        self.motor.stop()  # Stop immediately
                        self._show_can_found(img, dets, t)
                        time.sleep(2.0)
                        self.log("Approaching can...")
                        return self.t5()
            
            # Move forward a short distance
            self.log(f"Moving forward {forward_distance_per_check}in (check {check_count+1}/{max_forward_checks})...")
            self.motor.move(forward_distance_per_check)
            self.motor.stop()
            time.sleep(0.2)
            
            # Check for cans AFTER moving
            img, dets, blues = self.frame()
            if img is not None:
                self._display_search_frame(img, dets or [], blues, check_count+1, 0)
                
                if dets:
                    t = get_best_can(dets)
                    if t and t.confidence >= MIN_CONFIDENCE:
                        self.log(f"Found {t.class_name} after forward movement!")
                        self._show_can_found(img, dets, t)
                        time.sleep(2.0)
                        self.log("Approaching can...")
                        return self.t5()
            
            check_count += 1
        
        self.log("Search complete - no can found")
        return False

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
        print("\n=== [A] Turn Around to Zone ===")
        """Turn around 180 degrees to face zone direction (assumes can is already grabbed)."""
        self.abort = False
        # Ensure motors are stopped and power supply has recovered (especially after grab)
        self.motor.stop()
        time.sleep(0.3)  # Recovery delay - critical if called after t7 (grab)
        
        self.log("Turning around 180 degrees to face zone...")
        # Turn 180 degrees to face opposite direction (towards zone)
        actual_turn = self.motor.turn(180)
        self.log(f"Turned {actual_turn:.1f}deg")
        
        # Verify we can see a zone after turning
        time.sleep(0.3)  # Let things settle
        img, dets, _ = self.frame()
        if img is not None and dets:
            color = self.can_color or 'green'
            zones = [d for d in dets if d.is_zone and color in d.class_name and d.depth_m > 0]
            if zones:
                self.log(f"Zone visible: {zones[0].class_name}")
                return True
            else:
                self.log("Zone not visible after turn, but turn complete")
                return True  # Still return True since turn completed
        return True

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
                for i, txt in enumerate(["[1]Open [2]Close","[3]Fwd [B]Back [4]Turn","[5]Approach","[6]Blue [7]Grab","[8]Search [9]Zone","[A]Turn Around","[0] FULL CYCLE"]):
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
                elif k == ord('0'): self.t0()
                elif k == ord('s'): cv2.imwrite(f'snap_{int(time.time())}.png', disp)
        finally:
            self.motor.stop(); self.cam.stop(); cv2.destroyAllWindows()

if __name__ == "__main__":
    TestRunner().run()
