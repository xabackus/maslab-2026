"""Fast Autonomous Sequence - Full cycle with continuous frame display"""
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


class AutonomousRunner:
    """Fast autonomous sequence runner with continuous frame display."""
    
    def __init__(self):
        self.cam = RealSenseCamera()
        self.yolo = YOLODetector()
        self.hsv = BlueBoundaryDetector()
        self.motor = Motor()
        self.claw = Claw()
        self.status = ""
        self.abort = False
        self.can_color = None
        self.display_window = 'Autonomous'
        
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
    
    def _display_frame(self, img, dets, blues, phase_name, highlight_can=None, highlight_zone=None):
        """Display frame with current phase status - always visible."""
        if img is None:
            return
        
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
        cv2.putText(disp, self.status, (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Info overlay
        cv2.rectangle(disp, (0, 400), (640, 480), (30, 30, 30), -1)
        cans_count = len([d for d in dets if d.is_can])
        zones_count = len([d for d in dets if d.is_zone])
        blues_count = len(blues)
        cv2.putText(disp, f"Cans: {cans_count} | Zones: {zones_count} | Blue: {blues_count}", 
                   (10, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if self.can_color:
            cv2.putText(disp, f"Holding: {self.can_color}", (10, 450), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        cv2.imshow(self.display_window, disp)
        cv2.waitKey(1)  # Update display immediately
    
    def _continuous_search(self):
        """Fast continuous search - moves forward while detecting cans."""
        self.log("SEARCHING - Moving forward while detecting...")
        
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        import math
        from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
        search_speed = 40
        max_search_distance_inches = 60
        max_search_counts = max_search_distance_inches * COUNTS_PER_INCH
        
        can_found = None
        consecutive_detections = 0
        required_consecutive = 2
        
        loop_count = 0
        while True:
            if self.abort:
                self.motor.stop()
                return None
            
            loop_count += 1
            
            # Get frame and process (while moving!)
            img, dets, blues = self.frame()
            
            # Always display frame
            self._display_frame(img, dets or [], blues, "SEARCHING", None, None)
            
            # Check encoder distance
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2
            distance_moved = avg_counts / COUNTS_PER_INCH
            
            if avg_counts >= max_search_counts:
                self.motor.stop()
                self.log("Max search distance reached")
                return None
            
            # Check blue boundaries
            if blues:
                safe, nearest_blue_dist = self.blue_safe(blues)
                if not safe:
                    self.motor.stop()
                    nearest_blue_cm = nearest_blue_dist * 100
                    self.log(f"Blue boundary at {nearest_blue_cm:.0f}cm - avoiding")
                    time.sleep(0.1)
                    try:
                        self.motor.move(-6)
                        time.sleep(0.1)
                        self.motor.turn(90)
                        time.sleep(0.1)
                        self.motor._raven.set_motor_encoder(self.motor._L, 0)
                        self.motor._raven.set_motor_encoder(self.motor._R, 0)
                    except Exception as e:
                        self.log(f"Avoidance error: {e}")
                    continue
            
            # Look for cans
            if img is not None and dets:
                t = get_best_can(dets)
                
                if t and t.confidence >= MIN_CONFIDENCE and not blue_blocks_path(blues, t):
                    consecutive_detections += 1
                    
                    if consecutive_detections >= required_consecutive:
                        can_found = t
                        self.motor.stop()
                        self.log(f"LOCKED ON: {t.class_name}!")
                        break
                else:
                    consecutive_detections = 0
            else:
                consecutive_detections = 0
            
            # Continue moving
            _, _, _ = self.motor.drive_forward_continuous(search_speed, 0)
            time.sleep(0.02)  # Fast loop
        
        return can_found
    
    def _approach_can(self, can):
        """Fast approach to can with continuous frame display."""
        self.log(f"APPROACHING {can.class_name}...")
        
        from utils import get_bottom_midpoint_pixel
        
        original_can_color = can.class_name if can.is_can else None
        
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        STEERING_KP = 0.15
        MAX_STEERING = 10
        TARGET_DISTANCE_INCHES = 4
        DRIVE_SPEED = 20
        MIN_DRIVE_SPEED = 12
        offset_inches = 1.3
        DISTANCE_TOLERANCE_INCHES = 0.5
        MIN_ERROR_TO_MOVE = 0.3
        
        last_distance = None
        last_steering = 0
        last_x_offset = 0
        last_encoder_diff = 0
        
        while True:
            if self.abort:
                self.motor.stop()
                return False
            
            img, dets, blues = self.frame()
            
            # Always display frame
            current_can = None
            if img and dets:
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
            
            self._display_frame(img, dets or [], blues, "APPROACHING", current_can, None)
            
            if current_can is None:
                if last_distance is not None and last_distance <= 12.0:
                    remaining = last_distance - TARGET_DISTANCE_INCHES
                    if remaining > 0:
                        self.log(f"Blind finish: {remaining:.1f}in remaining")
                        self.motor.stop()
                        time.sleep(0.1)
                        # Simple blind finish - just move forward
                        try:
                            self.motor.move(remaining)
                            self.log("Blind finish complete")
                            return True
                        except Exception as e:
                            self.log(f"Blind finish error: {e}")
                            return False
                self.log("Lost can during approach")
                self.motor.stop()
                return False
            
            bottom_px, bottom_py = get_bottom_midpoint_pixel(current_can)
            depth_m = self.cam.get_depth(bottom_px, bottom_py)
            
            if depth_m <= 0:
                time.sleep(0.03)
                continue
            
            horiz_cm = get_horizontal_distance(depth_m * 100)
            horiz_in = horiz_cm / 2.54
            robot_front_distance_inches = horiz_in - offset_inches
            
            error = robot_front_distance_inches - TARGET_DISTANCE_INCHES
            abs_error = abs(error)
            
            x_offset = current_can.center[0] - FRAME_WIDTH // 2
            last_was_centered = abs(x_offset) < CENTER_TOLERANCE_PX
            
            # Stopping conditions
            if abs_error <= DISTANCE_TOLERANCE_INCHES or (abs_error <= 0.7 and last_was_centered) or error <= 0:
                self.motor.stop()
                self.log(f"Approach complete: {robot_front_distance_inches:.1f}in")
                return True
            
            if abs_error < MIN_ERROR_TO_MOVE:
                self.motor.stop()
                time.sleep(0.05)
                continue
            
            # Calculate speed
            if abs_error < 1.0:
                base_speed = max(8, min(DRIVE_SPEED, error * 1.5))
            else:
                base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error * 2))
            
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
            
            last_distance = robot_front_distance_inches
            last_steering = steering
            last_x_offset = x_offset
            
            left_speed, right_speed, encoder_diff = self.motor.drive_forward_continuous(base_speed, steering)
            last_encoder_diff = encoder_diff
            
            time.sleep(0.03)  # Fast loop
    
    def _grab_can(self):
        """Fast grab sequence with frame display."""
        self.log("GRABBING...")
        
        img, dets, _ = self.frame()
        self._display_frame(img, dets or [], [], "GRABBING", None, None)
        
        t = get_best_can(dets)
        if not t:
            self.log("No can to grab")
            return False
        
        ready, reason = is_ready_to_measure(t)
        if not ready:
            self.log(f"Not ready: {reason}")
            return False
        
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
        move = h_in - CLAW_REACH_INCHES
        
        if move > 1:
            self.motor.move(move)
            time.sleep(0.2)
        
        self.motor.stop()
        time.sleep(0.1)
        self.claw.open()
        time.sleep(0.3)
        self.claw.close()
        time.sleep(0.3)
        self.can_color = t.class_name.replace('_can', '')
        self.log(f"Grabbed {self.can_color}!")
        return True
    
    def _find_zone(self):
        """Fast zone search with frame display."""
        self.log(f"FINDING ZONE ({self.can_color})...")
        
        color = self.can_color or 'green'
        
        # Turn around first
        self.motor.stop()
        time.sleep(0.2)
        self.motor.turn(180)
        time.sleep(0.2)
        
        # Search for zone
        for search_iter in range(12):
            if self.abort:
                return None
            
            img, dets, _ = self.frame()
            self._display_frame(img, dets or [], [], "FINDING ZONE", None, None)
            
            if img is None:
                time.sleep(0.05)
                continue
            
            zones = [d for d in dets if d.is_zone and color in d.class_name and d.depth_m > 0]
            if zones:
                zone = zones[0]
                h_in = get_horizontal_distance(zone.depth_m * 100) / 2.54
                self.log(f"Found {zone.class_name} at {h_in:.1f}in")
                return zone
            
            if search_iter < 11:
                self.motor.stop()
                time.sleep(0.05)
                self.motor.turn(30)
                time.sleep(0.1)
        
        self.log("Zone not found")
        return None
    
    def _approach_zone(self, zone):
        """Fast approach to zone with frame display."""
        self.log(f"APPROACHING ZONE...")
        
        STEERING_KP = 0.15
        MAX_STEERING = 10
        TARGET_DISTANCE_INCHES = 6
        DRIVE_SPEED = 20
        MIN_DRIVE_SPEED = 12
        offset_inches = 1.3
        
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        original_zone_color = zone.class_name if zone.is_zone else None
        
        while True:
            if self.abort:
                self.motor.stop()
                return False
            
            img, dets, _ = self.frame()
            
            # Find zone
            current_zone = None
            if dets:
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
            
            if current_zone is None:
                self.log("Lost zone")
                self.motor.stop()
                return False
            
            if current_zone.depth_m <= 0:
                time.sleep(0.03)
                continue
            
            horiz_cm = get_horizontal_distance(current_zone.depth_m * 100)
            horiz_in = horiz_cm / 2.54
            robot_front_distance_inches = horiz_in - offset_inches
            
            error = robot_front_distance_inches - TARGET_DISTANCE_INCHES
            
            if error <= 0.5:
                self.motor.stop()
                self.log(f"Zone approach complete: {robot_front_distance_inches:.1f}in")
                return True
            
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error * 2))
            x_offset = current_zone.center[0] - FRAME_WIDTH // 2
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
            
            self.motor.drive_forward_continuous(base_speed, steering)
            time.sleep(0.03)
    
    def _release_can(self):
        """Release can and back up."""
        self.log("RELEASING...")
        
        img, dets, _ = self.frame()
        self._display_frame(img, dets or [], [], "RELEASING", None, None)
        
        self.motor.stop()
        time.sleep(0.1)
        self.claw.open()
        time.sleep(0.3)
        self.motor.move(-6)
        time.sleep(0.2)
        self.can_color = None
        self.log("Released!")
        return True
    
    def run_full_cycle(self):
        """Run complete autonomous cycle: Search → Approach → Grab → Find Zone → Approach Zone → Release"""
        print("\n" + "="*50)
        print("AUTONOMOUS FULL CYCLE")
        print("="*50 + "\n")
        
        self.abort = False
        self.can_color = None
        
        # Initialize camera
        print("Initializing camera...")
        self.cam.start()
        for _ in range(5):
            img, _ = self.cam.get_frames()
            if img is not None:
                break
            time.sleep(0.1)
        
        cv2.namedWindow(self.display_window)
        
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
        finally:
            self.motor.stop()
            self.cam.stop()
            cv2.destroyAllWindows()
    
    def run_continuous_display(self):
        """Run with continuous frame display - shows live feed even when not in a phase."""
        print("\n" + "="*50)
        print("AUTONOMOUS RUNNER - Continuous Display")
        print("Press 'q' to quit, ESC to abort current phase")
        print("="*50 + "\n")
        
        self.cam.start()
        for _ in range(5):
            img, _ = self.cam.get_frames()
            if img is not None:
                break
            time.sleep(0.1)
        
        cv2.namedWindow(self.display_window)
        
        # Display loop runs in background
        import threading
        
        def display_loop():
            while not self.abort:
                img, dets, blues = self.frame()
                if img is not None:
                    self._display_frame(img, dets or [], blues, "READY", None, None)
                time.sleep(0.033)  # ~30fps display
        
        display_thread = threading.Thread(target=display_loop, daemon=True)
        display_thread.start()
        
        try:
            # Run full cycle
            success = self.run_full_cycle()
            
            # Keep displaying for a bit after completion
            for _ in range(30):
                img, dets, blues = self.frame()
                if img is not None:
                    self._display_frame(img, dets or [], blues, "COMPLETE" if success else "FAILED", None, None)
                time.sleep(0.1)
            
            return success
            
        except KeyboardInterrupt:
            self.abort = True
            self.log("Interrupted")
            return False
        finally:
            self.abort = True
            self.motor.stop()
            self.cam.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    runner = AutonomousRunner()
    runner.run_continuous_display()

