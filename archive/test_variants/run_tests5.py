"""Test Runner. Keys: 1-9,0 for tests, a=turn around, b=backward, q=quit, ESC=abort, s=save"""
import cv2
import time
import numpy as np
from config import (FRAME_WIDTH, FRAME_HEIGHT, MIN_CONFIDENCE,
                    MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX,
                    BLUE_SAFETY_DISTANCE_M, CLAW_REACH_INCHES, MOVE_MAX_SPEED,
                    STEERING_KP, MAX_STEERING, DRIVE_SPEED, MIN_DRIVE_SPEED,
                    APPROACH_CAN_DISTANCE_INCHES, CAMERA_TO_FRONT_OFFSET_INCHES,
                    FAST_START_INCHES, MAX_CANS_TO_COLLECT)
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

    def tL(self):
        """Lift claw up using CH5 stepper motor."""
        print("\n=== [L] Lift Up ===")
        self.motor.stop()
        time.sleep(0.2)
        if self.motor.lift_up():
            self.log("Lift UP complete")
        else:
            self.log("Already up")

    def tM(self):
        """Lower claw using CH5 stepper motor."""
        print("\n=== [M] Lift Down ===")
        self.motor.stop()
        time.sleep(0.2)
        if self.motor.lift_down():
            self.log("Lift DOWN complete")
        else:
            self.log("Already down")

    # Level 2: Integration
    def t5(self):
      """Approach can: visual servo to center it, then straight blind drive."""
      print("\n=== [5] Approach Can ===")
      self.abort = False

      # Constants
      BLIND_SPOT_DEPTH_CM = 35.0
      BLIND_DRIVE_CM = 19.0
      BLIND_DRIVE_INCHES = BLIND_DRIVE_CM / 2.54  # 7.48 inches

      STEERING_KP = 0.10
      MAX_STEERING = 8
      DRIVE_SPEED = 20
      MIN_DRIVE_SPEED = 12
      CENTER_TOLERANCE_PX = 30  # "Centered" if within ±30 pixels

      # Get initial detection
      img, dets, blues = self.frame()
      if img is None:
          self.log("No frame")
          return False

      t = get_best_can(dets)
      if not t:
          self.log("No can")
          return False
      
      # Check if blue blocks path (with 12 inch margin - robot needs to be fully over)
      # Add 12 inches (0.3048m) to target depth to allow crossing blue lines further away
      BLUE_CROSSING_MARGIN_M = 12.0 / 39.37  # 12 inches in meters
      blue_blocks = False
      if blues and t.depth_m > 0:
          for b in blues:
              if 0 < b.depth_m < (t.depth_m + BLUE_CROSSING_MARGIN_M):
                  blue_blocks = True
                  break
      
      if blue_blocks:
          self.log("Blue blocks path")
          return False

      original_can_color = t.class_name if t.is_can else None

      # Initialize motor (no encoder reset needed for visual servo)
      self.motor._init()

      self.log(f"Visual servo to center can, then blind drive {BLIND_DRIVE_CM:.0f}cm when depth <= {BLIND_SPOT_DEPTH_CM}cm...")

      # Phase 1: Visual servoing - goal is to CENTER the can
      while True:
          if self.abort:
              self.motor.stop()
              return False

          img, dets, _ = self.frame()
          if img is None:
              self.motor.stop()
              self.log("Lost camera feed")
              return False

          # Find can (prefer same color)
          can = None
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
              # Lost sight unexpectedly - do blind drive anyway
              self.log(f"Lost can, blind driving {BLIND_DRIVE_INCHES:.2f} inches...")
              self.motor.stop()
              time.sleep(0.1)
              self._do_blind_drive(BLIND_DRIVE_INCHES)
              return True

          # Get raw depth
          depth_m = can.depth_m
          if depth_m <= 0:
              time.sleep(0.05)
              continue

          depth_cm = depth_m * 100

          # How centered is the can?
          x_offset = can.center[0] - FRAME_WIDTH // 2
          is_centered = abs(x_offset) < CENTER_TOLERANCE_PX

          # Check if we've hit the blind spot threshold
          if depth_cm <= BLIND_SPOT_DEPTH_CM:
              self.motor.stop()
              if is_centered:
                  self.log(f"Depth {depth_cm:.1f}cm, can CENTERED (offset {x_offset:+d}px) - blind drive...")
              else:
                  self.log(f"Depth {depth_cm:.1f}cm, can NOT centered (offset {x_offset:+d}px) - blind drive anyway...")
              time.sleep(0.1)
              self._do_blind_drive(BLIND_DRIVE_INCHES)
              return True

          # Steering to center the can
          steering = -x_offset * STEERING_KP
          steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

          # Speed: slow down as we get close
          distance_to_blind_spot = depth_cm - BLIND_SPOT_DEPTH_CM
          base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, distance_to_blind_spot * 0.5))

          # Motor speeds - visual steering only, no encoder correction
          left_speed = base_speed - steering
          right_speed = base_speed + steering

          left_speed = max(0, min(100, left_speed))
          right_speed = max(0, min(100, right_speed))

          self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
          self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

          centered_str = "CENTERED" if is_centered else f"off {x_offset:+d}px"
          self.log(f"Depth: {depth_cm:.1f}cm | {centered_str} | L:{left_speed:.0f} R:{right_speed:.0f}")

          time.sleep(0.05)
        
    def _do_blind_drive(self, distance_inches):
      """Drive straight forward using encoders. Can should already be centered."""
      import math
      from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV, HEADING_KP

      COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
      target_counts = distance_inches * COUNTS_PER_INCH

      # Reset encoders - start fresh for straight-line drive
      self.motor._raven.set_motor_encoder(self.motor._L, 0)
      self.motor._raven.set_motor_encoder(self.motor._R, 0)

      BLIND_SPEED = 15

      self.log(f"Blind drive: {distance_inches:.2f} inches straight")

      while True:
          left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
          right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
          avg_counts = (left_counts + right_counts) / 2

          if avg_counts >= target_counts:
              break

          # Encoder correction to drive STRAIGHT
          encoder_diff = right_counts - left_counts
          encoder_correction = encoder_diff * HEADING_KP
          encoder_correction = max(-5, min(5, encoder_correction))

          left_speed = BLIND_SPEED + encoder_correction
          right_speed = BLIND_SPEED - encoder_correction

          left_speed = max(0, min(100, left_speed))
          right_speed = max(0, min(100, right_speed))

          self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
          self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

          time.sleep(0.01)

      self.motor.stop()

      # Report
      final_left = abs(self.motor._raven.get_motor_encoder(self.motor._L))
      final_right = abs(self.motor._raven.get_motor_encoder(self.motor._R))
      actual_inches = ((final_left + final_right) / 2) / COUNTS_PER_INCH
      encoder_diff = abs(final_right - final_left)

      self.log(f"Blind drive complete: {actual_inches:.2f}in | drift: {encoder_diff:.0f} counts")

    def t6(self):
        """Search for blue line while moving forward, then approach edge using visual servoing, then travel 12 inches past it."""
        print("\n=== [6] Blue Line Edge Test ===")
        self.abort = False
        
        from utils import get_horizontal_distance
        
        # Initialize motors and reset encoders
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        # Search parameters (exactly like t8)
        import math
        from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
        search_speed = MOVE_MAX_SPEED  # Maximum speed for initial search
        max_search_distance_inches = 60  # Maximum distance to search before giving up
        max_search_counts = max_search_distance_inches * COUNTS_PER_INCH
        
        # Continuous search loop - move forward while detecting (exactly like t8)
        self.log("Starting continuous search - moving forward while detecting blue line...")
        blue_line_found = None
        consecutive_detections = 0
        required_consecutive = 2  # Need 2 consecutive detections to lock on (reduces false positives)
        
        loop_count = 0
        while True:
            if self.abort:
                self.motor.stop()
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
                self.log(f"Max search distance reached ({distance_moved:.1f}in) - no blue line found")
                return False
            
            # Check for blue boundaries (safety check - same as t8)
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
            
            # Look for blue line while moving (exactly like t8 looks for cans)
            if img is not None and blues:
                # Check if any blue has valid depth
                valid_blue = None
                for blue in blues:
                    if blue.depth_m > 0:
                        valid_blue = blue
                        break
                
                if valid_blue:
                    consecutive_detections += 1
                    
                    # Display search status
                    if loop_count % 10 == 0:  # Log every 10th frame
                        self.log(f"Searching... {distance_moved:.1f}in | Blue line detected ({consecutive_detections}/{required_consecutive})")
                    
                    # Lock on when we have consecutive detections
                    if consecutive_detections >= required_consecutive:
                        blue_line_found = valid_blue
                        self.motor.stop()  # Stop immediately when blue line is locked
                        self.log(f"🔒 LOCKED ON: Blue line at {distance_moved:.1f}in!")
                        break
                else:
                    consecutive_detections = 0  # Reset if no valid blue
            else:
                consecutive_detections = 0  # Reset if no detections
            
            # Continue moving forward while searching
            _, _, _ = self.motor.drive_forward_continuous(search_speed, 0)  # Straight line, encoder correction only
            time.sleep(0.02)  # Fast loop - 20ms (~50fps processing)
        
        # Blue line found! Transition to approach
        if blue_line_found is None:
            self.motor.stop()
            self.log("Search complete - no blue line found")
            return False
        
        # Navigation parameters (same as t5/t10)
        STEERING_KP = 0.10
        MAX_STEERING = 8
        DRIVE_SPEED = 20
        MIN_DRIVE_SPEED = 12
        CENTER_TOLERANCE_PX = 30  # "Centered" if within ±30 pixels
        TARGET_DISTANCE_INCHES = 0.0  # Stop at blue line edge (robot front at blue line)
        offset_inches = CAMERA_TO_FRONT_OFFSET_INCHES
        
        DISTANCE_PAST_BLUE_INCHES = 12.0  # Travel 12 inches past edge
        
        # Reinitialize motor for visual servo (no encoder reset needed)
        self.motor._init()
        
        self.log(f"Visual servo to blue line edge, target distance: {TARGET_DISTANCE_INCHES}in...")
        
        # Phase 1: Visual servoing to blue line edge (exactly like t10 approaches zone)
        while True:
            if self.abort:
                self.motor.stop()
                return False
            
            img, _, blues = self.frame()
            if img is None:
                self.motor.stop()
                self.log("Lost camera feed")
                return False
            
            # Find closest blue pixel (smallest depth = closest to robot)
            closest_blue = None
            closest_depth_m = float('inf')
            
            if blues:
                for blue in blues:
                    if blue.depth_m > 0 and blue.depth_m < closest_depth_m:
                        closest_depth_m = blue.depth_m
                        closest_blue = blue
            
            if closest_blue is None or closest_depth_m == float('inf'):
                # Lost sight of blue line - stop and record edge position
                self.motor.stop()
                self.log("Lost sight of blue line - recording edge position")
                break
            
            # Calculate horizontal distance to blue line (exactly like t10)
            depth_m = closest_depth_m
            horiz_cm = get_horizontal_distance(depth_m * 100)
            horiz_in = horiz_cm / 2.54
            robot_front_distance_inches = horiz_in - offset_inches
            
            # Check if we've reached or crossed the blue line edge
            # Stop when robot front is at or past blue line (distance <= 0)
            if robot_front_distance_inches <= 0:
                self.motor.stop()
                self.log(f"✅ Reached blue line edge! Robot front at {robot_front_distance_inches:.1f}in (crossed blue line)")
                break
            
            # Also stop if very close (within 0.2 inches) to avoid overshoot
            if robot_front_distance_inches <= 0.2:
                self.motor.stop()
                self.log(f"✅ Crossed blue line! Distance: {robot_front_distance_inches:.1f}in (target: {TARGET_DISTANCE_INCHES}in)")
                break
            
            # Calculate error for speed control
            error = robot_front_distance_inches - TARGET_DISTANCE_INCHES
            abs_error = abs(error)
            
            # How centered is the blue line?
            x_offset = closest_blue.center[0] - FRAME_WIDTH // 2
            is_centered = abs(x_offset) < CENTER_TOLERANCE_PX
            
            # Steering to center the blue line
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
            
            # Speed: slow down as we get close (based on error to target)
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, abs_error * 2))
            
            # Motor speeds - visual steering only (like t5/t10)
            left_speed = base_speed - steering
            right_speed = base_speed + steering
            
            left_speed = max(0, min(100, left_speed))
            right_speed = max(0, min(100, right_speed))
            
            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)
            
            centered_str = "CENTERED" if is_centered else f"off {x_offset:+d}px"
            self.log(f"Blue dist: {robot_front_distance_inches:.1f}in (target: {TARGET_DISTANCE_INCHES}in) | {centered_str} | L:{left_speed:.0f} R:{right_speed:.0f}")
            
            time.sleep(0.05)
        
        # Phase 2: Drive 12 inches past blue line edge using encoders (like _do_blind_drive)
        self.log(f"Driving {DISTANCE_PAST_BLUE_INCHES:.1f} inches past blue line edge...")
        
        import math
        from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV, HEADING_KP
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
        target_counts = DISTANCE_PAST_BLUE_INCHES * COUNTS_PER_INCH
        
        # Reset encoders for straight-line drive past edge
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        BLIND_SPEED = 15
        
        while True:
            if self.abort:
                self.motor.stop()
                return False
            
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2
            
            if avg_counts >= target_counts:
                break
            
            # Encoder correction to drive STRAIGHT (like _do_blind_drive)
            encoder_diff = right_counts - left_counts
            encoder_correction = encoder_diff * HEADING_KP
            encoder_correction = max(-5, min(5, encoder_correction))
            
            left_speed = BLIND_SPEED + encoder_correction
            right_speed = BLIND_SPEED - encoder_correction
            
            left_speed = max(0, min(100, left_speed))
            right_speed = max(0, min(100, right_speed))
            
            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)
            
            time.sleep(0.01)
        
        self.motor.stop()
        
        # Report final position
        final_left = abs(self.motor._raven.get_motor_encoder(self.motor._L))
        final_right = abs(self.motor._raven.get_motor_encoder(self.motor._R))
        actual_inches = ((final_left + final_right) / 2) / COUNTS_PER_INCH
        
        self.log(f"✅ Stopped {actual_inches:.1f}in past blue line edge")
        return True

    def t7(self):
      """Grab - assumes can is already positioned at claw (after t5)."""
      print("\n=== [7] Grab Sequence ===")
      # Stop motors before claw operation
      self.motor.stop()
      time.sleep(0.5)  # Extended delay for voltage stabilization before claw

      # Just grab - t5() already positioned the can
      self.claw.open()
      time.sleep(0.5)
      self.claw.close()
      time.sleep(0.5)

      # Try to detect what color we grabbed (might not work if too close)
      _, dets, _ = self.frame()
      t = get_best_can(dets)
      if t:
          self.can_color = t.class_name.replace('_can', '')
          self.log(f"Grabbed {self.can_color}!")
      elif self.can_color:
          # Already have color from t8() detection
          self.log(f"Grabbed {self.can_color}! (color from earlier detection)")
      else:
          self.can_color = 'unknown'
          self.log("Grabbed (color unknown - too close to detect)")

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
        search_speed = MOVE_MAX_SPEED  # Maximum speed for initial search
        max_search_distance_inches = 70 # Maximum distance to search before giving up (reduced by 4 inches)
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
            
            # Check encoder distance (for logging and max distance check AFTER can detection)
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2
            distance_moved = avg_counts / COUNTS_PER_INCH
            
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
            
            # Look for cans while moving (exactly like old working version)
            if img is not None and dets:
                t = get_best_can(dets)
                
                if t and t.confidence >= MIN_CONFIDENCE:
                    # Check if blue blocks path to can (with 12 inch margin - robot needs to be fully over)
                    # Add 12 inches (0.3048m) to target depth to allow crossing blue lines further away
                    BLUE_CROSSING_MARGIN_M = 12.0 / 39.37  # 12 inches in meters
                    blue_blocks = False
                    if blues and t.depth_m > 0:
                        for b in blues:
                            if 0 < b.depth_m < (t.depth_m + BLUE_CROSSING_MARGIN_M):
                                blue_blocks = True
                                break
                    
                    if not blue_blocks:
                        consecutive_detections += 1
                        
                        # Display search status
                        if loop_count % 10 == 0:  # Log every 10th frame
                            self.log(f"Searching... {distance_moved:.1f}in | Can detected: {t.class_name} ({consecutive_detections}/{required_consecutive})")
                        
                        # Lock on when we have consecutive detections
                        if consecutive_detections >= required_consecutive:
                            can_found = t
                            self.can_color = t.class_name.replace('_can', '')
                            self.motor.stop()  # Stop immediately when can is locked
                            self.log(f"🔒 LOCKED ON: {t.class_name} at {distance_moved:.1f}in!")
                            break
                    else:
                        consecutive_detections = 0  # Reset if blue blocks path
                else:
                    consecutive_detections = 0  # Reset if no good can
            else:
                consecutive_detections = 0  # Reset if no detections
            
            # Check max distance AFTER can detection (only stop if no can locked on)
            # This allows robot to lock onto can even if close to max distance
            SAFETY_BUFFER_INCHES = 2.0
            safety_buffer_counts = SAFETY_BUFFER_INCHES * COUNTS_PER_INCH
            
            # Only check max distance if we haven't locked onto a can yet
            if can_found is None:
                if avg_counts >= (max_search_counts - safety_buffer_counts):
                    self.motor.stop()
                    self.log(f"Max search distance reached ({distance_moved:.1f}in) - no can found")
                    cv2.setMouseCallback('Tests', lambda *args: None)  # Clear callback
                    return False
            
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
        approach_success = self.t5()

        if not approach_success:
            self.log("Approach failed - stopping sequence")
            return False

        # GRAB the can (claw already open by default)
        self.log("Grabbing can...")
        self.motor.stop()
        time.sleep(0.5)  # Extended delay for voltage stabilization before claw
        self.claw.close()
        time.sleep(0.8)  # Extended recovery delay after claw operation
        self.log(f"Grabbed {self.can_color} can!")

        # Force motor reinitialization after claw operation (voltage recovery)
        self.log("Reinitializing motors after claw operation...")
        self.motor._raven = None  # Force reinit
        time.sleep(0.3)

        # After successfully grabbing can, navigate to zone (t10)
        self.log("Transitioning to zone navigation...")
        zone_success = self.t10()

        return zone_success

    def t9(self):
        """Zone Navigation: 180 turn + path finding to nearest same-color zone."""
        print("\n=== [9] Zone Navigation ===")
        self.abort = False
        
        # Get can color from t8 (stored when can was found)
        color = self.can_color
        if not color:
            self.log("No can color stored (run t8 first to detect can)")
            return False
        
        color = color.replace('_can', '') if '_can' in color else color
        zone_name = f"{color}_zone"
        
        self.log(f"Navigating to {zone_name} (can color: {color})")
        
        # Phase 1: Ensure motors stopped and recovery delay (especially after grab)
        self.motor.stop()
        time.sleep(0.3)  # Recovery delay - critical if called after t7 (grab)
        
        # Phase 2: Turn 180 degrees to face zone direction
        self.log(f"Turning 180 degrees to face zone direction...")
        try:
            actual_turn = self.motor.turn(180)
            self.log(f"Turned {actual_turn:.1f}deg")
        except Exception as e:
            self.log(f"Turn error: {e}")
            return False
        
        # Let things settle after turn
        time.sleep(0.3)
        
        # Phase 3: Search for zone (scan FOV)
        self.log(f"Searching for {zone_name}...")
        zone_found = None
        
        for search_iter in range(12):
            if self.abort:
                return False
            
            img, dets, blues = self.frame()
            if img is None:
                time.sleep(0.1)
                continue
            
            # Look for matching zone
            zones = [d for d in dets if d.is_zone and color in d.class_name and d.depth_m > 0]
            if zones:
                # Find nearest zone (smallest depth)
                zone_found = min(zones, key=lambda z: z.depth_m)
                zone_h_in = get_horizontal_distance(zone_found.depth_m * 100) / 2.54
                self.log(f"Found {zone_found.class_name} at {zone_h_in:.1f}in")
                break
            
            # Turn 30 degrees to search
            if search_iter < 11:  # Don't turn on last iteration
                self.motor.stop()
                time.sleep(0.1)
                try:
                    self.motor.turn(30)
                    time.sleep(0.3)
                except Exception as e:
                    self.log(f"Search turn error: {e}")
        
        if zone_found is None:
            self.log(f"Zone {zone_name} not found after search")
            return False
        
        # Visual feedback - highlight zone
        img, dets, blues = self.frame()
        if img is not None:
            disp = self.yolo.draw(img.copy())
            x, y, w, h = zone_found.bbox
            cv2.rectangle(disp, (x-5, y-5), (x+w+5, y+h+5), (0, 255, 0), 4)
            cv2.putText(disp, f"ZONE: {zone_found.class_name}", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(disp, f"Distance: {zone_h_in:.1f}in", (x, y+h+20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow('Tests', disp)
            cv2.waitKey(500)
        
        # Phase 4: Calculate horizontal distance to zone center
        x, y, w, h = zone_found.bbox
        zone_center_x = x + w // 2
        zone_center_y = y + h // 2
        
        # Get depth at zone center
        depth_m = self.cam.get_depth(zone_center_x, zone_center_y)
        if depth_m <= 0:
            # Use detection depth if available
            if hasattr(zone_found, 'depth_m') and zone_found.depth_m > 0:
                depth_m = zone_found.depth_m
            else:
                self.log("No valid depth at zone center")
                return False
        
        # Calculate horizontal distance to zone center
        horiz_cm = get_horizontal_distance(depth_m * 100)
        horiz_in = horiz_cm / 2.54
        offset_inches = CAMERA_TO_FRONT_OFFSET_INCHES
        robot_front_distance_inches = horiz_in - offset_inches
        
        self.log(f"Zone center at {robot_front_distance_inches:.1f}in from robot front")
        
        # Check if blue blocks path
        if blue_blocks_path(blues, zone_found):
            self.log("Blue boundary blocks path to zone")
            return False
        
        # Phase 5: Turn to face/center the zone
        self.log("Turning to face zone center...")
        original_zone_color = color
        CENTER_TOLERANCE_PX = 30  # Consider centered if within ±30 pixels
        
        # Turn until zone is centered
        for turn_iter in range(10):  # Max 10 small turns
            if self.abort:
                return False
            
            img, dets, blues = self.frame()
            if img is None:
                time.sleep(0.1)
                continue
            
            # Find zone
            zone = None
            for d in dets:
                if d.is_zone and original_zone_color in d.class_name and d.depth_m > 0:
                    zone = d
                    break
            
            if zone is None:
                # Try any zone
                for d in dets:
                    if d.is_zone and d.depth_m > 0:
                        zone = d
                        break
            
            if zone is None:
                self.log("Lost zone during centering, proceeding anyway...")
                break
            
            # Check if centered
            x_offset = zone.center[0] - FRAME_WIDTH // 2
            if abs(x_offset) < CENTER_TOLERANCE_PX:
                self.log(f"Zone centered (offset: {x_offset:+d}px)")
                break
            
            # Calculate turn angle (rough approximation: ~0.1 degrees per pixel at 640px width)
            # More conservative: smaller turns
            turn_angle = x_offset * 0.08  # ~0.08 deg per pixel
            turn_angle = max(-15, min(15, turn_angle))  # Limit to ±15 degrees
            
            self.log(f"Centering zone: offset {x_offset:+d}px, turning {turn_angle:.1f}deg")
            self.motor.stop()
            time.sleep(0.1)
            try:
                self.motor.turn(turn_angle)
                time.sleep(0.2)
            except Exception as e:
                self.log(f"Turn error: {e}")
                break
        
        # Let things settle after turning
        self.motor.stop()
        time.sleep(0.2)
        
        # Phase 6: Drive straight forward at max speed using encoders
        self.log(f"Driving straight forward {robot_front_distance_inches:.1f}in at max speed...")
        
        import math
        from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV, HEADING_KP
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
        target_counts = robot_front_distance_inches * COUNTS_PER_INCH
        
        # Reset encoders for straight-line drive
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        # Use max speed for straight drive
        MAX_DRIVE_SPEED = MOVE_MAX_SPEED
        
        self.log(f"Encoder-based straight drive: {robot_front_distance_inches:.2f}in at speed {MAX_DRIVE_SPEED}")
        
        while True:
            if self.abort:
                self.motor.stop()
                return False
            
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2
            
            if avg_counts >= target_counts:
                break
            
            # Encoder correction to drive STRAIGHT (like _do_blind_drive)
            encoder_diff = right_counts - left_counts
            encoder_correction = encoder_diff * HEADING_KP
            encoder_correction = max(-5, min(5, encoder_correction))
            
            left_speed = MAX_DRIVE_SPEED + encoder_correction
            right_speed = MAX_DRIVE_SPEED - encoder_correction
            
            left_speed = max(0, min(100, left_speed))
            right_speed = max(0, min(100, right_speed))
            
            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)
            
            time.sleep(0.01)
        
        self.motor.stop()
        time.sleep(0.1)
        
        # Report final position
        final_left = abs(self.motor._raven.get_motor_encoder(self.motor._L))
        final_right = abs(self.motor._raven.get_motor_encoder(self.motor._R))
        actual_inches = ((final_left + final_right) / 2) / COUNTS_PER_INCH
        encoder_diff = abs(final_right - final_left)
        
        self.log(f"✅ Arrived at zone! Traveled {actual_inches:.2f}in | encoder drift: {encoder_diff:.0f} counts")
        return True

    def t10(self):
        """Turn around 180 degrees, find zone, and navigate to it (same as t9)."""
        print("\n=== [A] Turn Around and Find Zone ===")
        self.abort = False
        
        # Get can color (use stored color or default to green)
        color = self.can_color
        if not color:
            color = 'green'
            self.log("No can color stored, defaulting to green")
        else:
            color = color.replace('_can', '') if '_can' in color else color
        
        zone_name = f"{color}_zone"
        
        self.log(f"Navigating to {zone_name} (can color: {color})")
        
        # Phase 1: Ensure motors stopped and recovery delay (especially after grab)
        self.motor.stop()
        time.sleep(0.3)  # Recovery delay - critical if called after t7 (grab)
        
        # Phase 2: Turn 180 degrees to face zone direction
        self.log(f"Turning 180 degrees to face zone direction...")
        try:
            actual_turn = self.motor.turn(180)
            self.log(f"Turned {actual_turn:.1f}deg")
        except Exception as e:
            self.log(f"Turn error: {e}")
            return False
        
        # Let things settle after turn
        time.sleep(0.3)
        
        # Phase 3: Continuous search for zone while moving forward (like t8)
        self.log(f"Searching for {zone_name} while moving forward...")
        
        # Initialize motors and reset encoders for search
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)
        
        # Search parameters (like t8)
        import math
        from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
        search_speed = MOVE_MAX_SPEED  # Maximum speed for search
        max_search_distance_inches = 60  # Maximum distance to search before giving up
        max_search_counts = max_search_distance_inches * COUNTS_PER_INCH
        
        target_zone_name = f"{color}_zone"
        zone_found = None
        consecutive_detections = 0
        required_consecutive = 2  # Need 2 consecutive detections to lock on
        
        loop_count = 0
        while True:
            if self.abort:
                self.motor.stop()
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
                self.log(f"Max search distance reached ({distance_moved:.1f}in) - zone not found")
                return False
            
            # Check for blue boundaries (safety check)
            if blues:
                safe, nearest_blue_dist = self.blue_safe(blues)
                if not safe:
                    # Blue boundary too close - stop and avoid
                    self.motor.stop()
                    nearest_blue_cm = nearest_blue_dist * 100
                    self.log(f"⚠️ BLUE BOUNDARY at {nearest_blue_cm:.0f}cm! Stopping search...")
                    return False
            
            # Look for matching zone while moving
            if img is not None and dets:
                zones = [d for d in dets if d.is_zone and d.class_name == target_zone_name and d.depth_m > 0]
                
                if zones:
                    consecutive_detections += 1
                    
                    # Log periodically
                    if loop_count % 20 == 0:
                        self.log(f"Searching... {distance_moved:.1f}in | Zone detected: {target_zone_name} ({consecutive_detections}/{required_consecutive})")
                    
                    # Lock on when we have consecutive detections
                    if consecutive_detections >= required_consecutive:
                        zone_found = min(zones, key=lambda z: z.depth_m)
                        zone_h_in = get_horizontal_distance(zone_found.depth_m * 100) / 2.54
                        self.motor.stop()  # Stop immediately when zone is locked
                        self.log(f"🔒 LOCKED ON: {zone_found.class_name} at {zone_h_in:.1f}in!")
                        break
                else:
                    consecutive_detections = 0  # Reset if no zone detected
            else:
                consecutive_detections = 0  # Reset if no detections
            
            # Continue moving forward while searching (straight line, encoder correction only)
            _, _, _ = self.motor.drive_forward_continuous(search_speed, 0)
            time.sleep(0.02)  # Fast loop - 20ms (~50fps processing)
        
        if zone_found is None:
            self.motor.stop()
            self.log(f"Zone {zone_name} not found after search")
            return False
        
        # Visual feedback - highlight zone
        img, dets, blues = self.frame()
        if img is not None:
            disp = self.yolo.draw(img.copy())
            x, y, w, h = zone_found.bbox
            cv2.rectangle(disp, (x-5, y-5), (x+w+5, y+h+5), (0, 255, 0), 4)
            cv2.putText(disp, f"ZONE: {zone_found.class_name}", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(disp, f"Distance: {zone_h_in:.1f}in", (x, y+h+20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow('Tests', disp)
            cv2.waitKey(500)
        
        # Phase 4: Navigate to zone using visual servoing (exactly like t5 approaches cans)
        self.log("Navigating to zone center using visual servoing...")
        
        # Check if blue blocks path
        if blue_blocks_path(blues, zone_found):
            self.log("Blue boundary blocks path to zone")
            return False
        
        # Navigation parameters (same as t5)
        STEERING_KP = 0.10
        MAX_STEERING = 8
        DRIVE_SPEED = 20
        MIN_DRIVE_SPEED = 12
        CENTER_TOLERANCE_PX = 30  # "Centered" if within ±30 pixels
        TARGET_DISTANCE_INCHES = 3.0  # Stop 3 inches from zone center (inside zone)
        offset_inches = CAMERA_TO_FRONT_OFFSET_INCHES
        
        original_zone_color = color
        
        # Initialize motor (no encoder reset needed for visual servo)
        self.motor._init()
        
        self.log(f"Visual servo to zone center, target distance: {TARGET_DISTANCE_INCHES}in from center...")
        
        # Continuous visual servoing loop (exactly like t5)
        while True:
            if self.abort:
                self.motor.stop()
                return False
            
            img, dets, blues = self.frame()
            if img is None:
                self.motor.stop()
                self.log("Lost camera feed")
                return False
            
            # Find zone - ONLY match the exact zone name (e.g., green_zone)
            zone = None
            target_zone_name = f"{original_zone_color}_zone"
            for d in dets:
                if d.is_zone and d.class_name == target_zone_name and d.depth_m > 0:
                    zone = d
                    break
            
            if zone is None:
                # Lost sight of the target zone - stop immediately
                # Do NOT fall back to other zones
                self.log(f"Lost sight of {original_zone_color}_zone, stopping...")
                self.motor.stop()
                return False
            
            # Check if blue blocks path
            if blue_blocks_path(blues, zone):
                self.log("Blue boundary blocks path - stopping")
                self.motor.stop()
                return False
            
            # Continuous blue boundary safety check (like t8) - don't go past blue
            if blues:
                safe, nearest_blue_dist = self.blue_safe(blues)
                if not safe:
                    # Blue boundary too close - stop immediately
                    self.motor.stop()
                    nearest_blue_cm = nearest_blue_dist * 100
                    self.log(f"⚠️ BLUE BOUNDARY too close at {nearest_blue_cm:.0f}cm! Stopping navigation...")
                    return False
            
            # Calculate distance to zone center (continuously updated each frame)
            x, y, w, h = zone.bbox
            zone_center_x = x + w // 2
            zone_center_y = y + h // 2
            
            # Get depth at zone center
            depth_m = self.cam.get_depth(zone_center_x, zone_center_y)
            if depth_m <= 0:
                # Use detection depth if available
                if hasattr(zone, 'depth_m') and zone.depth_m > 0:
                    depth_m = zone.depth_m
                else:
                    self.log("No valid depth at zone center, continuing...")
                    time.sleep(0.05)
                    continue
            
            # Calculate horizontal distance to zone center
            horiz_cm = get_horizontal_distance(depth_m * 100)
            horiz_in = horiz_cm / 2.54
            robot_front_distance_inches = horiz_in - offset_inches
            
            # Check if we're close enough (target: 3 inches from zone center)
            error = robot_front_distance_inches - TARGET_DISTANCE_INCHES
            abs_error = abs(error)
            
            if abs_error <= 0.5:  # Within 0.5 inches of target
                self.motor.stop()
                self.log(f"✅ Arrived at zone! Distance: {robot_front_distance_inches:.1f}in (target: {TARGET_DISTANCE_INCHES}in)")
                return True
            
            if error <= 0:  # Past target (inside zone)
                self.motor.stop()
                self.log(f"✅ Inside zone! Distance: {robot_front_distance_inches:.1f}in (target: {TARGET_DISTANCE_INCHES}in)")
                return True
            
            # How centered is the zone?
            x_offset = zone.center[0] - FRAME_WIDTH // 2
            is_centered = abs(x_offset) < CENTER_TOLERANCE_PX
            
            # Steering to center the zone
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
            
            # Speed: slow down as we get close (based on error to target)
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, abs_error * 2))
            
            # Motor speeds - visual steering only (like t5)
            left_speed = base_speed - steering
            right_speed = base_speed + steering
            
            left_speed = max(0, min(100, left_speed))
            right_speed = max(0, min(100, right_speed))
            
            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)
            
            centered_str = "CENTERED" if is_centered else f"off {x_offset:+d}px"
            self.log(f"Zone dist: {robot_front_distance_inches:.1f}in (target: {TARGET_DISTANCE_INCHES}in) | {centered_str} | L:{left_speed:.0f} R:{right_speed:.0f}")
            
            time.sleep(0.05)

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

    def _search_for_can_continuous(self, target_color=None, max_distance_inches=70, fast_start_inches=0):
        """
        Continuous search exactly like t8 - moves forward while detecting cans.
        Uses encoder tracking + visual detection with blue line awareness (like t6).

        Args:
            target_color: If set, only look for cans of this color (e.g., 'green')
            max_distance_inches: Maximum search distance
            fast_start_inches: If >0, do a fast burst at max speed FIRST (no scanning),
                               then switch to scan-while-moving. Use when starting area is empty.

        Returns:
            (can_found, distance_traveled) or (None, distance) if not found
        """
        import math
        from config import WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV
        COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)

        # Initialize motors and reset encoders (exactly like t8)
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)

        search_speed = MOVE_MAX_SPEED
        max_search_counts = max_distance_inches * COUNTS_PER_INCH

        # ============================================
        # OPTIONAL: Fast initial burst (no scanning)
        # Use when you KNOW starting area is empty
        # ============================================
        if fast_start_inches > 0:
            self.log(f"⚡ Fast burst: {fast_start_inches}in at max speed (no scanning)...")
            fast_start_counts = fast_start_inches * COUNTS_PER_INCH

            while True:
                if self.abort:
                    self.motor.stop()
                    return None, 0

                left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
                right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
                avg_counts = (left_counts + right_counts) / 2

                if avg_counts >= fast_start_counts:
                    break

                # Pure speed - no visual processing, just encoder correction
                self.motor.drive_forward_continuous(MOVE_MAX_SPEED, 0)
                time.sleep(0.01)  # Faster loop - 100fps, minimal overhead

            self.log(f"⚡ Fast burst complete, now scanning...")
            # Reset encoders for the scanning phase
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)
            # Reduce remaining search distance
            max_search_counts = (max_distance_inches - fast_start_inches) * COUNTS_PER_INCH

        # Blue line tracking (like t6) - track how far past blue we've gone
        blue_line_crossed = False
        distance_past_blue = 0.0
        max_distance_past_blue = 12.0  # Can go 12 inches past blue line
        encoder_at_blue_crossing = 0

        can_found = None
        consecutive_detections = 0
        required_consecutive = 2

        loop_count = 0
        while True:
            if self.abort:
                self.motor.stop()
                return None, 0

            loop_count += 1
            img, dets, blues = self.frame()

            # Check encoder distance (exactly like t8)
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2
            distance_moved = avg_counts / COUNTS_PER_INCH

            # Blue line handling (like t6 protocol):
            # - Track blue lines when detected
            # - Can cross blue lines when pursuing a can
            # - Track how far past blue we've gone
            if blues:
                safe, nearest_blue_dist = self.blue_safe(blues)
                if not safe:
                    if not blue_line_crossed:
                        # First time crossing blue - mark it
                        blue_line_crossed = True
                        encoder_at_blue_crossing = avg_counts
                        self.log(f"📍 Blue line detected - tracking crossing...")
                    else:
                        # Already crossed - check how far past
                        distance_past_blue = (avg_counts - encoder_at_blue_crossing) / COUNTS_PER_INCH
                        if distance_past_blue > max_distance_past_blue:
                            # Too far past blue - stop and turn
                            self.motor.stop()
                            self.log(f"⚠️ {distance_past_blue:.1f}in past blue! Turning...")
                            time.sleep(0.2)
                            try:
                                self.motor.move(-6)
                                time.sleep(0.2)
                                self.motor.turn(90)
                                time.sleep(0.2)
                                # Reset tracking
                                self.motor._raven.set_motor_encoder(self.motor._L, 0)
                                self.motor._raven.set_motor_encoder(self.motor._R, 0)
                                blue_line_crossed = False
                                distance_past_blue = 0
                            except Exception as e:
                                self.log(f"Blue avoidance error: {e}")
                            continue

            # Display search frame (exactly like t8)
            if img is not None:
                self._display_search_frame(img, dets, blues, loop_count, distance_moved)

            # Look for cans while moving (exactly like t8)
            if img is not None and dets:
                # Filter by target color if specified
                if target_color:
                    target_name = f"{target_color}_can"
                    candidates = [d for d in dets if d.is_can and d.class_name == target_name and d.depth_m > 0]
                    t = min(candidates, key=lambda c: c.depth_m) if candidates else None
                else:
                    t = get_best_can(dets)

                if t and t.confidence >= MIN_CONFIDENCE:
                    # Check blue blocking (with 12 inch margin like t8)
                    BLUE_CROSSING_MARGIN_M = 12.0 / 39.37
                    blue_blocks = False
                    if blues and t.depth_m > 0:
                        for b in blues:
                            if 0 < b.depth_m < (t.depth_m + BLUE_CROSSING_MARGIN_M):
                                blue_blocks = True
                                break

                    if not blue_blocks:
                        consecutive_detections += 1

                        if loop_count % 10 == 0:
                            self.log(f"Searching... {distance_moved:.1f}in | Can: {t.class_name} ({consecutive_detections}/{required_consecutive})")

                        # Lock on (exactly like t8)
                        if consecutive_detections >= required_consecutive:
                            can_found = t
                            if not self.can_color:
                                self.can_color = t.class_name.replace('_can', '')
                            self.motor.stop()
                            self.log(f"🔒 LOCKED ON: {t.class_name} at {distance_moved:.1f}in!")
                            return can_found, distance_moved
                    else:
                        consecutive_detections = 0
                else:
                    consecutive_detections = 0
            else:
                consecutive_detections = 0

            # Max distance check (exactly like t8)
            SAFETY_BUFFER_INCHES = 2.0
            if avg_counts >= (max_search_counts - SAFETY_BUFFER_INCHES * COUNTS_PER_INCH):
                self.motor.stop()
                self.log(f"Max search distance reached ({distance_moved:.1f}in)")
                return None, distance_moved

            # Continue moving forward (exactly like t8)
            self.motor.drive_forward_continuous(search_speed, 0)
            time.sleep(0.02)

    def _approach_and_center_can(self, original_can_color=None):
        """
        Approach can using visual servo exactly like t5.
        Returns True when can is centered at blind spot threshold.
        """
        # Constants (exactly like t5)
        BLIND_SPOT_DEPTH_CM = 35.0
        BLIND_DRIVE_CM = 19.0
        BLIND_DRIVE_INCHES = BLIND_DRIVE_CM / 2.54

        STEERING_KP = 0.10
        MAX_STEERING = 8
        DRIVE_SPEED = 20
        MIN_DRIVE_SPEED = 12
        CENTER_TOLERANCE_PX = 30

        self.motor._init()
        while True:
            if self.abort:
                self.motor.stop()
                return False

            img, dets, _ = self.frame()
            if img is None:
                self.motor.stop()
                return False

            # Find can (prefer same color like t5)
            can = None
            if original_can_color:
                for d in dets:
                    if d.is_can and d.class_name == f"{original_can_color}_can":
                        can = d
                        break
            if can is None:
                for d in dets:
                    if d.is_can:
                        can = d
                        break

            if can is None:
                # Lost can - do blind drive (like t5)
                self.log(f"Lost can, blind driving {BLIND_DRIVE_INCHES:.2f}in...")
                self.motor.stop()
                time.sleep(0.1)
                self._do_blind_drive(BLIND_DRIVE_INCHES)
                return True

            depth_m = can.depth_m
            if depth_m <= 0:
                time.sleep(0.05)
                continue

            depth_cm = depth_m * 100
            x_offset = can.center[0] - FRAME_WIDTH // 2
            is_centered = abs(x_offset) < CENTER_TOLERANCE_PX

            # Check blind spot threshold (exactly like t5)
            if depth_cm <= BLIND_SPOT_DEPTH_CM:
                self.motor.stop()
                self.log(f"Depth {depth_cm:.1f}cm, centered={is_centered} - blind drive...")
                time.sleep(0.1)
                self._do_blind_drive(BLIND_DRIVE_INCHES)
                return True

            # Visual steering (exactly like t5)
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

            distance_to_blind_spot = depth_cm - BLIND_SPOT_DEPTH_CM
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, distance_to_blind_spot * 0.5))

            left_speed = max(0, min(100, base_speed - steering))
            right_speed = max(0, min(100, base_speed + steering))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            time.sleep(0.05)

    def tD(self):
        """
        Multi-can stacking collection:
        1. Search (like t8) + grab first can + lift
        2. Path nav (like t8) to second can + DROP first can onto it + lower + grab stack + lift
        3. Repeat for more cans...
        4. Navigate to zone (like t10) + deposit
        """
        print("\n" + "="*60)
        print("=== [D] MULTI-CAN STACKING COLLECTION ===")
        print("="*60)
        self.abort = False
        self.can_color = None
        cans_collected = 0
        max_cans = MAX_CANS_TO_COLLECT  # From config/log.txt

        # Set up mouse callback
        self.clicked_pixel = None
        self.clicked_depth_info = None
        cv2.setMouseCallback('Tests', self._mouse_callback)

        # ============================================================
        # PHASE 1: Search and grab FIRST can (exactly like t8)
        # ============================================================
        self.log("═══ PHASE 1: Searching for FIRST can ═══")

        # Fast start: travel X inches at max speed first (starting area often empty)
        # Then scan-while-moving for remaining distance
        # Set FAST_START_INCHES=0 in log.txt to disable fast start
        can, dist = self._search_for_can_continuous(
            target_color=None,
            max_distance_inches=70,
            fast_start_inches=FAST_START_INCHES
        )
        if can is None:
            self.log("First can not found")
            cv2.setMouseCallback('Tests', lambda *args: None)
            return False

        # Show found can
        img, dets, blues = self.frame()
        if img is not None:
            self._show_can_found(img, dets, can)
        time.sleep(0.3)

        # Approach first can with RETRY LOOP
        # If t5 fails (can lost), back up and re-detect
        MAX_APPROACH_RETRIES = 5
        approach_success = False

        for retry in range(MAX_APPROACH_RETRIES):
            self.log(f"Approaching first can (using t5)... attempt {retry + 1}/{MAX_APPROACH_RETRIES}")
            self.motor._init()
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)

            if self.t5():  # Use actual t5
                approach_success = True
                break

            # t5 failed - back up in small increments until can detected
            self.log(f"Lost can! Backing up to re-detect...")
            self.motor.stop()
            time.sleep(0.1)

            # Back up in 3in increments until we see the can (max 15in total)
            t = None
            for backup_step in range(5):
                try:
                    self.motor.move(-3)  # Back up 3 inches
                except Exception as e:
                    self.log(f"Backup error: {e}")
                    break
                time.sleep(0.1)

                # Check if we can see the can now
                img, dets, blues = self.frame()
                t = get_best_can(dets)
                if t:
                    self.log(f"Re-detected {t.class_name} after {(backup_step+1)*3}in backup!")
                    if img is not None:
                        self._show_can_found(img, dets, t)
                    time.sleep(0.2)
                    break
                else:
                    self.log(f"Backed up {(backup_step+1)*3}in - no can yet...")

            if not t:
                self.log("Still no can after backup - trying approach anyway...")

        if not approach_success:
            self.log("Failed to approach first can after retries")
            cv2.setMouseCallback('Tests', lambda *args: None)
            return False

        # Grab first can (claw already open by default)
        self.log("Grabbing first can...")
        self.motor.stop()
        time.sleep(0.5)  # Extended delay for voltage stabilization before claw
        self.claw.close()
        time.sleep(0.8)  # Extended recovery delay after claw operation
        cans_collected = 1
        self.log(f"✅ Grabbed first {self.can_color} can! ({cans_collected} total)")

        # Force motor reinitialization after claw operation (voltage recovery)
        self.motor._raven = None  # Force reinit
        time.sleep(0.3)

        # Lift with first can
        self.log("Lifting claw with first can...")
        self.motor.stop()
        time.sleep(0.3)
        if not self.motor.lift_up():
            self.log("Lift failed!")
            cv2.setMouseCallback('Tests', lambda *args: None)
            return False
        time.sleep(0.3)

        # ============================================================
        # PHASE 2+: Search for MORE same-color cans, stack them
        # ============================================================
        while cans_collected < max_cans:
            self.log(f"═══ PHASE {cans_collected + 1}: Searching for can #{cans_collected + 1} ({self.can_color}) ═══")

            # BACK UP first (so we can see cans that might be nearby/behind)
            self.log("Backing up 18in before searching...")
            self.motor.stop()
            time.sleep(0.2)
            try:
                self.motor.move(-18)
            except Exception as e:
                self.log(f"Backup error: {e}")
            time.sleep(0.3)

            # Turn 180 to scan opposite direction (cans might be behind us)
            self.log("Turning 180 to scan environment...")
            try:
                self.motor.turn(180)
            except Exception as e:
                self.log(f"Turn error: {e}")
            time.sleep(0.3)

            # Now search forward (which is now the direction we came from)
            # Search for next same-color can (exactly like t8 search)
            can, dist = self._search_for_can_continuous(target_color=self.can_color, max_distance_inches=70)

            if can is None:
                self.log(f"No more {self.can_color} cans found - proceeding to zone with {cans_collected}")
                break

            # Show found can
            img, dets, blues = self.frame()
            if img is not None:
                self._show_can_found(img, dets, can)
            time.sleep(0.5)

            # Approach using t5() with RETRY LOOP (same as first can)
            approach_success = False
            for retry in range(MAX_APPROACH_RETRIES):
                self.log(f"Approaching {self.can_color} can #{cans_collected + 1} (using t5)... attempt {retry + 1}/{MAX_APPROACH_RETRIES}")
                self.motor._init()
                self.motor._raven.set_motor_encoder(self.motor._L, 0)
                self.motor._raven.set_motor_encoder(self.motor._R, 0)

                if self.t5():  # Use actual t5
                    approach_success = True
                    break

                # t5 failed - back up in small increments until can detected
                self.log(f"Lost can! Backing up to re-detect...")
                self.motor.stop()
                time.sleep(0.1)

                # Back up in 3in increments until we see the can (max 15in total)
                target_name = f"{self.can_color}_can"
                t = None
                for backup_step in range(5):
                    try:
                        self.motor.move(-3)  # Back up 3 inches
                    except Exception as e:
                        self.log(f"Backup error: {e}")
                        break
                    time.sleep(0.1)

                    # Check if we can see the can now
                    img, dets, blues = self.frame()
                    for d in dets:
                        if d.is_can and d.class_name == target_name:
                            t = d
                            break
                    if t:
                        self.log(f"Re-detected {t.class_name} after {(backup_step+1)*3}in backup!")
                        time.sleep(0.2)
                        break
                    else:
                        self.log(f"Backed up {(backup_step+1)*3}in - no can yet...")

                if not t:
                    self.log("Still no can after backup - trying approach anyway...")

            if not approach_success:
                self.log("Failed to approach - proceeding to zone")
                break

            # ---- STACKING SEQUENCE ----
            # Step 1: DROP the can we're holding (onto the can below)
            self.log("Dropping held can onto target can...")
            self.motor.stop()
            time.sleep(0.5)  # Extended delay for voltage stabilization before claw
            self.claw.open()  # Release/drop
            time.sleep(0.5)

            # Step 2: LOWER claw to normal height
            self.log("Lowering claw to grab position...")
            if not self.motor.lift_down():
                self.log("Lower failed!")
                break
            time.sleep(0.3)

            # Step 3: GRAB the stack (claw grabs bottom can with dropped can on top)
            self.log("Grabbing the stack...")
            self.motor.stop()
            time.sleep(0.5)  # Extended delay for voltage stabilization before claw
            self.claw.close()
            time.sleep(0.8)  # Extended recovery delay after claw operation
            cans_collected += 1
            self.log(f"✅ Grabbed stack! ({cans_collected} cans total)")

            # Force motor reinitialization after claw operation (voltage recovery)
            self.motor._raven = None  # Force reinit
            time.sleep(0.3)

            # Step 4: LIFT again with the stack
            self.log("Lifting with stack...")
            time.sleep(0.3)
            if not self.motor.lift_up():
                self.log("Lift failed!")
                break
            time.sleep(0.3)

        cv2.setMouseCallback('Tests', lambda *args: None)

        # ============================================================
        # FINAL PHASE: Navigate to zone and deposit (like t10)
        # ============================================================
        self.log(f"═══ FINAL: Navigating to {self.can_color}_zone with {cans_collected} cans ═══")

        # Turn 180 + search for zone while moving (exactly like t10)
        zone_success = self.t10()

        if not zone_success:
            self.log("Zone navigation failed - depositing here")

        # Lower claw before releasing
        self.log("Lowering claw for deposit...")
        if self.motor._lift_up:
            self.motor.lift_down()
            time.sleep(0.3)

        # Release all cans
        self.log("Releasing cans...")
        self.motor.stop()
        time.sleep(0.5)  # Extended delay for voltage stabilization before claw
        self.claw.open()
        time.sleep(0.5)

        # Back up (need recovery delay after claw operation)
        time.sleep(0.3)  # Recovery delay after claw before motor
        self.motor.move(-6)

        self.log(f"✅ MULTI-CAN COMPLETE! Deposited {cans_collected} {self.can_color} cans!")
        return True

    def tS(self):
        """
        SCRIMMAGE MODE - Autonomous loop based on t8.
        - First run: fast forward burst, scan, grab, go to zone
        - Subsequent runs: slower (already near things)
        - After deposit: turn 180 to face back out
        - Retry search if can't find cans
        - Stop when no more cans found
        """
        print("\n" + "="*60)
        print("=== [C] SCRIMMAGE MODE - AUTONOMOUS ===")
        print("="*60)
        self.abort = False
        cans_deposited = 0
        run_number = 1
        MAX_SEARCH_RETRIES = 3  # Turn and retry search this many times

        # Set up mouse callback
        self.clicked_pixel = None
        self.clicked_depth_info = None
        cv2.setMouseCallback('Tests', self._mouse_callback)

        # Ensure claw is open at start
        self.log("Opening claw (ensuring default open state)...")
        self.motor.stop()
        time.sleep(0.5)
        self.claw.open()
        time.sleep(0.8)  # Extended recovery delay after claw operation

        # Force motor reinitialization after claw (voltage recovery)
        self.log("Reinitializing motors after claw operation...")
        self.motor._raven = None
        time.sleep(0.3)

        while not self.abort:
            print(f"\n{'='*50}")
            print(f"  SCRIMMAGE RUN #{run_number} (deposited: {cans_deposited})")
            print(f"{'='*50}")

            # ============================================================
            # PHASE 1: SEARCH FOR CAN
            # First run: fast burst, subsequent runs: drive forward then slow turn to scan
            # ============================================================
            self.can_color = None  # Reset color each run
            can_found = None

            if run_number == 1:
                # FIRST RUN: Fast burst then scan while moving
                fast_start = FAST_START_INCHES
                self.log(f"Run #1: Fast search (fast_start={fast_start}in)...")

                for search_attempt in range(MAX_SEARCH_RETRIES + 1):
                    if self.abort:
                        break

                    can, dist = self._search_for_can_continuous(
                        target_color=None,
                        max_distance_inches=70,
                        fast_start_inches=fast_start if search_attempt == 0 else 0
                    )

                    if can:
                        can_found = can
                        break

                    if search_attempt < MAX_SEARCH_RETRIES:
                        self.log(f"No can found, turning 90° (attempt {search_attempt + 1}/{MAX_SEARCH_RETRIES})...")
                        self.motor.stop()
                        time.sleep(0.2)
                        try:
                            self.motor.turn(90)
                        except Exception as e:
                            self.log(f"Turn error: {e}")
                        time.sleep(0.3)
            else:
                # SUBSEQUENT RUNS: Scan environment first (center, left, right), then drive forward if needed
                self.log(f"Run #{run_number}: Scanning environment (center, left, right)...")

                # Helper function to scan current FOV
                def scan_fov(direction_name):
                    self.log(f"Scanning {direction_name}...")
                    for _ in range(15):  # Check 15 frames
                        img, dets, blues = self.frame()
                        t = get_best_can(dets)
                        if t and t.confidence >= MIN_CONFIDENCE:
                            self.can_color = t.class_name.replace('_can', '')
                            self.log(f"🔒 Found {t.class_name} ({direction_name})!")
                            return t
                        time.sleep(0.03)
                    return None

                # STEP 1: Scan CENTER (current FOV)
                can_found = scan_fov("CENTER")

                # STEP 2: Turn LEFT and scan
                if not can_found and not self.abort:
                    self.log("Turning 45° LEFT to scan...")
                    self.motor.stop()
                    time.sleep(0.2)
                    try:
                        self.motor.turn(-45)  # Turn left
                    except Exception as e:
                        self.log(f"Turn error: {e}")
                    time.sleep(0.2)
                    can_found = scan_fov("LEFT")

                # STEP 3: Turn RIGHT and scan (turn 90° to get to right side)
                if not can_found and not self.abort:
                    self.log("Turning 90° RIGHT to scan...")
                    self.motor.stop()
                    time.sleep(0.2)
                    try:
                        self.motor.turn(90)  # Turn right (from left position to right)
                    except Exception as e:
                        self.log(f"Turn error: {e}")
                    time.sleep(0.2)
                    can_found = scan_fov("RIGHT")

                # STEP 4: Return to CENTER if nothing found
                if not can_found and not self.abort:
                    self.log("Turning 45° LEFT to return to center...")
                    self.motor.stop()
                    time.sleep(0.2)
                    try:
                        self.motor.turn(-45)  # Turn back to center
                    except Exception as e:
                        self.log(f"Turn error: {e}")
                    time.sleep(0.2)

                # STEP 5: If still no can found, drive forward and search
                if not can_found and not self.abort:
                    self.log("No can in immediate area, driving forward 15in and searching...")
                    self.motor.stop()
                    time.sleep(0.2)
                    try:
                        self.motor.move(15)  # Drive forward 15 inches
                    except Exception as e:
                        self.log(f"Forward drive error: {e}")
                    time.sleep(0.2)

                    # Search while moving (slower, shorter distance)
                    for search_attempt in range(MAX_SEARCH_RETRIES + 1):
                        if self.abort:
                            break

                        can, dist = self._search_for_can_continuous(
                            target_color=None,
                            max_distance_inches=40,  # Shorter search distance
                            fast_start_inches=0  # No fast start
                        )

                        if can:
                            can_found = can
                            break

                        if search_attempt < MAX_SEARCH_RETRIES:
                            self.log(f"No can found, turning 60° (attempt {search_attempt + 1}/{MAX_SEARCH_RETRIES})...")
                            self.motor.stop()
                            time.sleep(0.2)
                            try:
                                self.motor.turn(60)
                            except Exception as e:
                                self.log(f"Turn error: {e}")
                            time.sleep(0.3)

            if can_found is None:
                self.log(f"No more cans found after {MAX_SEARCH_RETRIES} search attempts")
                break  # Exit the main loop - no more cans

            # Show found can
            img, dets, blues = self.frame()
            if img is not None:
                self._show_can_found(img, dets, can_found)
            time.sleep(0.3)

            # ============================================================
            # PHASE 2: APPROACH CAN with retry backup logic
            # ============================================================
            MAX_APPROACH_RETRIES = 5
            approach_success = False

            for retry in range(MAX_APPROACH_RETRIES):
                if self.abort:
                    break

                self.log(f"Approaching can (attempt {retry + 1}/{MAX_APPROACH_RETRIES})...")
                self.motor._init()
                self.motor._raven.set_motor_encoder(self.motor._L, 0)
                self.motor._raven.set_motor_encoder(self.motor._R, 0)

                if self.t5():
                    approach_success = True
                    break

                # t5 failed - back up in small increments until can detected
                self.log("Lost can! Backing up to re-detect...")
                self.motor.stop()
                time.sleep(0.1)

                t = None
                for backup_step in range(5):
                    try:
                        self.motor.move(-3)
                    except Exception as e:
                        self.log(f"Backup error: {e}")
                        break
                    time.sleep(0.1)

                    img, dets, blues = self.frame()
                    t = get_best_can(dets)
                    if t:
                        self.log(f"Re-detected {t.class_name} after {(backup_step+1)*3}in backup!")
                        time.sleep(0.2)
                        break

                if not t:
                    self.log("Still no can after backup...")

            if not approach_success:
                self.log("Failed to approach can - skipping to next search")
                continue  # Try searching for another can

            # ============================================================
            # PHASE 3: GRAB CAN
            # ============================================================
            self.log("Grabbing can...")
            self.motor.stop()
            time.sleep(0.5)
            self.claw.close()
            time.sleep(0.8)
            self.log(f"Grabbed {self.can_color} can!")

            # Force motor reinitialization after claw
            self.motor._raven = None
            time.sleep(0.3)

            # ============================================================
            # PHASE 4: NAVIGATE TO ZONE (like t10)
            # ============================================================
            self.log(f"Navigating to {self.can_color}_zone...")
            zone_success = self.t10()

            if not zone_success:
                self.log("Zone navigation failed - depositing here")

            # ============================================================
            # PHASE 5: DEPOSIT CAN
            # ============================================================
            self.log("Depositing can...")
            self.motor.stop()
            time.sleep(0.5)
            self.claw.open()
            time.sleep(0.5)
            cans_deposited += 1
            self.log(f"✅ Deposited can #{cans_deposited}!")

            # Force motor reinitialization after claw
            time.sleep(0.3)
            self.motor._raven = None
            time.sleep(0.3)

            # Back up MORE from zone before turning (avoid knocking can over)
            self.log("Backing up 15in from zone...")
            try:
                self.motor.move(-15)  # Back up 15 inches to clear the can
            except Exception as e:
                self.log(f"Backup error: {e}")
            time.sleep(0.3)

            # ============================================================
            # PHASE 6: TURN 180 TO FACE BACK OUT
            # ============================================================
            self.log("Turning 180° to face back out for next run...")
            try:
                self.motor.turn(180)
            except Exception as e:
                self.log(f"Turn error: {e}")
            time.sleep(0.3)

            run_number += 1

        # Clean up
        cv2.setMouseCallback('Tests', lambda *args: None)
        self.motor.stop()

        print(f"\n{'='*60}")
        print(f"  SCRIMMAGE COMPLETE!")
        print(f"  Total cans deposited: {cans_deposited}")
        print(f"  Total runs: {run_number - 1}")
        print(f"{'='*60}")

        return cans_deposited > 0

    def t0(self):
        print("\n" + "="*40 + "\n=== [0] FULL CYCLE ===\n" + "="*40)
        self.abort = False; self.can_color = None
        if not self.t8(): return False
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
        time.sleep(0.5)  # Extended delay for voltage stabilization before claw
        self.claw.open()
        time.sleep(0.5)
        time.sleep(0.3)  # Recovery delay after claw operation before motor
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
                cv2.rectangle(disp, (480,35), (635,300), (30,30,30), -1)
                for i, txt in enumerate(["[1]Open [2]Close","[3]Fwd [B]Back [4]Turn","[L]LiftUp [M]LiftDown","[5]Approach","[6]Blue [7]Grab","[8]Search [9]Zone","[A]Turn+Zone","[D] MULTI-CAN","[C] SCRIMMAGE","[0] FULL CYCLE"]):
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
                elif k == ord('l') or k == ord('L'): self.tL()
                elif k == ord('m') or k == ord('M'): self.tM()
                elif k == ord('5'): self.t5()
                elif k == ord('6'): self.t6()
                elif k == ord('7'): self.t7()
                elif k == ord('8'): self.t8()
                elif k == ord('9'): self.t9()
                elif k == ord('a') or k == ord('A'): self.t10()
                elif k == ord('c') or k == ord('C'): self.tS()  # Scrimmage
                elif k == ord('d') or k == ord('D'): self.tD()
                elif k == ord('0'): self.t0()
                elif k == ord('s'): cv2.imwrite(f'snap_{int(time.time())}.png', disp)  # lowercase s for screenshot
        finally:
            self.motor.stop(); self.cam.stop(); cv2.destroyAllWindows()

if __name__ == "__main__":
    TestRunner().run()
