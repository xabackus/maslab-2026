"""
MASLAB 2026 - Final Competition Autonomous Mode
================================================
Incorporates lessons learned from tS (scrimmage) and tD (multi-can stacking):
- Blue boundary edge exploration (approach close, don't cross unless pursuing)
- Dynamic blind drive distance calculation
- Grab verification
- Scan-before-drive strategy
- Adaptive fallback to single-can mode
- Robust error recovery

Key 'F' to run final autonomous mode.
"""

import cv2
import time
import math
import numpy as np
from config import (
    FRAME_WIDTH, FRAME_HEIGHT, MIN_CONFIDENCE,
    MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX,
    BLUE_SAFETY_DISTANCE_M, MOVE_MAX_SPEED, MOVE_MIN_SPEED,
    WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV, HEADING_KP,
    CAMERA_TO_FRONT_OFFSET_INCHES, FAST_START_INCHES, MAX_CANS_TO_COLLECT,
    CLAW_REACH_INCHES, ANGLE
)
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from motor import Motor
from claw import Claw
from utils import get_horizontal_distance, get_best_can, is_fully_visible

# Constants
COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)
HORIZ_COS = math.cos(math.radians(ANGLE))  # Calculated from config ANGLE

# Approach constants
BLIND_SPOT_DEPTH_CM = 35.0  # Switch to blind drive when depth <= this
LOST_CAN_BLIND_DRIVE_INCHES = 7.48  # Proven value from tS when can is lost
MIN_BLIND_DRIVE_INCHES = 3.0  # Minimum blind drive distance
MAX_BLIND_DRIVE_INCHES = 10.0  # Maximum blind drive distance
TARGET_GRAB_DISTANCE_INCHES = 2.0  # How close claw should be to can

# Blue boundary constants
BLUE_APPROACH_DISTANCE_INCHES = 8.0  # How close to approach blue boundary
BLUE_CROSSING_MARGIN_INCHES = 12.0  # Margin for crossing blue when pursuing can

# Recovery constants
MAX_APPROACH_RETRIES = 5
BACKUP_INCREMENT_INCHES = 3.0
MAX_BACKUP_INCHES = 15.0
MAX_STACK_FAILURES = 2  # After this, switch to single-can mode

# Deposit constants
BACKUP_AFTER_DEPOSIT_INCHES = 18.0  # Back up far to avoid knocking stack


class FinalAutonomous:
    """Competition-ready autonomous mode with all improvements."""

    def __init__(self):
        self.cam = RealSenseCamera()
        self.yolo = YOLODetector()
        self.hsv = BlueBoundaryDetector()
        self.motor = Motor()
        self.claw = Claw()

        # State tracking
        self.status = ""
        self.abort = False
        self.can_color = None
        self.cans_collected = 0
        self.stack_failures = 0
        self.single_can_mode = False  # Fallback mode after repeated stack failures

    def log(self, msg):
        """Log message with timestamp."""
        print(f"  [{time.strftime('%H:%M:%S')}] {msg}")
        self.status = msg

    def frame(self):
        """Get current frame with detections."""
        img, _ = self.cam.get_frames()
        if img is None:
            return None, [], []
        yolo_dets = self.yolo.detect(img, self.cam.get_depth_at_box)
        hsv_dets = self.hsv.detect(img, self.cam.get_depth)
        return img, yolo_dets, hsv_dets

    def _display_frame(self, img, dets, blues, extra_text=None):
        """Display frame during autonomous for debugging."""
        if img is None:
            return
        disp = self.yolo.draw(img.copy())
        disp = self.hsv.draw(disp)

        # Status bar
        cv2.rectangle(disp, (0, 0), (640, 30), (40, 40, 40), -1)
        status_text = f"Cans:{self.cans_collected} | YOLO:{len(dets)} | Blue:{len(blues)}"
        cv2.putText(disp, status_text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Current status
        if self.status:
            cv2.putText(disp, self.status, (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Extra text (e.g., phase info)
        if extra_text:
            cv2.putText(disp, extra_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        cv2.imshow('Final', disp)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC to abort
            self.abort = True

    def blue_safe(self, blues):
        """Check if blue boundaries are at safe distance."""
        if not blues:
            return True, 999
        nearest = min((b.depth_m for b in blues if b.depth_m > 0), default=999)
        return nearest > BLUE_SAFETY_DISTANCE_M, nearest

    # =========================================================================
    # VOLTAGE RECOVERY - Consistent pattern for all claw operations
    # =========================================================================

    def _voltage_recovery_before_claw(self):
        """Standard recovery before claw operation."""
        self.motor.stop()
        time.sleep(0.5)  # Let motors fully stop and voltage stabilize

    def _voltage_recovery_after_claw(self):
        """Standard recovery after claw operation."""
        time.sleep(0.8)  # Extended delay for power supply stabilization
        self.motor._raven = None  # Force motor reinitialization
        time.sleep(0.3)  # Let reinitialization settle

    def _safe_claw_close(self):
        """Close claw with full voltage recovery."""
        self._voltage_recovery_before_claw()
        self.claw.close()
        self._voltage_recovery_after_claw()

    def _safe_claw_open(self):
        """Open claw with full voltage recovery."""
        self._voltage_recovery_before_claw()
        self.claw.open()
        self._voltage_recovery_after_claw()

    # =========================================================================
    # GRAB VERIFICATION - Check if we actually grabbed something
    # =========================================================================

    def _verify_grab(self):
        """
        Verify that grab was successful.
        Returns True if can appears to be grabbed (not visible at distance).
        """
        time.sleep(0.3)  # Let things settle
        img, dets, _ = self.frame()
        if img is None:
            return True  # Can't verify, assume success

        # Look for any can
        can = get_best_can(dets)
        if can is None:
            self.log("Grab verified - no can visible (in claw)")
            return True

        # If can is visible but very close (at claw), that's OK
        if can.depth_m > 0:
            horiz_in = get_horizontal_distance(can.depth_m * 100) / 2.54
            if horiz_in < 6:  # Very close
                self.log(f"Grab verified - can very close ({horiz_in:.1f}in)")
                return True
            # Can is still visible at distance - grab may have failed
            self.log(f"Grab uncertain - can visible at {horiz_in:.1f}in")
            return False
        else:
            # Invalid depth - can't verify, assume success
            self.log("Grab uncertain - invalid depth reading")
            return True

    # =========================================================================
    # DYNAMIC BLIND DRIVE - Calculate based on actual depth
    # =========================================================================

    def _calculate_blind_drive_distance(self, depth_cm):
        """
        Calculate blind drive distance based on current depth.
        More accurate than fixed distance.
        """
        # Convert to horizontal distance
        horiz_cm = depth_cm * HORIZ_COS
        horiz_in = horiz_cm / 2.54

        # Robot front distance (account for camera offset)
        robot_front_in = horiz_in - CAMERA_TO_FRONT_OFFSET_INCHES

        # Want claw to end up at TARGET_GRAB_DISTANCE_INCHES from can
        # Claw is at robot front, so we need to close this gap
        blind_distance = robot_front_in - TARGET_GRAB_DISTANCE_INCHES

        # Clamp to reasonable range
        blind_distance = max(MIN_BLIND_DRIVE_INCHES, min(MAX_BLIND_DRIVE_INCHES, blind_distance))

        self.log(f"Calculated blind drive: {blind_distance:.1f}in (depth={depth_cm:.0f}cm, horiz={horiz_in:.1f}in)")
        return blind_distance

    def _do_blind_drive(self, distance_inches):
        """Drive straight forward using encoders with heading correction."""
        target_counts = distance_inches * COUNTS_PER_INCH

        self.motor._init()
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

            # Encoder correction to drive straight
            encoder_diff = right_counts - left_counts
            encoder_correction = encoder_diff * HEADING_KP
            encoder_correction = max(-5, min(5, encoder_correction))

            left_speed = max(0, min(100, BLIND_SPEED + encoder_correction))
            right_speed = max(0, min(100, BLIND_SPEED - encoder_correction))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            time.sleep(0.01)

        self.motor.stop()

        actual_inches = avg_counts / COUNTS_PER_INCH
        self.log(f"Blind drive complete: {actual_inches:.1f}in")
        return True

    # =========================================================================
    # VISUAL SERVO APPROACH - With dynamic blind drive
    # =========================================================================

    def _approach_can(self, original_color=None):
        """
        Approach can using visual servo, then dynamic blind drive.
        Returns True if approach succeeded.
        """
        STEERING_KP = 0.10
        MAX_STEERING = 8
        DRIVE_SPEED = 20
        MIN_DRIVE_SPEED = 12
        BLUE_CROSSING_MARGIN_M = BLUE_CROSSING_MARGIN_INCHES / 39.37

        # Initial blue path check (like t5 in run_tests.py)
        img, dets, blues = self.frame()
        if img is not None:
            can = get_best_can(dets)
            if can and can.depth_m > 0 and blues:
                for b in blues:
                    if 0 < b.depth_m < (can.depth_m + BLUE_CROSSING_MARGIN_M):
                        self.log("Blue blocks path to can - aborting approach")
                        return False

        self.motor._init()

        while True:
            if self.abort:
                self.motor.stop()
                return False

            img, dets, blues = self.frame()
            if img is None:
                self.motor.stop()
                return False

            # Display for debugging
            self._display_frame(img, dets, blues, "APPROACHING CAN")

            # Find can (prefer same color)
            can = None
            if original_color:
                for d in dets:
                    if d.is_can and original_color in d.class_name:
                        can = d
                        break
            if can is None:
                for d in dets:
                    if d.is_can:
                        can = d
                        break

            if can is None:
                # Lost can - do proven blind drive distance from tS
                self.log(f"Lost can - doing blind drive ({LOST_CAN_BLIND_DRIVE_INCHES:.2f}in)")
                self.motor.stop()
                time.sleep(0.1)
                return self._do_blind_drive(LOST_CAN_BLIND_DRIVE_INCHES)

            depth_m = can.depth_m
            if depth_m <= 0:
                time.sleep(0.05)
                continue

            depth_cm = depth_m * 100
            x_offset = can.center[0] - FRAME_WIDTH // 2
            is_centered = abs(x_offset) < CENTER_TOLERANCE_PX

            # Check if at blind spot threshold
            if depth_cm <= BLIND_SPOT_DEPTH_CM:
                self.motor.stop()
                # Calculate dynamic blind drive distance
                blind_distance = self._calculate_blind_drive_distance(depth_cm)
                time.sleep(0.1)
                return self._do_blind_drive(blind_distance)

            # Visual steering
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

            # Speed control
            distance_to_blind_spot = depth_cm - BLIND_SPOT_DEPTH_CM
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, distance_to_blind_spot * 0.5))

            left_speed = max(0, min(100, base_speed - steering))
            right_speed = max(0, min(100, base_speed + steering))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            time.sleep(0.05)

    def _approach_with_retry(self, original_color=None):
        """
        Approach can with retry logic - back up incrementally if lost.
        Returns True if approach succeeded.
        """
        for retry in range(MAX_APPROACH_RETRIES):
            self.log(f"Approach attempt {retry + 1}/{MAX_APPROACH_RETRIES}")

            self.motor._init()
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)

            if self._approach_can(original_color):
                return True

            # Approach failed - back up incrementally
            self.log("Approach failed - backing up to re-detect")
            self.motor.stop()
            time.sleep(0.1)

            # Back up in increments until can detected
            target_name = f"{original_color}_can" if original_color else None
            total_backup = 0

            while total_backup < MAX_BACKUP_INCHES:
                try:
                    self.motor.move(-BACKUP_INCREMENT_INCHES)
                    total_backup += BACKUP_INCREMENT_INCHES
                except Exception as e:
                    self.log(f"Backup error: {e}")
                    break

                time.sleep(0.1)
                img, dets, _ = self.frame()

                # Look for can
                can = None
                if target_name:
                    for d in dets:
                        if d.is_can and d.class_name == target_name:
                            can = d
                            break
                if can is None:
                    can = get_best_can(dets)

                if can:
                    self.log(f"Re-detected can after {total_backup:.0f}in backup")
                    break
                else:
                    self.log(f"Backed up {total_backup:.0f}in - no can yet")

        return False

    # =========================================================================
    # BLUE BOUNDARY EXPLORATION - Approach edge without crossing
    # =========================================================================

    def _approach_blue_edge(self, blues):
        """
        Approach blue boundary to safe distance for edge exploration.
        Returns True if successfully approached edge.
        """
        if not blues:
            return False

        self.log("Approaching blue boundary edge...")
        self.motor._init()

        APPROACH_SPEED = 15
        TARGET_DISTANCE_M = BLUE_APPROACH_DISTANCE_INCHES / 39.37  # Convert to meters

        while True:
            if self.abort:
                self.motor.stop()
                return False

            img, _, blues = self.frame()
            if img is None or not blues:
                self.motor.stop()
                return True  # Lost blue, consider edge reached

            # Find nearest blue
            nearest_dist = min((b.depth_m for b in blues if b.depth_m > 0), default=999)

            if nearest_dist <= TARGET_DISTANCE_M:
                self.motor.stop()
                self.log(f"Reached blue edge at {nearest_dist*100:.0f}cm")
                return True

            if nearest_dist >= 999:
                self.motor.stop()
                return True

            # Drive forward slowly
            self.motor._raven.set_motor_speed_factor(self.motor._L, APPROACH_SPEED, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, APPROACH_SPEED, reverse=False)

            time.sleep(0.05)

    # =========================================================================
    # SCAN FOR CANS - Center, Left, Right pattern from tS
    # =========================================================================

    def _scan_fov(self, direction_name):
        """Scan current FOV for cans. Returns can if found, None otherwise."""
        self.log(f"Scanning {direction_name}...")

        for frame_num in range(15):  # Check multiple frames
            if self.abort:
                return None

            img, dets, blues = self.frame()

            # Check for cans with and without depth
            all_cans = [d for d in dets if d.is_can]
            cans_with_depth = [d for d in all_cans if d.depth_m > 0]

            # If cans detected but no depth, use highest confidence can
            if all_cans and not cans_with_depth:
                can = max(all_cans, key=lambda d: d.confidence)
                self.log(f"  {direction_name}: Can detected but depth=0 (conf={can.confidence:.2f})")
            else:
                can = get_best_can(dets)

            if can and can.confidence >= MIN_CONFIDENCE:
                # Check if blue blocks path
                blue_blocks = False
                if blues and can.depth_m > 0:
                    margin_m = BLUE_CROSSING_MARGIN_INCHES / 39.37
                    for b in blues:
                        if 0 < b.depth_m < (can.depth_m + margin_m):
                            blue_blocks = True
                            break

                if not blue_blocks:
                    self.can_color = can.class_name.replace('_can', '')
                    self.log(f"Found {can.class_name} ({direction_name})!")
                    return can

            time.sleep(0.03)

        return None

    def _quick_scan(self):
        """
        Quick scan: 30° left, then 60° right (to 30° right of center), then back to center.
        Faster than full _scan_environment() - use when robot is in roughly right area.
        Returns can if found, None otherwise.
        """
        # Scan current FOV first
        can = self._scan_fov("CENTER")
        if can:
            return can

        # Turn 30° LEFT and scan
        if not self.abort:
            self.log("Quick scan: 30 LEFT...")
            self.motor.stop()
            time.sleep(0.15)
            try:
                self.motor.turn(-30)
            except Exception as e:
                self.log(f"Turn error: {e}")
            time.sleep(0.15)

            can = self._scan_fov("LEFT")
            if can:
                return can

        # Turn 60° RIGHT (to 30° right of center) and scan
        if not self.abort:
            self.log("Quick scan: 60 RIGHT...")
            self.motor.stop()
            time.sleep(0.15)
            try:
                self.motor.turn(60)
            except Exception as e:
                self.log(f"Turn error: {e}")
            time.sleep(0.15)

            can = self._scan_fov("RIGHT")
            if can:
                return can

        # Return to CENTER
        if not self.abort:
            self.log("Quick scan: returning to center...")
            self.motor.stop()
            time.sleep(0.15)
            try:
                self.motor.turn(-30)
            except Exception as e:
                self.log(f"Turn error: {e}")
            time.sleep(0.15)

        return None

    def _scan_environment(self):
        """
        Scan environment using center/left/right pattern.
        Returns can if found, None otherwise.
        """
        # Scan CENTER
        can = self._scan_fov("CENTER")
        if can:
            return can

        # Turn LEFT and scan
        if not self.abort:
            self.log("Turning 45 LEFT to scan...")
            self.motor.stop()
            time.sleep(0.2)
            try:
                self.motor.turn(-45)
            except Exception as e:
                self.log(f"Turn error: {e}")
            time.sleep(0.2)

            can = self._scan_fov("LEFT")
            if can:
                return can

        # Turn RIGHT and scan (90 from left = 45 right of center)
        if not self.abort:
            self.log("Turning 90 RIGHT to scan...")
            self.motor.stop()
            time.sleep(0.2)
            try:
                self.motor.turn(90)
            except Exception as e:
                self.log(f"Turn error: {e}")
            time.sleep(0.2)

            can = self._scan_fov("RIGHT")
            if can:
                return can

        # Return to CENTER
        if not self.abort:
            self.log("Returning to center...")
            self.motor.stop()
            time.sleep(0.2)
            try:
                self.motor.turn(-45)
            except Exception as e:
                self.log(f"Turn error: {e}")
            time.sleep(0.2)

        return None

    # =========================================================================
    # CONTINUOUS SEARCH - Move while scanning with blue awareness
    # =========================================================================

    def _search_continuous(self, target_color=None, max_distance=70, fast_start=0):
        """
        Search while moving forward. Blue-aware.
        Returns (can, distance_traveled) or (None, distance).
        """
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)

        search_speed = MOVE_MAX_SPEED
        max_counts = max_distance * COUNTS_PER_INCH

        # Optional fast burst (no scanning)
        if fast_start > 0:
            self.log(f"Fast burst: {fast_start}in...")
            fast_counts = fast_start * COUNTS_PER_INCH

            while True:
                if self.abort:
                    self.motor.stop()
                    return None, 0

                left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
                right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
                avg_counts = (left_counts + right_counts) / 2

                if avg_counts >= fast_counts:
                    break

                self.motor.drive_forward_continuous(MOVE_MAX_SPEED, 0)
                time.sleep(0.01)

            self.log("Fast burst complete, now scanning...")
            # Reset encoders for scanning phase (like run_tests.py)
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)
            max_counts = (max_distance - fast_start) * COUNTS_PER_INCH

        # Main search loop
        consecutive_detections = 0
        required_consecutive = 2
        blue_edge_explored = False

        while True:
            if self.abort:
                self.motor.stop()
                return None, 0

            img, dets, blues = self.frame()

            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2
            distance_moved = avg_counts / COUNTS_PER_INCH

            # Display for debugging
            self._display_frame(img, dets, blues, f"SEARCH: {distance_moved:.0f}in")

            # Check max distance
            if avg_counts >= max_counts:
                self.motor.stop()
                self.log(f"Max search distance reached ({distance_moved:.1f}in)")
                return None, distance_moved

            # Blue boundary handling
            if blues:
                safe, nearest_blue = self.blue_safe(blues)

                if not safe:
                    self.motor.stop()

                    # Check if there's a can beyond blue (allow crossing)
                    can_beyond = None
                    for d in dets:
                        if d.is_can and d.depth_m > 0:
                            if target_color is None or target_color in d.class_name:
                                can_beyond = d
                                break

                    if can_beyond:
                        # Can found - allow crossing blue, DON'T reset consecutive_detections
                        # The normal can detection logic below will handle incrementing
                        self.log(f"Can found beyond blue - continuing pursuit")
                    elif not blue_edge_explored:
                        # No can - explore edge then turn
                        self.log(f"Blue boundary at {nearest_blue*100:.0f}cm - exploring edge")
                        self._approach_blue_edge(blues)

                        # Scan from edge
                        can = self._scan_environment()
                        if can:
                            return can, distance_moved

                        blue_edge_explored = True

                        # Turn and continue
                        self.log("No can at edge - turning 90...")
                        try:
                            self.motor.move(-6)
                            time.sleep(0.2)
                            self.motor.turn(90)
                            time.sleep(0.2)
                        except Exception as e:
                            self.log(f"Turn error: {e}")

                        # Reset encoders
                        self.motor._raven.set_motor_encoder(self.motor._L, 0)
                        self.motor._raven.set_motor_encoder(self.motor._R, 0)
                        blue_edge_explored = False
                        continue
                    else:
                        # Already explored - just turn
                        self.log("Blue again - turning 90...")
                        try:
                            self.motor.move(-6)
                            time.sleep(0.2)
                            self.motor.turn(90)
                        except Exception as e:
                            self.log(f"Turn error: {e}")
                        self.motor._raven.set_motor_encoder(self.motor._L, 0)
                        self.motor._raven.set_motor_encoder(self.motor._R, 0)
                        continue

            # Look for cans
            if img is not None and dets:
                can = None

                # First, check if ANY cans are detected (for debugging)
                all_cans = [d for d in dets if d.is_can]
                cans_with_depth = [d for d in all_cans if d.depth_m > 0]

                # Log detection status periodically
                if all_cans and not cans_with_depth:
                    # Cans detected but no valid depth - this is the bug!
                    self.log(f"WARNING: {len(all_cans)} can(s) detected but depth=0! Using fallback...")
                    # Use the can with highest confidence even without depth
                    can = max(all_cans, key=lambda d: d.confidence)
                elif target_color:
                    target_name = f"{target_color}_can"
                    for d in dets:
                        if d.is_can and d.class_name == target_name and d.depth_m > 0:
                            can = d
                            break
                else:
                    can = get_best_can(dets)

                if can and can.confidence >= MIN_CONFIDENCE:
                    # Check blue blocking (only if we have valid depth)
                    blue_blocks = False
                    if can.depth_m > 0:
                        margin_m = BLUE_CROSSING_MARGIN_INCHES / 39.37
                        if blues:
                            for b in blues:
                                if 0 < b.depth_m < (can.depth_m + margin_m):
                                    blue_blocks = True
                                    break
                    # If no depth, can't check blue blocking - assume safe

                    if not blue_blocks:
                        consecutive_detections += 1

                        if consecutive_detections >= required_consecutive:
                            if not self.can_color:
                                self.can_color = can.class_name.replace('_can', '')
                            self.motor.stop()
                            depth_info = f"{can.depth_m*100:.0f}cm" if can.depth_m > 0 else "no depth"
                            self.log(f"LOCKED ON: {can.class_name} at {distance_moved:.1f}in ({depth_info})!")
                            return can, distance_moved
                    else:
                        consecutive_detections = 0
                else:
                    consecutive_detections = 0
            else:
                consecutive_detections = 0

            # Continue moving
            self.motor.drive_forward_continuous(search_speed, 0)
            time.sleep(0.02)

    # =========================================================================
    # ZONE NAVIGATION - Turn 180 and find matching zone
    # =========================================================================

    def _navigate_to_zone(self):
        """
        Navigate to zone matching current can color.
        Returns True if zone reached.
        """
        color = self.can_color
        if not color:
            color = 'green'
            self.log("No can color - defaulting to green")

        zone_name = f"{color}_zone"
        self.log(f"Navigating to {zone_name}")

        # Turn 180 (zones typically behind)
        self.motor.stop()
        time.sleep(0.3)

        self.log("Turning 180 to face zone...")
        try:
            self.motor.turn(180)
        except Exception as e:
            self.log(f"Turn error: {e}")
            return False

        time.sleep(0.3)

        # Search for zone while moving
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)

        search_speed = MOVE_MAX_SPEED
        max_counts = 60 * COUNTS_PER_INCH

        consecutive_detections = 0
        zone_found = None

        while True:
            if self.abort:
                self.motor.stop()
                return False

            img, dets, blues = self.frame()

            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2

            if avg_counts >= max_counts:
                self.motor.stop()
                self.log("Max zone search distance - depositing here")
                return True  # Deposit wherever we are

            # Blue safety
            if blues:
                safe, _ = self.blue_safe(blues)
                if not safe:
                    self.motor.stop()
                    self.log("Blue boundary - depositing here")
                    return True  # Deposit before crossing

            # Look for zone
            if img is not None and dets:
                zones = [d for d in dets if d.is_zone and d.class_name == zone_name and d.depth_m > 0]

                if zones:
                    consecutive_detections += 1

                    if consecutive_detections >= 2:
                        zone_found = min(zones, key=lambda z: z.depth_m)
                        self.motor.stop()
                        self.log(f"Zone found!")
                        break
                else:
                    consecutive_detections = 0
            else:
                consecutive_detections = 0

            self.motor.drive_forward_continuous(search_speed, 0)
            time.sleep(0.02)

        # Approach zone using visual servo
        if zone_found:
            return self._approach_zone(zone_found, color)

        return True

    def _approach_zone(self, zone, color):
        """Visual servo approach to zone center."""
        STEERING_KP = 0.10
        MAX_STEERING = 8
        DRIVE_SPEED = 20
        MIN_DRIVE_SPEED = 12
        TARGET_DISTANCE = 3.0  # Stop 3 inches inside zone

        self.motor._init()

        while True:
            if self.abort:
                self.motor.stop()
                return False

            img, dets, blues = self.frame()
            if img is None:
                self.motor.stop()
                return True

            # Find zone
            zone = None
            target_name = f"{color}_zone"
            for d in dets:
                if d.is_zone and d.class_name == target_name and d.depth_m > 0:
                    zone = d
                    break

            if zone is None:
                self.motor.stop()
                self.log("Lost zone - depositing here")
                return True

            # Blue safety
            if blues:
                safe, _ = self.blue_safe(blues)
                if not safe:
                    self.motor.stop()
                    return True

            # Calculate distance
            depth_m = zone.depth_m
            horiz_cm = get_horizontal_distance(depth_m * 100)
            horiz_in = horiz_cm / 2.54
            robot_front_in = horiz_in - CAMERA_TO_FRONT_OFFSET_INCHES

            # Check if close enough
            if robot_front_in <= TARGET_DISTANCE:
                self.motor.stop()
                self.log(f"Arrived at zone ({robot_front_in:.1f}in)")
                return True

            # Visual steering
            x_offset = zone.center[0] - FRAME_WIDTH // 2
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

            error = robot_front_in - TARGET_DISTANCE
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error * 2))

            left_speed = max(0, min(100, base_speed - steering))
            right_speed = max(0, min(100, base_speed + steering))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            time.sleep(0.05)

    # =========================================================================
    # STACKING SEQUENCE - Drop, lower, grab with verification
    # =========================================================================

    def _stack_can(self):
        """
        Drop held can onto target, lower, grab stack.
        Returns True if stacking succeeded.
        """
        self.log("STACKING: Dropping held can...")

        # DROP
        self._safe_claw_open()
        time.sleep(0.3)

        # LOWER
        self.log("STACKING: Lowering claw...")
        self.motor.stop()
        time.sleep(0.2)
        if not self.motor.lift_down():
            self.log("Lift down failed!")
            return False
        time.sleep(0.3)

        # GRAB
        self.log("STACKING: Grabbing stack...")
        self._safe_claw_close()

        # Basic verification - we can't truly verify stack alignment
        # but we can check if something is in claw
        if not self._verify_grab():
            self.log("Stack grab verification uncertain")
            self.stack_failures += 1

        self.cans_collected += 1
        self.log(f"Stack grab complete ({self.cans_collected} cans)")

        # LIFT again
        self.log("STACKING: Lifting stack...")
        time.sleep(0.3)
        if not self.motor.lift_up():
            self.log("Lift up failed!")
            return False

        time.sleep(0.3)
        return True

    # =========================================================================
    # MAIN AUTONOMOUS SEQUENCE
    # =========================================================================

    def run(self):
        """
        Main competition autonomous sequence.
        Adaptive: starts with multi-can stacking, falls back to single-can mode.
        """
        print("\n" + "="*60)
        print("=== FINAL AUTONOMOUS MODE ===")
        print("="*60)

        self.abort = False
        self.cans_collected = 0
        self.stack_failures = 0
        self.single_can_mode = False
        run_number = 1
        total_deposited = 0

        # Ensure claw is open at start
        self.log("Initializing - opening claw...")
        self._safe_claw_open()

        while not self.abort:
            print(f"\n{'='*50}")
            print(f"  RUN #{run_number} | Deposited: {total_deposited} | Mode: {'SINGLE' if self.single_can_mode else 'STACK'}")
            print(f"{'='*50}")

            self.can_color = None
            self.cans_collected = 0

            # =========================================================
            # PHASE 1: SEARCH FOR CAN
            # =========================================================
            can_found = None

            if run_number == 1:
                # First run: Fast burst with retry turns (matching tS pattern)
                self.log("Run #1: Fast search with retry...")
                MAX_SEARCH_RETRIES = 3

                for search_attempt in range(MAX_SEARCH_RETRIES + 1):
                    if self.abort:
                        break

                    can_found, _ = self._search_continuous(
                        target_color=None,
                        max_distance=70,
                        fast_start=FAST_START_INCHES if search_attempt == 0 else 0
                    )

                    if can_found:
                        break

                    # Try quick scan (30° left/right) before big 90° turn
                    self.log("No can in FOV - trying quick scan...")
                    can_found = self._quick_scan()
                    if can_found:
                        break

                    if search_attempt < MAX_SEARCH_RETRIES:
                        self.log(f"Quick scan failed, turning 90 (attempt {search_attempt + 1}/{MAX_SEARCH_RETRIES})...")
                        self.motor.stop()
                        time.sleep(0.2)
                        try:
                            self.motor.turn(90)
                        except Exception as e:
                            self.log(f"Turn error: {e}")
                        time.sleep(0.3)
            else:
                # Subsequent runs: scan environment first
                self.log(f"Run #{run_number}: Scanning environment...")
                can_found = self._scan_environment()

                if not can_found and not self.abort:
                    # Drive forward and search
                    self.log("Driving forward 15in to search...")
                    try:
                        self.motor.move(15)
                    except Exception as e:
                        self.log(f"Move error: {e}")
                    time.sleep(0.2)

                    can_found, _ = self._search_continuous(
                        target_color=None,
                        max_distance=40,
                        fast_start=0
                    )

            if can_found is None:
                self.log("No more cans found - ending autonomous")
                break

            # =========================================================
            # PHASE 2: APPROACH AND GRAB
            # =========================================================
            self.log(f"Approaching {self.can_color} can...")

            if not self._approach_with_retry(self.can_color):
                self.log("Approach failed - skipping to next search")
                run_number += 1
                continue

            # GRAB
            self.log("Grabbing can...")
            self._safe_claw_close()

            if not self._verify_grab():
                self.log("Grab failed - skipping to next search")
                run_number += 1
                continue

            self.cans_collected = 1
            self.log(f"Grabbed {self.can_color} can!")

            # =========================================================
            # PHASE 3: MULTI-CAN STACKING (if not in single-can mode)
            # =========================================================
            if not self.single_can_mode and self.cans_collected < MAX_CANS_TO_COLLECT:
                # Lift first can
                self.log("Lifting can for stacking...")
                self.motor.stop()
                time.sleep(0.3)
                if not self.motor.lift_up():
                    self.log("Lift failed - depositing single can")
                else:
                    # Search for more same-color cans
                    while self.cans_collected < MAX_CANS_TO_COLLECT and not self.abort:
                        self.log(f"Searching for more {self.can_color} cans...")

                        # Back up and turn to search
                        self.motor.stop()
                        time.sleep(0.2)
                        try:
                            self.motor.move(-18)
                            time.sleep(0.2)
                            self.motor.turn(180)
                        except Exception as e:
                            self.log(f"Move/turn error: {e}")
                            break
                        time.sleep(0.3)

                        # Search for same-color can
                        can, _ = self._search_continuous(
                            target_color=self.can_color,
                            max_distance=70,
                            fast_start=0
                        )

                        if can is None:
                            self.log(f"No more {self.can_color} cans - proceeding to zone")
                            break

                        # Approach
                        if not self._approach_with_retry(self.can_color):
                            self.log("Approach failed - proceeding to zone")
                            break

                        # Stack
                        if not self._stack_can():
                            self.log("Stacking failed")
                            self.stack_failures += 1

                            # Check if should switch to single-can mode
                            if self.stack_failures >= MAX_STACK_FAILURES:
                                self.log("Too many stack failures - switching to single-can mode")
                                self.single_can_mode = True
                            break

            # =========================================================
            # PHASE 4: NAVIGATE TO ZONE
            # =========================================================
            self.log(f"Navigating to {self.can_color}_zone with {self.cans_collected} can(s)...")

            zone_success = self._navigate_to_zone()

            if not zone_success:
                self.log("Zone navigation failed - depositing here")

            # =========================================================
            # PHASE 5: DEPOSIT
            # =========================================================
            # Lower if lifted
            if self.motor._lift_up:
                self.log("Lowering claw for deposit...")
                self.motor.lift_down()
                time.sleep(0.3)

            # Release
            self.log("Depositing can(s)...")
            self._safe_claw_open()

            total_deposited += self.cans_collected
            self.log(f"Deposited {self.cans_collected} can(s)! (Total: {total_deposited})")

            # Back up far to avoid knocking over stack
            self.log(f"Backing up {BACKUP_AFTER_DEPOSIT_INCHES}in...")
            try:
                self.motor.move(-BACKUP_AFTER_DEPOSIT_INCHES)
            except Exception as e:
                self.log(f"Backup error: {e}")
            time.sleep(0.3)

            # Turn 180 for next run
            self.log("Turning 180 for next run...")
            try:
                self.motor.turn(180)
            except Exception as e:
                self.log(f"Turn error: {e}")
            time.sleep(0.3)

            run_number += 1

        # Clean up
        self.motor.stop()

        print(f"\n{'='*60}")
        print(f"  AUTONOMOUS COMPLETE!")
        print(f"  Total cans deposited: {total_deposited}")
        print(f"  Total runs: {run_number - 1}")
        print(f"  Mode at end: {'SINGLE' if self.single_can_mode else 'STACK'}")
        print(f"{'='*60}")

        return total_deposited > 0


class TestRunner:
    """Minimal test runner for final autonomous."""

    def __init__(self):
        self.auto = FinalAutonomous()

    def run(self):
        print("Initializing camera...")
        self.auto.cam.start()

        print("Warming up camera...")
        for i in range(10):
            img, _ = self.auto.cam.get_frames()
            if img is not None:
                print(f"  Frame {i+1}/10 received")
            time.sleep(0.1)
        print("Camera ready!\n")

        cv2.namedWindow('Final')
        fps, fc, ft = 0, 0, time.time()

        try:
            while True:
                img, dets, blues = self.auto.frame()
                if img is None:
                    time.sleep(0.1)
                    continue

                fc += 1
                if time.time() - ft >= 1:
                    fps, fc, ft = fc, 0, time.time()

                # Draw
                disp = self.auto.yolo.draw(img.copy())
                disp = self.auto.hsv.draw(disp)

                # Status bar
                cv2.rectangle(disp, (0, 0), (640, 30), (40, 40, 40), -1)
                cv2.putText(disp, f"FPS:{fps} | YOLO:{len(dets)} | Blue:{len(blues)}",
                           (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                # Instructions
                cv2.rectangle(disp, (400, 35), (635, 100), (30, 30, 30), -1)
                cv2.putText(disp, "[F] FINAL AUTONOMOUS", (405, 55),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(disp, "[ESC] Abort | [Q] Quit", (405, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

                # Status
                if self.auto.status:
                    cv2.putText(disp, self.auto.status, (10, 460),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                cv2.imshow('Final', disp)

                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'):
                    break
                elif k == 27:  # ESC
                    self.auto.abort = True
                elif k == ord('f') or k == ord('F'):
                    self.auto.run()

        finally:
            self.auto.motor.stop()
            self.auto.cam.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    TestRunner().run()
