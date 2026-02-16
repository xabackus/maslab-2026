"""
MASLAB 2026 Final Competition Autonomous

TWO OPERATING MODES:

1. STACKING MODE (3-Can Stacking) - Uses lift motor
    CAN 1: Search > Approach > Grab > Backup > Lift
    CAN 2: Search (same color) > Approach > Stack > Backup > Lift
    CAN 3: Search (same color) > Approach > Stack
    THEN:  Navigate to zone > Deposit

2. SIMPLE MODE (No Stacking) - No lift motor needed!
    For each can: Search > Approach > Grab > Backup > Zone > Deposit
    Repeat until time runs out
    Supports color priority (e.g., yellow first for more points)

Key Features:
    Visual steering with YOLO detection
    Blind drive (7.48in) when can enters camera blind spot (<35cm)
    Blue boundary safety (stop at 30cm, can cross 12in when chasing)
    Grab verification
    Voltage recovery for claw operations
    Color priority option (yellow > green > red, configurable)

Controls:
    [F] Full auto (3-can stacking mode)
    [N] Simple mode (no stacking - for when lift doesn't work)
    [Y] Simple mode with YELLOW priority
    [S] Single-can test (one can only)
    [1-8] Phase unit tests
    [C] Claw calibration
    [L] Lift motor test
    [ESC] Abort
    [Q] Quit

All constants tunable via log.txt
"""

import cv2
import time
import math
import numpy as np
from config import (
    FRAME_WIDTH, ANGLE,
    MOVE_MAX_SPEED, WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV, HEADING_KP,
    BLIND_SPOT_DEPTH_CM, FAST_APPROACH_THRESHOLD_CM,
    SLOW_APPROACH_SPEED, FAST_APPROACH_SPEED, BLIND_DRIVE_SPEED,
    LOST_CAN_BLIND_DRIVE_INCHES, BLUE_CROSSING_MARGIN_INCHES, BLUE_SAFETY_DISTANCE_M,
    FAST_START_INCHES, SEARCH_FORWARD_INCHES, SEARCH_FORWARD_INCHES_SUBSEQUENT,
    MAX_CANS_TO_COLLECT, SEARCH_TIMEOUT_SEC,
    BACKUP_AFTER_GRAB_INCHES, BACKUP_AFTER_DEPOSIT_INCHES, STACK_BACKUP_INCHES,
    CAMERA_TO_FRONT_OFFSET_INCHES,
)
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from motor import Motor
from claw import Claw

# =============================================================================
# COMPUTED CONSTANTS (derived from config values)
# =============================================================================
COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_horizontal_distance(depth_cm):
    """
    Convert depth from camera to horizontal distance on ground.

    The camera is tilted down at ANGLE degrees from horizontal.
    Depth reading is along the camera's line of sight.
    Horizontal distance = depth * cos(angle)

    Example: Camera at 58.5° tilt, depth=100cm
             horizontal = 100 * cos(58.5°) = 52.4cm
    """
    angle_rad = math.radians(ANGLE)
    horizontal_cm = depth_cm * math.cos(angle_rad)
    return horizontal_cm


def get_best_can(dets):
    """
    Find the best (closest) can from detections.
    Returns the detection object or None.
    """
    cans = [d for d in dets if d.is_can and d.depth_m > 0]
    if not cans:
        return None
    return min(cans, key=lambda d: d.depth_m)


def blue_safe(blues):
    """
    Check if blue boundaries are at safe distance.
    Returns (is_safe, nearest_blue_m).

    Uses BLUE_SAFETY_DISTANCE_M from config (default 0.3m = 30cm)
    """
    if not blues:
        return True, None
    nearest = min(blues, key=lambda b: b.depth_m if b.depth_m > 0 else 999)
    if nearest.depth_m > 0:
        is_safe = nearest.depth_m > BLUE_SAFETY_DISTANCE_M
        return is_safe, nearest.depth_m
    return True, None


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
        self.cans_collected = 0
        self.stack_failures = 0

        # Locked can info (saved from survey)
        self.locked_can_color = None  # Color of the can we're pursuing (green/red/yellow)
        self.locked_can_depth_cm = None  # Last known depth
        self.locked_can_x_offset = None  # Last known x offset from center

        # Survey data (latest)
        self.last_survey = None  # Stores latest survey results

    def log(self, msg, level="INFO"):
        """Log message with timestamp and level."""
        timestamp = time.strftime('%H:%M:%S.') + f"{int(time.time() * 1000) % 1000:03d}"
        color_info = f" [CAN:{self.locked_can_color or 'none'}]" if self.locked_can_color else ""
        print(f"  [{timestamp}] [{level}]{color_info} {msg}")
        self.status = msg

    def log_state(self):
        """Log current state for debugging."""
        self.log(f"STATE: cans_collected={self.cans_collected}, "
                 f"locked_color={self.locked_can_color}, "
                 f"locked_depth={self.locked_can_depth_cm}cm, "
                 f"claw_pos={self.claw.position}, "
                 f"lift_up={self.motor._lift_up}", level="STATE")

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

    def _log_encoders(self, label=""):
        """Log current encoder values."""
        try:
            self.motor._init()
            left = self.motor._raven.get_motor_encoder(self.motor._L)
            right = self.motor._raven.get_motor_encoder(self.motor._R)
            left_in = left / COUNTS_PER_INCH
            right_in = right / COUNTS_PER_INCH
            diff = right - left
            self.log(f"ENC[{label}]: L={left}({left_in:.1f}in) R={right}({right_in:.1f}in) diff={diff}")
            return left, right
        except Exception as e:
            self.log(f"ENC[{label}]: Error reading - {e}")
            return 0, 0

    def _reset_encoders(self, label=""):
        """Reset encoders and log."""
        try:
            self.motor._init()
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)
            self.log(f"ENC[{label}]: Reset to 0")
        except Exception as e:
            self.log(f"ENC[{label}]: Reset error - {e}")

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
    # SURVEY MODE - Look around and understand surroundings
    # =========================================================================

    def _survey(self, forward_inches=0, target_color=None):
        """
        Survey surroundings: look right 20°, left 20°, return to center.
        Saves locked can info to self.locked_can_* variables.

        Args:
            forward_inches: How far to move forward after looking (default 0)
            target_color: If set, prefer cans of this color

        Returns:
            dict with 'all_cans', 'all_zones', 'all_blues', 'best_can', etc.
        """
        self.log("=" * 50, level="SURVEY")
        self.log("SURVEY: Starting 20° left/right scan...", level="SURVEY")
        self.log(f"SURVEY: target_color={target_color or 'any'}", level="SURVEY")
        self.motor.stop()
        time.sleep(0.2)
        self._reset_encoders("SURVEY_START")

        survey_data = {
            'directions': {},
            'all_cans': [],
            'all_zones': [],
            'all_blues': [],
            'best_can': None,
            'nearest_zone': None,
            'nearest_blue': None
        }

        # Sequence: right 20° -> left 40° (to left 20°) -> right 20° (back to center)
        movements = [
            (20, 'right_20'),
            (-40, 'left_20'),
            (20, 'center'),
        ]

        for turn_deg, direction_name in movements:
            if self.abort:
                break

            if turn_deg != 0:
                self.log(f"SURVEY: Turning {turn_deg:+d}° to {direction_name}...", level="SURVEY")
                self._log_encoders(f"BEFORE_TURN_{direction_name}")
                try:
                    self.motor.turn(turn_deg)
                except Exception as e:
                    self.log(f"SURVEY: Turn error: {e}", level="ERROR")
                    continue
                self._log_encoders(f"AFTER_TURN_{direction_name}")
                time.sleep(0.2)

            # Get multiple frames for stability
            img, dets, blues = self.frame()
            if img is None:
                self.log(f"SURVEY: No frame at {direction_name}", level="WARN")
                continue

            self._display_frame(img, dets, blues, f"SURVEY: {direction_name}")

            direction_data = {'cans': [], 'zones': [], 'blues': []}

            # Process cans - log each one found
            for d in dets:
                if d.is_can and d.depth_m > 0:
                    can_info = {
                        'color': d.class_name.replace('_can', ''),
                        'class_name': d.class_name,
                        'depth_cm': d.depth_m * 100,
                        'depth_in': d.depth_m * 39.37,
                        'confidence': d.confidence,
                        'x_offset': d.center[0] - FRAME_WIDTH // 2,
                        'direction': direction_name,
                        'bbox': d.box
                    }
                    direction_data['cans'].append(can_info)
                    survey_data['all_cans'].append(can_info)
                    self.log(f"  CAN: {can_info['color']} @ {can_info['depth_cm']:.0f}cm "
                             f"({can_info['depth_in']:.1f}in) x_off={can_info['x_offset']:+d}px "
                             f"conf={can_info['confidence']:.2f}", level="DETECT")

            # Process zones - log each one found
            for d in dets:
                if d.is_zone and d.depth_m > 0:
                    zone_info = {
                        'color': d.class_name.replace('_zone', ''),
                        'class_name': d.class_name,
                        'depth_cm': d.depth_m * 100,
                        'depth_in': d.depth_m * 39.37,
                        'confidence': d.confidence,
                        'x_offset': d.center[0] - FRAME_WIDTH // 2,
                        'direction': direction_name
                    }
                    direction_data['zones'].append(zone_info)
                    survey_data['all_zones'].append(zone_info)
                    self.log(f"  ZONE: {zone_info['color']} @ {zone_info['depth_cm']:.0f}cm "
                             f"x_off={zone_info['x_offset']:+d}px", level="DETECT")

            # Process blues - log each one found
            for b in blues:
                if b.depth_m > 0:
                    blue_info = {
                        'depth_cm': b.depth_m * 100,
                        'depth_in': b.depth_m * 39.37,
                        'direction': direction_name
                    }
                    direction_data['blues'].append(blue_info)
                    survey_data['all_blues'].append(blue_info)
                    self.log(f"  BLUE: @ {blue_info['depth_cm']:.0f}cm ({blue_info['depth_in']:.1f}in)",
                             level="DETECT")

            survey_data['directions'][direction_name] = direction_data

            # Summary for this direction
            n_cans = len(direction_data['cans'])
            n_zones = len(direction_data['zones'])
            n_blues = len(direction_data['blues'])
            self.log(f"SURVEY [{direction_name}]: {n_cans} cans, {n_zones} zones, {n_blues} blues", level="SURVEY")

        # Move forward if requested
        if forward_inches > 0:
            self.log(f"SURVEY: Moving forward {forward_inches}in...", level="SURVEY")
            self._reset_encoders("SURVEY_FORWARD")
            try:
                self.motor.move(forward_inches)
            except Exception as e:
                self.log(f"SURVEY: Forward move error: {e}", level="ERROR")
            self._log_encoders("SURVEY_FORWARD_END")
            time.sleep(0.2)

        # Find best can (prefer target_color if set, else closest)
        if survey_data['all_cans']:
            candidates = survey_data['all_cans']
            if target_color:
                color_matches = [c for c in candidates if c['color'] == target_color]
                if color_matches:
                    candidates = color_matches
                    self.log(f"SURVEY: Found {len(color_matches)} {target_color} cans", level="SURVEY")

            best = min(candidates, key=lambda c: c['depth_cm'])
            survey_data['best_can'] = best

            # SAVE LOCKED CAN INFO
            self.locked_can_color = best['color']
            self.locked_can_depth_cm = best['depth_cm']
            self.locked_can_x_offset = best['x_offset']

            self.log("=" * 50, level="LOCK")
            self.log(f"LOCKED ON: {best['color'].upper()} CAN", level="LOCK")
            self.log(f"  Distance: {best['depth_cm']:.0f}cm ({best['depth_in']:.1f}in)", level="LOCK")
            self.log(f"  X offset: {best['x_offset']:+d}px", level="LOCK")
            self.log(f"  Direction: {best['direction']}", level="LOCK")
            self.log(f"  Confidence: {best['confidence']:.2f}", level="LOCK")
            self.log("=" * 50, level="LOCK")

        # Find nearest zone (prefer matching color)
        if survey_data['all_zones']:
            candidates = survey_data['all_zones']
            if self.locked_can_color:
                color_matches = [z for z in candidates if z['color'] == self.locked_can_color]
                if color_matches:
                    candidates = color_matches
            nearest = min(candidates, key=lambda z: z['depth_cm'])
            survey_data['nearest_zone'] = nearest
            self.log(f"SURVEY: Nearest zone = {nearest['color']} @ {nearest['depth_cm']:.0f}cm", level="SURVEY")

        # Find nearest blue
        if survey_data['all_blues']:
            nearest = min(survey_data['all_blues'], key=lambda b: b['depth_cm'])
            survey_data['nearest_blue'] = nearest
            self.log(f"SURVEY: Nearest blue @ {nearest['depth_cm']:.0f}cm", level="SURVEY")

        # Save latest survey
        self.last_survey = survey_data

        self._log_encoders("SURVEY_END")
        self.log(f"SURVEY COMPLETE: {len(survey_data['all_cans'])} cans, "
                 f"{len(survey_data['all_zones'])} zones, {len(survey_data['all_blues'])} blues", level="SURVEY")
        self.log("=" * 50, level="SURVEY")

        return survey_data

    def _turn_to_target(self, survey_data, target_type='can', target_color=None):
        """
        Turn toward a target found in survey.
        Returns detection if found after turning, None otherwise.
        """
        if target_type == 'can':
            candidates = survey_data['all_cans']
            if target_color:
                candidates = [c for c in candidates if c['color'] == target_color]
            if not candidates:
                self.log(f"No {target_color or ''} can in survey")
                return None
            target = min(candidates, key=lambda c: c['depth_cm'])
        else:
            candidates = survey_data['all_zones']
            if target_color:
                candidates = [z for z in candidates if z['color'] == target_color]
            if not candidates:
                self.log(f"No {target_color or ''} zone in survey")
                return None
            target = min(candidates, key=lambda z: z['depth_cm'])

        # Turn based on direction
        direction = target['direction']
        if direction == 'right_20':
            turn_angle = 20
        elif direction == 'left_20':
            turn_angle = -20
        else:
            turn_angle = 0

        if turn_angle != 0:
            self.log(f"Turning {turn_angle:+d}° toward {target_type} ({direction})...")
            self._log_encoders("BEFORE_TURN_TO_TARGET")
            try:
                self.motor.turn(turn_angle)
            except Exception as e:
                self.log(f"Turn error: {e}")
                return None
            self._log_encoders("AFTER_TURN_TO_TARGET")
            time.sleep(0.2)

        # Re-detect (survey data is stale after turn)
        if target_type == 'can':
            return self._align_to_can(target_color)
        else:
            img, dets, _ = self.frame()
            if img is None:
                return None
            zone_name = f"{target_color}_zone" if target_color else None
            for d in dets:
                if d.is_zone and d.depth_m > 0:
                    if zone_name is None or d.class_name == zone_name:
                        return d
            return None

    # =========================================================================
    # CAN ALIGNMENT - Turn to center can in frame
    # =========================================================================

    def _align_to_can(self, target_color=None):
        """
        Turn to align robot so can is centered in frame.
        Uses small turns until can center is within tolerance.

        Args:
            target_color: Optional color filter (e.g., 'green')

        Returns:
            can detection if aligned, None if no can found
        """
        self.log("ALIGN: Centering can in frame...")
        self._reset_encoders("ALIGN_START")
        CENTER_TOLERANCE = 40  # pixels from center
        MAX_ATTEMPTS = 10

        for attempt in range(MAX_ATTEMPTS):
            img, dets, blues = self.frame()
            if img is None:
                return None

            # Find can
            can = None
            for d in dets:
                if d.is_can and d.depth_m > 0:
                    if target_color is None or d.class_name == f"{target_color}_can":
                        can = d
                        break

            if can is None:
                can = get_best_can(dets)

            if can is None:
                self.log("ALIGN: No can detected")
                return None

            # Check offset from center
            x_offset = can.center[0] - FRAME_WIDTH // 2

            if abs(x_offset) <= CENTER_TOLERANCE:
                self._log_encoders("ALIGN_DONE")
                self.log(f"ALIGN: Can centered (offset {x_offset:+d}px)")
                return can

            # Calculate turn angle (~0.1 degrees per pixel is rough estimate)
            # Negative offset = can is left = turn left (negative angle)
            turn_deg = -x_offset * 0.05  # Small turns
            turn_deg = max(-15, min(15, turn_deg))  # Clamp

            self.log(f"ALIGN: Can at {x_offset:+d}px, turning {turn_deg:+.1f}°...")
            try:
                self.motor.turn(turn_deg)
                time.sleep(0.15)
            except Exception as e:
                self.log(f"ALIGN: Turn error: {e}")
                return None

        self.log("ALIGN: Max attempts reached")
        return None

    def _approach_unified(self, target_color=None, for_stacking=False):
        """
        UNIFIED APPROACH: Align → Fast/Slow visual drive → Blind finish

        Speed based on distance:
          - Far (>40cm):  FAST speed (60) with visual steering
          - Close (<40cm): SLOW speed (20) with visual steering
          - Blind (<35cm): Fixed 7.48in blind drive

        Args:
            target_color: Prefer cans of this color (usually self.locked_can_color)
            for_stacking: If True, skip the fast approach (already close from backup)

        Returns:
            True if approach succeeded, False otherwise
        """
        self.log("=" * 50, level="APPROACH")
        self.log(f"APPROACH: Starting unified approach", level="APPROACH")
        self.log(f"  target_color: {target_color or 'any'}", level="APPROACH")
        self.log(f"  for_stacking: {for_stacking}", level="APPROACH")
        self.log(f"  FAST threshold: >{FAST_APPROACH_THRESHOLD_CM}cm → speed {FAST_APPROACH_SPEED}", level="APPROACH")
        self.log(f"  SLOW threshold: <{FAST_APPROACH_THRESHOLD_CM}cm → speed {SLOW_APPROACH_SPEED}", level="APPROACH")
        self.log(f"  BLIND threshold: <{BLIND_SPOT_DEPTH_CM}cm → {LOST_CAN_BLIND_DRIVE_INCHES}in", level="APPROACH")
        self.log("=" * 50, level="APPROACH")

        # Constants
        STEERING_KP = 0.10
        MAX_STEERING = 8
        MAX_LOST_FRAMES = 5
        
        # Encoder correction constants (gentler than blind drive to let visual steering dominate)
        VISUAL_HEADING_KP = 0.01
        MAX_ENCODER_CORRECTION = 3

        # Step 1: Align to can
        self.log("APPROACH STEP 1: Aligning to can...", level="APPROACH")
        can = self._align_to_can(target_color)
        if can is None:
            self.log("APPROACH: Align FAILED - no can found", level="ERROR")
            return False

        depth_cm = can.depth_m * 100
        self.log(f"APPROACH: Aligned! Can at {depth_cm:.0f}cm ({depth_cm/2.54:.1f}in)", level="APPROACH")
        self.log_state()

        # Step 2: Check blue blocking
        self.log("APPROACH STEP 2: Checking blue blocking...", level="APPROACH")
        img, dets, blues = self.frame()
        if blues:
            blind_m = LOST_CAN_BLIND_DRIVE_INCHES / 39.37
            margin_m = BLUE_CROSSING_MARGIN_INCHES / 39.37
            for b in blues:
                if 0 < b.depth_m:
                    total_travel = can.depth_m + blind_m
                    allowed = b.depth_m + margin_m
                    self.log(f"  Blue @ {b.depth_m*100:.0f}cm, allowed travel: {allowed*100:.0f}cm", level="APPROACH")
                    if total_travel > allowed:
                        self.log(f"APPROACH: BLOCKED by blue! travel={total_travel*100:.0f}cm > allowed={allowed*100:.0f}cm", level="ERROR")
                        return False
        self.log("APPROACH: No blue blocking", level="APPROACH")

        # Step 3: Visual approach loop
        self.log("APPROACH STEP 3: Starting visual approach loop...", level="APPROACH")
        self.motor._init()
        self._reset_encoders("APPROACH_START")

        lost_frames = 0
        loop_count = 0

        while True:
            loop_count += 1
            if self.abort:
                self.motor.stop()
                self.log("APPROACH: Aborted by user", level="WARN")
                return False

            img, dets, blues = self.frame()
            if img is None:
                self.motor.stop()
                self.log("APPROACH: No frame!", level="ERROR")
                return False

            self._display_frame(img, dets, blues, f"APPROACH loop {loop_count}")

            # Find can (prefer target color)
            can = None
            if target_color:
                for d in dets:
                    if d.is_can and target_color in d.class_name and d.depth_m > 0:
                        can = d
                        break
            if can is None:
                can = get_best_can(dets)

            # Handle lost can
            if can is None or can.depth_m <= 0:
                lost_frames += 1
                self.log(f"APPROACH: Can lost frame {lost_frames}/{MAX_LOST_FRAMES}", level="WARN")
                if lost_frames >= MAX_LOST_FRAMES:
                    self.motor.stop()
                    self.log("APPROACH: Can lost - triggering BLIND DRIVE", level="APPROACH")
                    self._log_encoders("BEFORE_LOST_BLIND")
                    return self._do_blind_drive(LOST_CAN_BLIND_DRIVE_INCHES)
                time.sleep(0.03)
                continue

            lost_frames = 0
            depth_cm = can.depth_m * 100
            depth_in = depth_cm / 2.54
            x_offset = can.center[0] - FRAME_WIDTH // 2

            # Update locked can info
            self.locked_can_depth_cm = depth_cm
            self.locked_can_x_offset = x_offset

            # Check if at blind spot threshold
            if depth_cm <= BLIND_SPOT_DEPTH_CM:
                # ENSURE CENTERED before blind finish
                BLIND_CENTER_TOLERANCE = 40  # pixels
                if abs(x_offset) > BLIND_CENTER_TOLERANCE:
                    # Not centered enough - keep steering, don't go blind yet
                    self.log(f"APPROACH: Near blind spot but not centered (offset={x_offset:+d}px), adjusting...", level="APPROACH")
                    # Continue the loop to steer more
                    steering = -x_offset * STEERING_KP
                    steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
                    left_speed = max(0, min(100, SLOW_APPROACH_SPEED - steering))
                    right_speed = max(0, min(100, SLOW_APPROACH_SPEED + steering))
                    self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
                    self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)
                    time.sleep(0.03)
                    continue

                # Centered enough - proceed with blind drive
                self.motor.stop()
                self.log("=" * 40, level="BLIND")
                self.log(f"APPROACH: At BLIND SPOT ({depth_cm:.0f}cm), CENTERED (offset={x_offset:+d}px)", level="BLIND")
                self._log_encoders("AT_BLIND_SPOT")

                # Calculate max blind drive based on blue
                max_blind_inches = None
                margin_m = BLUE_CROSSING_MARGIN_INCHES / 39.37
                if blues:
                    for b in blues:
                        if 0 < b.depth_m:
                            allowed_total_m = b.depth_m + margin_m
                            max_travel_m = allowed_total_m - can.depth_m
                            max_travel_inches = max_travel_m * 39.37
                            self.log(f"  Blue @ {b.depth_m*100:.0f}cm + 12in margin = {allowed_total_m*100:.0f}cm allowed", level="BLIND")
                            self.log(f"  Can @ {can.depth_m*100:.0f}cm, max_blind = {max_travel_inches:.1f}in", level="BLIND")
                            if max_travel_inches < 1:
                                self.log("APPROACH: Blue too close - can't blind drive", level="ERROR")
                                return False
                            if max_blind_inches is None or max_travel_inches < max_blind_inches:
                                max_blind_inches = max_travel_inches

                self.log(f"APPROACH: Starting BLIND DRIVE ({LOST_CAN_BLIND_DRIVE_INCHES}in)", level="BLIND")
                self.log("=" * 40, level="BLIND")
                time.sleep(0.1)
                return self._do_blind_drive(LOST_CAN_BLIND_DRIVE_INCHES, max_distance_inches=max_blind_inches)

            # Determine speed based on distance
            if for_stacking or depth_cm <= FAST_APPROACH_THRESHOLD_CM:
                speed = SLOW_APPROACH_SPEED
                mode = "SLOW"
            else:
                speed = FAST_APPROACH_SPEED
                mode = "FAST"

            # Visual steering to aim at can
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

            # Encoder correction to cancel mechanical drift
            # (encoders were reset at APPROACH_START, so this is relative to approach begin)
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            encoder_diff = right_counts - left_counts
            encoder_correction = encoder_diff * VISUAL_HEADING_KP
            encoder_correction = max(-MAX_ENCODER_CORRECTION, min(MAX_ENCODER_CORRECTION, encoder_correction))

            # Combine: encoder correction (drive straight) + visual steering (aim at can)
            # - encoder_correction: if right > left, robot drifted left, correct right
            # - steering: visual aim adjustment
            left_speed = speed + encoder_correction - steering
            right_speed = speed - encoder_correction + steering

            left_speed = max(0, min(100, left_speed))
            right_speed = max(0, min(100, right_speed))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            # Log every 10 loops
            if loop_count % 10 == 0:
                centered = "CENTERED" if abs(x_offset) < 30 else f"off {x_offset:+d}px"
                self.log(f"APPROACH [{mode}]: {depth_cm:.0f}cm ({depth_in:.1f}in) | {centered} | "
                         f"enc:{encoder_diff:+.0f} | L:{left_speed:.0f} R:{right_speed:.0f}", level="APPROACH")

            time.sleep(0.03)

    # =========================================================================
    # BLIND DRIVE - Fixed distance (7.48in proven from testing)
    # =========================================================================

    def _do_blind_drive(self, distance_inches, max_distance_inches=None):
        """
        Drive straight forward using encoders with heading correction.
        Includes timeout and voltage sag protection.

        Args:
            distance_inches: Target distance to drive
            max_distance_inches: Hard limit (e.g., based on blue distance). Won't exceed this.
        """
        # Apply max limit if specified
        if max_distance_inches is not None and distance_inches > max_distance_inches:
            self.log(f"BLIND: Limiting {distance_inches:.2f}in to {max_distance_inches:.2f}in (blue limit)")
            distance_inches = max_distance_inches

        self.log(f"BLIND: Starting {distance_inches:.2f}in drive at speed {BLIND_DRIVE_SPEED}...")
        target_counts = distance_inches * COUNTS_PER_INCH

        # Timeout and stuck detection config
        TIMEOUT_SEC = 5.0              # Hard timeout (2x expected time for 7.48in @ speed 15)
        STARTUP_GRACE_SEC = 0.5        # Let voltage recover before checking stuck
        STUCK_THRESHOLD_SEC = 0.3      # No movement for this long = stuck

        self.motor._init()
        self._reset_encoders("BLIND_START")

        start_time = time.time()
        last_progress_time = start_time
        last_counts = 0
        log_interval = 0
        current_speed = BLIND_DRIVE_SPEED

        while True:
            if self.abort:
                self.motor.stop()
                return False

            elapsed = time.time() - start_time

            # Hard timeout check
            if elapsed > TIMEOUT_SEC:
                self.motor.stop()
                self.log(f"BLIND: TIMEOUT after {elapsed:.1f}s - aborting", level="WARN")
                return False

            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2

            if avg_counts >= target_counts:
                break

            # Stuck detection (after startup grace period)
            if elapsed > STARTUP_GRACE_SEC:
                if avg_counts > last_counts + 10:
                    # Making progress
                    last_progress_time = time.time()
                    last_counts = avg_counts
                elif time.time() - last_progress_time > STUCK_THRESHOLD_SEC:
                    # Stuck - try higher speed
                    if current_speed < 30:
                        current_speed = min(current_speed + 10, 30)
                        self.log(f"BLIND: Stuck detected, boosting speed to {current_speed}", level="WARN")
                        last_progress_time = time.time()
                    else:
                        self.motor.stop()
                        self.log(f"BLIND: STUCK at {avg_counts / COUNTS_PER_INCH:.1f}in - can't recover", level="WARN")
                        return False

            # Encoder correction to drive straight
            encoder_diff = right_counts - left_counts
            encoder_correction = encoder_diff * HEADING_KP
            encoder_correction = max(-5, min(5, encoder_correction))

            left_speed = max(0, min(100, current_speed + encoder_correction))
            right_speed = max(0, min(100, current_speed - encoder_correction))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            # Log every ~20 iterations
            log_interval += 1
            if log_interval >= 20:
                progress_in = avg_counts / COUNTS_PER_INCH
                self.log(f"BLIND: {progress_in:.1f}/{distance_inches:.1f}in | L={left_counts} R={right_counts} speed={current_speed}")
                log_interval = 0

            time.sleep(0.01)

        self.motor.stop()

        # Final encoder reading
        elapsed = time.time() - start_time
        left_final = abs(self.motor._raven.get_motor_encoder(self.motor._L))
        right_final = abs(self.motor._raven.get_motor_encoder(self.motor._R))
        actual_inches = (left_final + right_final) / 2 / COUNTS_PER_INCH
        drift = abs(right_final - left_final)

        self.log(f"BLIND: Complete {actual_inches:.2f}in in {elapsed:.1f}s | L={left_final} R={right_final} drift={drift}")
        return True

    # =========================================================================
    # ZONE NAVIGATION - Turn 180 and find matching zone
    # =========================================================================

    def _navigate_to_zone(self):
        """
        Fallback zone navigation - called when survey didn't find zone.
        Note: 180° turn already done in _phase_navigate_to_zone, don't repeat.

        Strategy:
          1. Survey specifically for zones (no forward movement)
          2. If found, turn to it and approach
          3. If not found, move forward slowly and survey again
          4. Repeat until zone found or max distance reached

        Returns True if zone reached (or deposits here if can't find).
        """
        color = self.locked_can_color
        if not color:
            color = 'green'
            self.log("No can color - defaulting to green")

        zone_name = f"{color}_zone"
        self.log(f"ZONE FALLBACK: Searching for {zone_name}")

        # Slower speed and shorter max distance for safety
        search_speed = MOVE_MAX_SPEED // 2  # 40 instead of 80
        max_distance_inches = 30  # 30 instead of 60
        forward_step_inches = 8  # Move 8 inches, then survey again

        self.motor._init()
        self._reset_encoders("ZONE_FALLBACK_START")

        total_traveled = 0

        while total_traveled < max_distance_inches:
            if self.abort:
                self.motor.stop()
                return False

            # Survey for zones (±15° scan, no forward movement)
            self.log(f"ZONE FALLBACK: Surveying... (traveled {total_traveled:.0f}/{max_distance_inches}in)", level="ZONE")
            survey_data = self._survey(forward_inches=0)

            # Check if zone found in survey
            if survey_data['all_zones']:
                # First try: matching color zone
                matching_zones = [z for z in survey_data['all_zones'] if z['color'] == color]
                if matching_zones:
                    zone = min(matching_zones, key=lambda z: z['depth_cm'])
                    self.log(f"ZONE FALLBACK: Found {color}_zone @ {zone['depth_cm']:.0f}cm!", level="ZONE")
                    zone_det = self._turn_to_target(survey_data, target_type='zone', target_color=color)
                    if zone_det:
                        return self._approach_zone(zone_det, color)

                # Fallback: ANY zone (partial points!)
                self.log(f"ZONE FALLBACK: No {color}_zone - trying ANY zone!", level="WARN")
                any_zone = min(survey_data['all_zones'], key=lambda z: z['depth_cm'])
                fallback_color = any_zone['color']
                self.log(f"ZONE FALLBACK: Found {fallback_color}_zone @ {any_zone['depth_cm']:.0f}cm", level="ZONE")
                zone_det = self._turn_to_target(survey_data, target_type='zone', target_color=fallback_color)
                if zone_det:
                    return self._approach_zone(zone_det, fallback_color)

            # No zones at all - move forward a bit and try again
            if total_traveled + forward_step_inches <= max_distance_inches:
                self.log(f"ZONE FALLBACK: Moving forward {forward_step_inches}in...", level="ZONE")
                try:
                    self.motor.move(forward_step_inches)
                    total_traveled += forward_step_inches
                except Exception as e:
                    self.log(f"ZONE FALLBACK: Move error: {e}", level="ERROR")
                    break
                time.sleep(0.2)
            else:
                break

        # Max distance reached without finding zone
        self.motor.stop()
        self.log(f"ZONE FALLBACK: Max distance ({max_distance_inches}in) - depositing here", level="WARN")
        return True

    def _approach_zone(self, zone, color):
        """
        Visual servo approach to zone center.

        SPECIAL HANDLING FOR YELLOW ZONE:
        - Yellow zone is only 9cm diagonal (very small!)
        - Use slower speed, tighter alignment, stop at edge
        """
        # Check if this is the tiny yellow zone
        is_yellow = (color == 'yellow')

        if is_yellow:
            # YELLOW ZONE: 9cm diagonal - need precision!
            STEERING_KP = 0.15          # More aggressive steering for precision
            MAX_STEERING = 6            # But smaller max to avoid overshoot
            DRIVE_SPEED = 12            # Slow approach
            MIN_DRIVE_SPEED = 8         # Very slow when close
            TARGET_DISTANCE = 1.0       # Stop at edge (1 inch), not inside!
            CENTER_TOLERANCE = 25       # Tighter centering (pixels)
            self.log("YELLOW ZONE: Using precision approach (9cm target!)", level="ZONE")
        else:
            # Normal zones (green/red) - standard approach
            STEERING_KP = 0.10
            MAX_STEERING = 8
            DRIVE_SPEED = 20
            MIN_DRIVE_SPEED = 12
            TARGET_DISTANCE = 3.0       # Stop 3 inches inside zone
            CENTER_TOLERANCE = 40       # Standard centering

        self.motor._init()

        # For yellow zone: do initial alignment before approaching
        if is_yellow:
            self.log("YELLOW: Pre-aligning to zone center...", level="ZONE")
            aligned = self._align_to_zone(color, tolerance=CENTER_TOLERANCE)
            if not aligned:
                self.log("YELLOW: Alignment failed, proceeding anyway", level="WARN")

        loop_count = 0
        while True:
            loop_count += 1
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
                safe, _ = blue_safe(blues)
                if not safe:
                    self.motor.stop()
                    return True

            # Calculate distance
            depth_m = zone.depth_m
            horiz_cm = get_horizontal_distance(depth_m * 100)
            horiz_in = horiz_cm / 2.54
            robot_front_in = horiz_in - CAMERA_TO_FRONT_OFFSET_INCHES

            # Visual steering
            x_offset = zone.center[0] - FRAME_WIDTH // 2

            # For yellow zone: check alignment more strictly
            if is_yellow and abs(x_offset) > CENTER_TOLERANCE:
                # Stop and re-align if we've drifted off center
                if loop_count % 20 == 0:  # Check every 20 loops
                    self.motor.stop()
                    self.log(f"YELLOW: Off-center ({x_offset:+d}px), re-aligning...", level="ZONE")
                    self._align_to_zone(color, tolerance=CENTER_TOLERANCE)
                    continue

            # Check if close enough
            if robot_front_in <= TARGET_DISTANCE:
                self.motor.stop()
                if is_yellow:
                    self.log(f"YELLOW ZONE: Arrived at edge ({robot_front_in:.1f}in) - PRECISION!", level="ZONE")
                else:
                    self.log(f"Arrived at zone ({robot_front_in:.1f}in)")
                return True

            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

            error = robot_front_in - TARGET_DISTANCE
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error * 2))

            left_speed = max(0, min(100, base_speed - steering))
            right_speed = max(0, min(100, base_speed + steering))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            # Log progress for yellow zone (more verbose)
            if is_yellow and loop_count % 15 == 0:
                self.log(f"YELLOW: {robot_front_in:.1f}in away, offset={x_offset:+d}px, speed={base_speed:.0f}", level="ZONE")

            time.sleep(0.05)

    def _align_to_zone(self, color, tolerance=40):
        """
        Align robot to center on a zone (like _align_to_can but for zones).
        Used for precision approach to small yellow zone.

        Returns True if aligned, False if zone lost.
        """
        self.log(f"ALIGN ZONE: Centering on {color}_zone...", level="ZONE")
        MAX_ATTEMPTS = 8
        target_name = f"{color}_zone"

        for attempt in range(MAX_ATTEMPTS):
            img, dets, _ = self.frame()
            if img is None:
                return False

            # Find zone
            zone = None
            for d in dets:
                if d.is_zone and d.class_name == target_name and d.depth_m > 0:
                    zone = d
                    break

            if zone is None:
                self.log("ALIGN ZONE: Zone lost")
                return False

            # Check offset from center
            x_offset = zone.center[0] - FRAME_WIDTH // 2

            if abs(x_offset) <= tolerance:
                self.log(f"ALIGN ZONE: Centered (offset {x_offset:+d}px)")
                return True

            # Calculate turn angle
            turn_deg = -x_offset * 0.04  # Gentler turns for zones
            turn_deg = max(-10, min(10, turn_deg))

            self.log(f"ALIGN ZONE: offset={x_offset:+d}px, turning {turn_deg:+.1f}°")
            try:
                self.motor.turn(turn_deg)
                time.sleep(0.15)
            except Exception as e:
                self.log(f"ALIGN ZONE: Turn error: {e}")
                return False

        self.log("ALIGN ZONE: Max attempts reached")
        return False

    # =========================================================================
    # FAST BURST - Called ONCE before priority search (not inside _phase_search)
    # =========================================================================

    def _fast_burst(self):
        """
        Fast burst forward at start of run. Called ONCE before priority search.

        This is separated from _phase_search() to avoid multiple bursts when
        doing priority color search (e.g., green → red → any).
        """
        self.log("=" * 50, level="SEARCH")
        self.log("FAST BURST: Checking for obstacles...", level="SEARCH")

        img, dets, blues = self.frame()
        burst_safe = True

        if blues:
            for b in blues:
                if b.depth_m > 0 and b.depth_m < (FAST_START_INCHES / 39.37 + 0.1):
                    self.log(f"FAST BURST: Blue at {b.depth_m*100:.0f}cm - skipping!", level="WARN")
                    burst_safe = False
                    break

        if burst_safe:
            self.log(f"FAST BURST: Driving {FAST_START_INCHES}in forward...", level="SEARCH")
            self._reset_encoders("FAST_START")
            try:
                self.motor.move(FAST_START_INCHES)
            except Exception as e:
                self.log(f"FAST BURST: Error: {e}", level="ERROR")
            self._log_encoders("FAST_END")
            time.sleep(0.2)
        else:
            self.log("FAST BURST: Skipped (blue too close)", level="SEARCH")

        self.log("=" * 50, level="SEARCH")

    # =========================================================================
    # PHASE FUNCTIONS - Each phase is a separate function for testing
    # =========================================================================

    def _phase_search(self, run_number, target_color=None):
        """
        PHASE 1: SEARCH - Find a can (NO fast burst - that's done separately!)

        Flow:
          Survey left/right → forward movements if needed

        NOTE: Fast burst is now called ONCE before priority search loop,
              not inside this function. See _fast_burst().

        Args:
            run_number: Which run this is (1 = first, uses larger forward distance)
            target_color: Prefer cans of this color (for stacking)

        Returns:
            can detection if found, None otherwise
        """
        self.log("=" * 60, level="PHASE")
        self.log(f"PHASE 1: SEARCH (run #{run_number})", level="PHASE")
        self.log(f"  target_color: {target_color or 'any'}", level="PHASE")
        self.log("=" * 60, level="PHASE")
        self.log_state()

        # Use smaller forward distance on subsequent runs
        if run_number == 1:
            forward_distance = SEARCH_FORWARD_INCHES
        else:
            forward_distance = SEARCH_FORWARD_INCHES_SUBSEQUENT

        # NOTE: Fast burst removed from here! Now called once before priority loop.

        # Search strategy:
        # 1. Survey left/right (no forward movement)
        # 2. If can found → turn to it, done
        # 3. If not found → move forward a bit, repeat (3 attempts)
        # 4. If target_color specified but not found after 3 attempts → try ANY color

        MAX_SEARCH_ATTEMPTS = 3

        # First pass: look for target color (or any if no target)
        current_target = target_color
        self.log(f"SEARCH: Looking for {current_target or 'any'} can...", level="SEARCH")

        # Initial survey (just look left/right, no forward movement)
        self.log("SEARCH: Survey (left/right scan)...", level="SEARCH")
        survey_data = self._survey(forward_inches=0, target_color=current_target)

        # If can found in survey, turn to it
        if survey_data['best_can']:
            self.log(f"SEARCH: Can found in survey! {survey_data['best_can']['color']} @ "
                     f"{survey_data['best_can']['depth_cm']:.0f}cm", level="SEARCH")
            can = self._turn_to_target(survey_data, target_type='can', target_color=current_target)
            if can:
                self.log(f"SEARCH: Locked onto {self.locked_can_color} can", level="SEARCH")
                return can

        # No can in survey - move forward and try again
        for attempt in range(MAX_SEARCH_ATTEMPTS):
            if self.abort:
                return None

            self.log(f"SEARCH: Attempt {attempt + 1}/{MAX_SEARCH_ATTEMPTS} - moving forward {forward_distance}in...", level="SEARCH")
            self._reset_encoders(f"SEARCH_FWD_{attempt}")
            try:
                self.motor.move(forward_distance)
            except Exception as e:
                self.log(f"SEARCH: Move error: {e}", level="ERROR")
            self._log_encoders(f"SEARCH_FWD_{attempt}_END")
            time.sleep(0.2)

            # Survey again (left/right scan)
            self.log("SEARCH: Survey after move...", level="SEARCH")
            survey_data = self._survey(forward_inches=0, target_color=current_target)

            if survey_data['best_can']:
                self.log(f"SEARCH: Can found! {survey_data['best_can']['color']} @ "
                         f"{survey_data['best_can']['depth_cm']:.0f}cm", level="SEARCH")
                can = self._turn_to_target(survey_data, target_type='can', target_color=current_target)
                if can:
                    return can

        # If we were looking for a specific color and didn't find it, try ANY color
        if target_color is not None:
            self.log(f"SEARCH: No {target_color} cans found - trying ANY color...", level="SEARCH")

            # Survey for any can (one more attempt without moving)
            survey_data = self._survey(forward_inches=0, target_color=None)

            if survey_data['best_can']:
                new_color = survey_data['best_can']['color']
                self.log(f"SEARCH: Found {new_color} can instead! @ {survey_data['best_can']['depth_cm']:.0f}cm", level="SEARCH")
                can = self._turn_to_target(survey_data, target_type='can', target_color=None)
                if can:
                    self.log(f"SEARCH: Switching to {self.locked_can_color} can", level="SEARCH")
                    return can

        self.log("SEARCH: No can found after all attempts", level="WARN")
        return None

    def _phase_approach(self, for_stacking=False):
        """
        PHASE 2: APPROACH - Get close to the locked can

        Uses _approach_unified: fast/slow visual steering → blind finish

        Args:
            for_stacking: If True, skip fast approach (already close)

        Returns:
            True if approach succeeded
        """
        self.log("=" * 60, level="PHASE")
        self.log(f"PHASE 2: APPROACH", level="PHASE")
        self.log(f"  locked_color: {self.locked_can_color}", level="PHASE")
        self.log(f"  for_stacking: {for_stacking}", level="PHASE")
        self.log("=" * 60, level="PHASE")
        self.log_state()

        return self._approach_unified(
            target_color=self.locked_can_color,
            for_stacking=for_stacking
        )

    def _phase_grab(self):
        """
        PHASE 3: GRAB - Close claw on can

        Returns:
            True if grab succeeded
        """
        self.log("=" * 60, level="PHASE")
        self.log("PHASE 3: GRAB", level="PHASE")
        self.log("=" * 60, level="PHASE")
        self.log_state()

        self.log("GRAB: Closing claw...", level="GRAB")
        self._safe_claw_close()

        self.log("GRAB: Verifying grab...", level="GRAB")
        if not self._verify_grab():
            self.log("GRAB: Verification FAILED", level="ERROR")
            return False

        self.cans_collected += 1
        self.log(f"GRAB: SUCCESS! Now holding {self.cans_collected} {self.locked_can_color} can(s)", level="GRAB")
        self.log_state()
        return True

    def _phase_backup_and_lift(self):
        """
        PHASE 4: BACKUP AND LIFT - Back up and lift can for stacking

        Returns:
            True if backup and lift succeeded
        """
        self.log("=" * 60, level="PHASE")
        self.log(f"PHASE 4: BACKUP AND LIFT", level="PHASE")
        self.log(f"  backup_distance: {STACK_BACKUP_INCHES}in", level="PHASE")
        self.log("=" * 60, level="PHASE")
        self.log_state()

        # Back up
        self.log(f"BACKUP: Moving back {STACK_BACKUP_INCHES}in...", level="BACKUP")
        self._reset_encoders("BACKUP_START")
        try:
            self.motor.move(-STACK_BACKUP_INCHES)
        except Exception as e:
            self.log(f"BACKUP: Error: {e}", level="ERROR")
            return False
        self._log_encoders("BACKUP_END")
        time.sleep(0.2)

        # Lift up
        self.log("LIFT: Lifting can up...", level="LIFT")
        if not self.motor.lift_up():
            self.log("LIFT: Already up or failed", level="WARN")
        time.sleep(0.3)

        self.log("BACKUP AND LIFT: Complete", level="BACKUP")
        self.log_state()
        return True

    def _phase_stack(self):
        """
        PHASE 4b: STACK - Drop held can onto target can, lower, grab stack

        Sequence:
          1. Open claw (drop held can onto target)
          2. Lower lift
          3. Close claw (grab stack)
          4. Lift up

        Returns:
            True if stacking succeeded
        """
        self.log("=" * 60, level="PHASE")
        self.log("PHASE 4b: STACK", level="PHASE")
        self.log(f"  cans_currently_held: {self.cans_collected}", level="PHASE")
        self.log("=" * 60, level="PHASE")
        self.log_state()

        # Step 1: Open claw (drop held can)
        self.log("STACK Step 1: Opening claw to drop can...", level="STACK")
        self._safe_claw_open()
        time.sleep(0.3)

        # Step 2: Lower lift
        self.log("STACK Step 2: Lowering lift...", level="STACK")
        if not self.motor.lift_down():
            self.log("STACK: Lift down failed or already down", level="WARN")
        time.sleep(0.3)

        # Step 3: Close claw (grab stack)
        self.log("STACK Step 3: Closing claw to grab stack...", level="STACK")
        self._safe_claw_close()

        # Verify we grabbed something
        self.log("STACK: Verifying stack grab...", level="STACK")
        if not self._verify_grab():
            self.log("STACK: Grab verification uncertain", level="WARN")
            self.stack_failures += 1

        self.cans_collected += 1
        self.log(f"STACK: Now holding {self.cans_collected} cans", level="STACK")

        # Step 4: Lift up
        self.log("STACK Step 4: Lifting stack...", level="STACK")
        if not self.motor.lift_up():
            self.log("STACK: Lift up failed", level="WARN")
        time.sleep(0.3)

        self.log("STACK: Complete", level="STACK")
        self.log_state()
        return True

    def _phase_navigate_to_zone(self):
        """
        PHASE 5: NAVIGATE TO ZONE - Find and approach matching color zone

        Uses survey to find zone, then visual approach

        Returns:
            True if navigation succeeded
        """
        color = self.locked_can_color or 'green'

        self.log("=" * 60, level="PHASE")
        self.log(f"PHASE 5: NAVIGATE TO ZONE ({color}_zone)", level="PHASE")
        self.log(f"  cans_held: {self.cans_collected}", level="PHASE")
        self.log("=" * 60, level="PHASE")
        self.log_state()

        # Turn 180° (zones typically behind after grabbing)
        self.log("ZONE: Turning 180° to face zone direction...", level="ZONE")
        self._log_encoders("BEFORE_180")
        try:
            self.motor.turn(180)
        except Exception as e:
            self.log(f"ZONE: Turn error: {e}", level="ERROR")
            return False
        self._log_encoders("AFTER_180")
        time.sleep(0.3)

        # Survey to find zone
        self.log("ZONE: Surveying for zone...", level="ZONE")
        survey_data = self._survey(forward_inches=0)

        # Check if matching color zone found
        if survey_data['all_zones']:
            # First try: matching color zone
            matching_zones = [z for z in survey_data['all_zones'] if z['color'] == color]
            if matching_zones:
                zone = min(matching_zones, key=lambda z: z['depth_cm'])
                self.log(f"ZONE: Found {color}_zone @ {zone['depth_cm']:.0f}cm!", level="ZONE")
                zone_det = self._turn_to_target(survey_data, target_type='zone', target_color=color)
                if zone_det:
                    self.log("ZONE: Approaching matching zone...", level="ZONE")
                    return self._approach_zone(zone_det, color)

            # Fallback: ANY zone (partial points better than no points!)
            self.log(f"ZONE: No {color}_zone found - trying ANY zone for partial points!", level="WARN")
            any_zone = min(survey_data['all_zones'], key=lambda z: z['depth_cm'])
            fallback_color = any_zone['color']
            self.log(f"ZONE: Found {fallback_color}_zone @ {any_zone['depth_cm']:.0f}cm", level="ZONE")
            zone_det = self._turn_to_target(survey_data, target_type='zone', target_color=fallback_color)
            if zone_det:
                self.log(f"ZONE: Approaching {fallback_color}_zone (wrong color, but partial points)...", level="ZONE")
                return self._approach_zone(zone_det, fallback_color)

        # No zones found at all - use _navigate_to_zone fallback
        self.log("ZONE: No zones in survey, searching...", level="ZONE")
        return self._navigate_to_zone()

    def _phase_deposit(self):
        """
        PHASE 6: DEPOSIT - Release cans and back up

        Returns:
            True if deposit succeeded
        """
        self.log("=" * 60, level="PHASE")
        self.log("PHASE 6: DEPOSIT", level="PHASE")
        self.log(f"  cans_to_deposit: {self.cans_collected}", level="PHASE")
        self.log("=" * 60, level="PHASE")
        self.log_state()

        # Lower if lifted
        if self.motor._lift_up:
            self.log("DEPOSIT: Lowering lift...", level="DEPOSIT")
            self.motor.lift_down()
            time.sleep(0.3)

        # Release
        self.log("DEPOSIT: Opening claw to release cans...", level="DEPOSIT")
        self._safe_claw_open()
        time.sleep(0.3)

        # Back up
        self.log(f"DEPOSIT: Backing up {BACKUP_AFTER_DEPOSIT_INCHES}in...", level="DEPOSIT")
        self._reset_encoders("DEPOSIT_BACKUP")
        try:
            self.motor.move(-BACKUP_AFTER_DEPOSIT_INCHES)
        except Exception as e:
            self.log(f"DEPOSIT: Backup error: {e}", level="ERROR")
            return False
        self._log_encoders("DEPOSIT_BACKUP_END")

        deposited = self.cans_collected
        self.cans_collected = 0

        self.log(f"DEPOSIT: Released {deposited} can(s)!", level="DEPOSIT")
        self.log_state()
        return True

    # =========================================================================
    # MAIN AUTONOMOUS SEQUENCE
    # =========================================================================

    def run(self, stack_mode=True):
        """
        Main competition autonomous sequence.

        3-CAN STACKING SEQUENCE:
          CAN 1: Search → Approach → Grab → Backup → Lift
          CAN 2: Search (same color) → Approach (slow) → Stack (drop, lower, grab) → Backup → Lift
          CAN 3: Search (same color) → Approach (slow) → Stack (drop, lower, grab)
          THEN:  Navigate to zone → Deposit

        Args:
            stack_mode: If True, collect up to 3 cans. If False, single-can mode.
        """
        print("\n" + "=" * 70)
        print("=== FINAL AUTONOMOUS MODE ===")
        print(f"=== MODE: {'3-CAN STACKING' if stack_mode else 'SINGLE CAN'} ===")
        print("=" * 70)

        # Reset state
        self.abort = False
        self.cans_collected = 0
        self.stack_failures = 0
        self.locked_can_color = None
        self.locked_can_depth_cm = None
        self.locked_can_x_offset = None
        run_number = 1
        total_deposited = 0

        # INITIALIZE: Open claw and lower lift
        self.log("=" * 50, level="INIT")
        self.log("INITIALIZING...", level="INIT")
        self.log("  Opening claw...", level="INIT")
        self._safe_claw_open()
        self.log("  Ensuring lift is down...", level="INIT")
        if self.motor._lift_up:
            self.motor.lift_down()
            time.sleep(0.3)
        self.log("INIT COMPLETE", level="INIT")
        self.log("=" * 50, level="INIT")
        self.log_state()

        while not self.abort:
            print(f"\n{'=' * 70}")
            print(f"  RUN #{run_number} | Total deposited: {total_deposited}")
            print(f"{'=' * 70}")

            # Reset for this run
            self.cans_collected = 0
            self.locked_can_color = None

            # FAST BURST - only on run 1, ONCE before searching
            if run_number == 1:
                self._fast_burst()

            # =====================================================
            # CAN 1: SEARCH → APPROACH → GRAB → BACKUP → LIFT
            # =====================================================
            self.log("\n" + "=" * 50, level="CAN1")
            self.log("CAN 1: Starting first can collection", level="CAN1")
            self.log("=" * 50, level="CAN1")

            # PHASE 1: SEARCH for first can
            can = self._phase_search(run_number, target_color=None)
            if can is None:
                self.log("No can found - ending autonomous", level="WARN")
                break

            # PHASE 2: APPROACH first can
            if not self._phase_approach(for_stacking=False):
                self.log("Approach failed - trying next search", level="WARN")
                run_number += 1
                continue

            # PHASE 3: GRAB first can
            if not self._phase_grab():
                self.log("Grab failed - trying next search", level="WARN")
                run_number += 1
                continue

            # Save the color for stacking same-color cans
            target_color = self.locked_can_color
            self.log(f"CAN 1 GRABBED: {target_color}", level="CAN1")

            if stack_mode and self.cans_collected < MAX_CANS_TO_COLLECT:
                # Start stacking timer
                stacking_start_time = time.time()

                # PHASE 4: BACKUP and LIFT for stacking
                if not self._phase_backup_and_lift():
                    self.log("Backup/lift failed - depositing single can", level="WARN")
                else:
                    # =====================================================
                    # CAN 2: SEARCH → APPROACH → STACK → BACKUP → LIFT
                    # =====================================================
                    elapsed = time.time() - stacking_start_time
                    if elapsed < SEARCH_TIMEOUT_SEC:
                        self.log("\n" + "=" * 50, level="CAN2")
                        self.log(f"CAN 2: Searching for another {target_color} can ({SEARCH_TIMEOUT_SEC - elapsed:.0f}s left)", level="CAN2")
                        self.log("=" * 50, level="CAN2")

                        can2 = self._phase_search(run_number + 100, target_color=target_color)
                        if can2 and not self.abort:
                            # Approach (slow, already close from backup)
                            if self._phase_approach(for_stacking=True):
                                # Stack: drop → lower → grab → lift
                                if self._phase_stack():
                                    self.log(f"CAN 2 STACKED: Now holding {self.cans_collected} cans", level="CAN2")

                                    # Backup and lift for can 3
                                    elapsed = time.time() - stacking_start_time
                                    if self._phase_backup_and_lift() and self.cans_collected < MAX_CANS_TO_COLLECT and elapsed < SEARCH_TIMEOUT_SEC:
                                        # =====================================================
                                        # CAN 3: SEARCH → APPROACH → STACK
                                        # =====================================================
                                        self.log("\n" + "=" * 50, level="CAN3")
                                        self.log(f"CAN 3: Searching for another {target_color} can ({SEARCH_TIMEOUT_SEC - elapsed:.0f}s left)", level="CAN3")
                                        self.log("=" * 50, level="CAN3")

                                        can3 = self._phase_search(run_number + 200, target_color=target_color)
                                        if can3 and not self.abort:
                                            if self._phase_approach(for_stacking=True):
                                                if self._phase_stack():
                                                    self.log(f"CAN 3 STACKED: Now holding {self.cans_collected} cans", level="CAN3")
                                                else:
                                                    self.log("CAN 3: Stack failed", level="WARN")
                                            else:
                                                self.log("CAN 3: Approach failed", level="WARN")
                                        else:
                                            self.log("CAN 3: Not found", level="CAN3")
                                    elif elapsed >= SEARCH_TIMEOUT_SEC:
                                        self.log(f"TIMEOUT: {elapsed:.1f}s elapsed - depositing {self.cans_collected} cans", level="WARN")
                                else:
                                    self.log("CAN 2: Stack failed", level="WARN")
                            else:
                                self.log("CAN 2: Approach failed", level="WARN")
                        else:
                            self.log(f"CAN 2: No more {target_color} cans found", level="CAN2")
                    else:
                        self.log(f"TIMEOUT: {elapsed:.1f}s elapsed - depositing {self.cans_collected} cans", level="WARN")
            else:
                # Single-can mode: just backup (no lift)
                self.log("Single-can mode: backing up...", level="INFO")
                self._reset_encoders("SINGLE_BACKUP")
                try:
                    self.motor.move(-BACKUP_AFTER_GRAB_INCHES)
                except Exception as e:
                    self.log(f"Backup error: {e}", level="ERROR")
                self._log_encoders("SINGLE_BACKUP_END")

            # =====================================================
            # PHASE 5: NAVIGATE TO ZONE
            # =====================================================
            self.log("\n" + "=" * 50, level="ZONE")
            self.log(f"NAVIGATING TO {target_color}_zone with {self.cans_collected} can(s)", level="ZONE")
            self.log("=" * 50, level="ZONE")

            if not self._phase_navigate_to_zone():
                self.log("Zone navigation failed - depositing here", level="WARN")

            # =====================================================
            # PHASE 6: DEPOSIT
            # =====================================================
            cans_this_run = self.cans_collected
            self._phase_deposit()

            total_deposited += cans_this_run
            self.log(f"\nRUN #{run_number} COMPLETE: Deposited {cans_this_run}, Total: {total_deposited}", level="INFO")

            # Turn 180° for next run
            self.log("Turning 180° for next run...", level="INFO")
            self._log_encoders("BEFORE_NEXT_RUN")
            try:
                self.motor.turn(180)
            except Exception as e:
                self.log(f"Turn error: {e}", level="ERROR")
            self._log_encoders("AFTER_NEXT_RUN")
            time.sleep(0.3)

            run_number += 1

        # Clean up
        self.motor.stop()

        print(f"\n{'=' * 70}")
        print(f"  AUTONOMOUS COMPLETE!")
        print(f"  Total cans deposited: {total_deposited}")
        print(f"  Total runs: {run_number - 1}")
        print(f"  Stack failures: {self.stack_failures}")
        print(f"{'=' * 70}")

        return total_deposited > 0

    # =========================================================================
    # SIMPLE MODE - No stacking, one can at a time (for when lift doesn't work)
    # =========================================================================

    def run_simple_mode(self, color_priority=None):
        """
        SIMPLE MODE: Grab one can at a time, deposit, repeat.
        No stacking, no lift operations required!

        This is the fallback mode when the lift/stepper motor doesn't work.
        Still gets points by depositing cans one at a time.

        Args:
            color_priority: List of colors to prioritize, e.g., ['yellow', 'green', 'red']
                           If None, takes closest can regardless of color.
                           Yellow cans are often worth more points!

        Flow per can:
            1. SEARCH - Find can (prioritize color if specified)
            2. APPROACH - Visual servo to can
            3. GRAB - Close claw
            4. BACKUP - Back up (no lift!)
            5. NAVIGATE - Turn 180°, find matching zone
            6. DEPOSIT - Open claw, back up
            7. Turn 180° and repeat
        """
        print("\n" + "=" * 70)
        print("=== SIMPLE MODE (NO STACKING) ===")
        if color_priority:
            print(f"=== COLOR PRIORITY: {' > '.join(color_priority)} ===")
        else:
            print("=== COLOR PRIORITY: None (closest can) ===")
        print("=" * 70)

        # Reset state
        self.abort = False
        self.cans_collected = 0
        self.locked_can_color = None
        run_number = 1
        total_deposited = 0

        # Track which colors we've deposited and where (for optimization)
        color_zone_map = {}  # {color: zone_direction} for future optimization

        # INITIALIZE: Open claw (no lift init needed!)
        self.log("=" * 50, level="INIT")
        self.log("SIMPLE MODE INITIALIZING...", level="INIT")
        self.log("  Opening claw...", level="INIT")
        self._safe_claw_open()
        self.log("  (Skipping lift - not used in simple mode)", level="INIT")
        self.log("INIT COMPLETE", level="INIT")
        self.log("=" * 50, level="INIT")

        while not self.abort:
            print(f"\n{'=' * 70}")
            print(f"  SIMPLE MODE - RUN #{run_number} | Total deposited: {total_deposited}")
            print(f"{'=' * 70}")

            # Reset for this run
            self.cans_collected = 0
            self.locked_can_color = None

            # FAST BURST - only on run 1, ONCE before any priority searches
            if run_number == 1:
                self._fast_burst()

            # =====================================================
            # STEP 1: SEARCH - Find a can (with color priority)
            # =====================================================
            self.log("\n" + "=" * 50, level="SIMPLE")
            self.log("SIMPLE: Searching for can...", level="SIMPLE")
            self.log("=" * 50, level="SIMPLE")

            can = None

            # If color priority specified, try each color in order
            if color_priority:
                for target_color in color_priority:
                    self.log(f"SIMPLE: Looking for {target_color} can...", level="SIMPLE")
                    can = self._phase_search(run_number, target_color=target_color)
                    if can:
                        self.log(f"SIMPLE: Found {target_color} can!", level="SIMPLE")
                        break
                    self.log(f"SIMPLE: No {target_color} can found, trying next color...", level="SIMPLE")

                # If no priority colors found, try any can
                if can is None:
                    self.log("SIMPLE: No priority cans found, trying ANY can...", level="SIMPLE")
                    can = self._phase_search(run_number, target_color=None)
            else:
                # No priority - just find closest can
                can = self._phase_search(run_number, target_color=None)

            if can is None:
                self.log("SIMPLE: No can found - ending autonomous", level="WARN")
                break

            # =====================================================
            # STEP 2: APPROACH - Get to the can
            # =====================================================
            self.log(f"SIMPLE: Approaching {self.locked_can_color} can...", level="SIMPLE")
            if not self._phase_approach(for_stacking=False):
                self.log("SIMPLE: Approach failed - trying next search", level="WARN")
                run_number += 1
                continue

            # =====================================================
            # STEP 3: GRAB - Close claw on can
            # =====================================================
            self.log("SIMPLE: Grabbing can...", level="SIMPLE")
            if not self._phase_grab():
                self.log("SIMPLE: Grab failed - trying next search", level="WARN")
                run_number += 1
                continue

            # Save the color for zone matching
            grabbed_color = self.locked_can_color
            self.log(f"SIMPLE: Grabbed {grabbed_color} can!", level="SIMPLE")

            # =====================================================
            # STEP 4: BACKUP (no lift in simple mode!)
            # =====================================================
            self.log(f"SIMPLE: Backing up {BACKUP_AFTER_GRAB_INCHES}in (no lift)...", level="SIMPLE")
            self._reset_encoders("SIMPLE_BACKUP")
            try:
                self.motor.move(-BACKUP_AFTER_GRAB_INCHES)
            except Exception as e:
                self.log(f"SIMPLE: Backup error: {e}", level="ERROR")
            self._log_encoders("SIMPLE_BACKUP_END")
            time.sleep(0.2)

            # =====================================================
            # STEP 5: NAVIGATE TO ZONE
            # =====================================================
            self.log(f"SIMPLE: Navigating to {grabbed_color}_zone...", level="SIMPLE")
            if not self._phase_navigate_to_zone():
                self.log("SIMPLE: Zone navigation failed - depositing here", level="WARN")

            # =====================================================
            # STEP 6: DEPOSIT
            # =====================================================
            self.log("SIMPLE: Depositing can...", level="SIMPLE")
            self._phase_deposit_simple()  # Use simple deposit (no lift lowering)

            total_deposited += 1
            self.log(f"\nSIMPLE RUN #{run_number} COMPLETE: Deposited 1 {grabbed_color} can, Total: {total_deposited}", level="SIMPLE")

            # Track where we deposited (for future optimization)
            color_zone_map[grabbed_color] = self.last_survey.get('nearest_zone', {}).get('direction', 'unknown') if self.last_survey else 'unknown'

            # Turn 180° for next run
            self.log("SIMPLE: Turning 180° for next run...", level="SIMPLE")
            self._log_encoders("BEFORE_NEXT_SIMPLE")
            try:
                self.motor.turn(180)
            except Exception as e:
                self.log(f"Turn error: {e}", level="ERROR")
            self._log_encoders("AFTER_NEXT_SIMPLE")
            time.sleep(0.3)

            run_number += 1

        # Clean up
        self.motor.stop()

        print(f"\n{'=' * 70}")
        print(f"  SIMPLE MODE COMPLETE!")
        print(f"  Total cans deposited: {total_deposited}")
        print(f"  Total runs: {run_number - 1}")
        print(f"{'=' * 70}")

        return total_deposited > 0

    def _phase_deposit_simple(self):
        """
        SIMPLE DEPOSIT - Just open claw and backup (no lift operations).
        Used in simple mode when lift motor isn't available.
        """
        self.log("=" * 60, level="PHASE")
        self.log("SIMPLE DEPOSIT (no lift)", level="PHASE")
        self.log("=" * 60, level="PHASE")

        # No lift lowering needed in simple mode!

        # Release
        self.log("DEPOSIT: Opening claw to release can...", level="DEPOSIT")
        self._safe_claw_open()
        time.sleep(0.3)

        # Back up
        self.log(f"DEPOSIT: Backing up {BACKUP_AFTER_DEPOSIT_INCHES}in...", level="DEPOSIT")
        self._reset_encoders("SIMPLE_DEPOSIT_BACKUP")
        try:
            self.motor.move(-BACKUP_AFTER_DEPOSIT_INCHES)
        except Exception as e:
            self.log(f"DEPOSIT: Backup error: {e}", level="ERROR")
            return False
        self._log_encoders("SIMPLE_DEPOSIT_BACKUP_END")

        self.cans_collected = 0
        self.log("SIMPLE DEPOSIT: Complete!", level="DEPOSIT")
        return True

    # =========================================================================
    # COMPETITION MODE - 2-can stack ONCE, then yellow, then simple loop
    # =========================================================================

    def run_competition_mode(self):
        """
        COMPETITION STRATEGY (Optimized for limited lift operations):

        PHASE 1: 2-CAN STACK (uses lift TWICE - only time we use lift!)
            Can 1: Search → Approach → Grab → Backup → LIFT UP (#1)
            Can 2: Search (same color) → Approach → Open → LIFT DOWN (#1) → Grab → LIFT UP (#2)
            Navigate to matching zone → Deposit → LIFT DOWN (#2)

        PHASE 2: YELLOW CAN (simple mode, NO lift)
            Search yellow → Approach → Grab → Backup → Yellow zone → Deposit

        PHASE 3: SIMPLE LOOP (NO lift, until time runs out)
            Search any → Approach → Grab → Backup → Zone → Deposit → Repeat

        After stacking phase: Lower claw 3cm to ensure ground-level for simple grabs.

        LIFT BUDGET: 2 UP + 2 DOWN = 4 total lift operations, ALL in Phase 1
        """
        print("\n" + "=" * 70)
        print("=== COMPETITION MODE ===")
        print("=== Strategy: 2-can stack → Yellow → Simple loop ===")
        print("=== Lift budget: 2 UP + 2 DOWN (all in stacking phase) ===")
        print("=" * 70)

        # Reset state
        self.abort = False
        self.cans_collected = 0
        self.locked_can_color = None
        total_deposited = 0
        lift_ups_used = 0
        lift_downs_used = 0

        # INITIALIZE
        self.log("=" * 50, level="INIT")
        self.log("COMPETITION MODE INITIALIZING...", level="INIT")
        self._safe_claw_open()
        if self.motor._lift_up:
            self.motor.lift_down()
            time.sleep(0.3)
        self.log("INIT COMPLETE", level="INIT")
        self.log("=" * 50, level="INIT")

        # =================================================================
        # PHASE 1: 2-CAN STACK (THE ONLY TIME WE USE LIFT!)
        # =================================================================
        print(f"\n{'=' * 70}")
        print("  PHASE 1: 2-CAN STACK")
        print(f"{'=' * 70}")

        stacking_success = False
        stack_color = None

        # FAST BURST - once at the start of competition
        self._fast_burst()

        # ----- CAN 1: Search → Approach → Grab → Backup → Lift UP -----
        self.log("\n" + "=" * 50, level="STACK")
        self.log("STACK CAN 1: Searching for first can...", level="STACK")
        self.log("=" * 50, level="STACK")

        can1 = self._phase_search(run_number=1, target_color=None)
        if can1 and not self.abort:
            stack_color = self.locked_can_color
            self.log(f"STACK CAN 1: Found {stack_color} can!", level="STACK")

            if self._phase_approach(for_stacking=False):
                if self._phase_grab():
                    self.log(f"STACK CAN 1: Grabbed {stack_color} can!", level="STACK")

                    # Backup
                    self.log(f"STACK CAN 1: Backing up {STACK_BACKUP_INCHES}in...", level="STACK")
                    self._reset_encoders("STACK1_BACKUP")
                    self.motor.move(-STACK_BACKUP_INCHES)
                    self._log_encoders("STACK1_BACKUP_END")
                    time.sleep(0.2)

                    # LIFT UP #1
                    self.log("STACK CAN 1: LIFTING UP (lift #1 of 2)...", level="LIFT")
                    if self.motor.lift_up():
                        lift_ups_used += 1
                        self.log(f"LIFT UP complete (used {lift_ups_used}/2 ups)", level="LIFT")

                        # ----- CAN 2: Search → Approach → Stack -----
                        self.log("\n" + "=" * 50, level="STACK")
                        self.log(f"STACK CAN 2: Searching for another {stack_color} can...", level="STACK")
                        self.log("=" * 50, level="STACK")

                        can2 = self._phase_search(run_number=2, target_color=stack_color)
                        if can2 and not self.abort:
                            if self._phase_approach(for_stacking=True):
                                # STACK SEQUENCE: Open → Lower → Grab → Lift
                                self.log("STACK CAN 2: Starting stack sequence...", level="STACK")

                                # Open claw (drop can 1 onto can 2)
                                self.log("STACK: Opening claw to drop can...", level="STACK")
                                self._safe_claw_open()
                                time.sleep(0.3)

                                # LIFT DOWN #1
                                self.log("STACK: LOWERING (lift down #1 of 2)...", level="LIFT")
                                if self.motor.lift_down():
                                    lift_downs_used += 1
                                    self.log(f"LIFT DOWN complete (used {lift_downs_used}/2 downs)", level="LIFT")
                                time.sleep(0.3)

                                # Grab the stack
                                self.log("STACK: Grabbing 2-can stack...", level="STACK")
                                self._safe_claw_close()

                                if self._verify_grab():
                                    self.cans_collected = 2
                                    self.log("STACK: Grabbed 2-can stack!", level="STACK")

                                    # LIFT UP #2
                                    self.log("STACK: LIFTING stack (lift #2 of 2)...", level="LIFT")
                                    if self.motor.lift_up():
                                        lift_ups_used += 1
                                        self.log(f"LIFT UP complete (used {lift_ups_used}/2 ups)", level="LIFT")
                                        stacking_success = True
                                    else:
                                        self.log("STACK: Lift up failed!", level="WARN")
                                else:
                                    self.log("STACK: Grab verification failed", level="WARN")
                                    self.cans_collected = 1  # At least have 1
                            else:
                                self.log("STACK CAN 2: Approach failed", level="WARN")
                        else:
                            self.log(f"STACK CAN 2: No {stack_color} can found", level="WARN")
                    else:
                        self.log("STACK CAN 1: Lift up failed!", level="WARN")
                else:
                    self.log("STACK CAN 1: Grab failed", level="WARN")
            else:
                self.log("STACK CAN 1: Approach failed", level="WARN")
        else:
            self.log("STACK CAN 1: No can found", level="WARN")

        # ----- DEPOSIT 2-CAN STACK -----
        if self.cans_collected > 0 and not self.abort:
            self.log("\n" + "=" * 50, level="STACK")
            self.log(f"STACK: Depositing {self.cans_collected} {stack_color} can(s)...", level="STACK")
            self.log("=" * 50, level="STACK")

            # Navigate to matching zone
            if self._phase_navigate_to_zone():
                # DEPOSIT with LIFT DOWN #2
                self.log("STACK DEPOSIT: Lowering and releasing...", level="DEPOSIT")

                if self.motor._lift_up:
                    self.log("DEPOSIT: LOWERING (lift down #2 of 2)...", level="LIFT")
                    if self.motor.lift_down():
                        lift_downs_used += 1
                        self.log(f"LIFT DOWN complete (used {lift_downs_used}/2 downs)", level="LIFT")
                    time.sleep(0.3)

                self._safe_claw_open()
                time.sleep(0.3)

                self.motor.move(-BACKUP_AFTER_DEPOSIT_INCHES)

                total_deposited += self.cans_collected
                self.log(f"STACK DEPOSIT: Deposited {self.cans_collected} cans! Total: {total_deposited}", level="DEPOSIT")
                self.cans_collected = 0

        # ----- POST-STACK: Lower claw 3cm for ground-level grabs -----
        self.log("\n" + "=" * 50, level="ADJUST")
        self.log("POST-STACK: Adjusting claw height for simple mode...", level="ADJUST")
        self._lower_claw_partial(3.0)  # Drop 3cm
        self.log("Claw adjusted for ground-level grabs", level="ADJUST")
        self.log("=" * 50, level="ADJUST")

        self.log(f"\nLIFT BUDGET USED: {lift_ups_used}/2 ups, {lift_downs_used}/2 downs", level="INFO")
        self.log("STACKING PHASE COMPLETE - NO MORE LIFT OPERATIONS!", level="INFO")

        # Turn 180° for next phase
        self.log("Turning 180° for yellow can phase...", level="INFO")
        self.motor.turn(180)
        time.sleep(0.3)

        # =================================================================
        # PHASE 2: YELLOW CAN (Simple mode, NO LIFT)
        # =================================================================
        if not self.abort:
            print(f"\n{'=' * 70}")
            print("  PHASE 2: YELLOW CAN (Simple - No Lift)")
            print(f"{'=' * 70}")

            self.log("\n" + "=" * 50, level="YELLOW")
            self.log("YELLOW PHASE: Searching for yellow can...", level="YELLOW")
            self.log("=" * 50, level="YELLOW")

            self.cans_collected = 0
            self.locked_can_color = None

            yellow_can = self._phase_search(run_number=10, target_color='yellow')
            if yellow_can and not self.abort:
                self.log("YELLOW: Found yellow can!", level="YELLOW")

                if self._phase_approach(for_stacking=False):
                    if self._phase_grab():
                        self.log("YELLOW: Grabbed yellow can!", level="YELLOW")

                        # Backup (NO LIFT!)
                        self.log(f"YELLOW: Backing up {BACKUP_AFTER_GRAB_INCHES}in (no lift)...", level="YELLOW")
                        self.motor.move(-BACKUP_AFTER_GRAB_INCHES)
                        time.sleep(0.2)

                        # Navigate to yellow zone
                        self.log("YELLOW: Navigating to yellow zone...", level="YELLOW")
                        self._phase_navigate_to_zone()

                        # Simple deposit (NO LIFT!)
                        self._phase_deposit_simple()
                        total_deposited += 1
                        self.log(f"YELLOW: Deposited! Total: {total_deposited}", level="YELLOW")
                    else:
                        self.log("YELLOW: Grab failed", level="WARN")
                else:
                    self.log("YELLOW: Approach failed", level="WARN")
            else:
                self.log("YELLOW: No yellow can found - moving to simple loop", level="WARN")

            # Turn 180° for simple loop
            self.motor.turn(180)
            time.sleep(0.3)

        # =================================================================
        # PHASE 3: SIMPLE LOOP (NO LIFT, repeat until abort)
        # =================================================================
        simple_run = 1
        while not self.abort:
            print(f"\n{'=' * 70}")
            print(f"  PHASE 3: SIMPLE LOOP (Run #{simple_run}) - No Lift")
            print(f"  Total deposited so far: {total_deposited}")
            print(f"{'=' * 70}")

            self.cans_collected = 0
            self.locked_can_color = None

            # Search for any can
            can = self._phase_search(run_number=100 + simple_run, target_color=None)
            if can is None:
                self.log("SIMPLE: No can found - ending", level="WARN")
                break

            # Approach
            if not self._phase_approach(for_stacking=False):
                self.log("SIMPLE: Approach failed", level="WARN")
                simple_run += 1
                continue

            # Grab
            if not self._phase_grab():
                self.log("SIMPLE: Grab failed", level="WARN")
                simple_run += 1
                continue

            grabbed_color = self.locked_can_color

            # Backup (NO LIFT!)
            self.log(f"SIMPLE: Backing up {BACKUP_AFTER_GRAB_INCHES}in...", level="SIMPLE")
            self.motor.move(-BACKUP_AFTER_GRAB_INCHES)
            time.sleep(0.2)

            # Navigate to zone
            self._phase_navigate_to_zone()

            # Deposit (NO LIFT!)
            self._phase_deposit_simple()
            total_deposited += 1

            self.log(f"SIMPLE RUN #{simple_run}: Deposited {grabbed_color} can. Total: {total_deposited}", level="SIMPLE")

            # Turn 180° for next run
            self.motor.turn(180)
            time.sleep(0.3)

            simple_run += 1

        # Clean up
        self.motor.stop()

        print(f"\n{'=' * 70}")
        print(f"  COMPETITION MODE COMPLETE!")
        print(f"  Total cans deposited: {total_deposited}")
        print(f"  Lift operations used: {lift_ups_used} ups, {lift_downs_used} downs")
        print(f"{'=' * 70}")

        return total_deposited

    def _lower_claw_partial(self, cm):
        """
        Lower claw by a specific amount (partial lift).
        Used after stacking to reset claw to ground level.

        Args:
            cm: How many cm to lower
        """
        from config import LEAD_SCREW_CM_PER_REV, STEPPER_STEPS_PER_REV, LIFT_STEP_DELAY
        from adafruit_motor import stepper

        steps = int((cm / LEAD_SCREW_CM_PER_REV) * STEPPER_STEPS_PER_REV)
        self.log(f"PARTIAL LOWER: {cm}cm = {steps} steps", level="LIFT")

        try:
            self.motor._init_stepper()
            for i in range(steps):
                self.motor._stepper_kit.stepper1.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
                time.sleep(LIFT_STEP_DELAY)
            self.motor._stepper_kit.stepper1.release()
            self.log(f"PARTIAL LOWER: Complete", level="LIFT")
        except Exception as e:
            self.log(f"PARTIAL LOWER: Error - {e}", level="ERROR")

    # =========================================================================
    # PHASE UNIT TESTS - Test each phase individually
    # =========================================================================

    def test_phase_search(self):
        """Test PHASE 1: SEARCH - Find a can"""
        print("\n" + "=" * 60)
        print("=== TEST: PHASE 1 - SEARCH ===")
        print("=" * 60)
        print("Press ENTER to start, ESC to abort during test")
        input()

        self._safe_claw_open()
        can = self._phase_search(run_number=1, target_color=None)

        print("\n" + "=" * 40)
        if can:
            print(f"RESULT: Found {self.locked_can_color} can!")
            print(f"  Depth: {self.locked_can_depth_cm:.0f}cm")
        else:
            print("RESULT: No can found")
        print("=" * 40)
        return can is not None

    def test_phase_approach(self):
        """Test PHASE 2: APPROACH - Requires can in view"""
        print("\n" + "=" * 60)
        print("=== TEST: PHASE 2 - APPROACH ===")
        print("=" * 60)
        print("Make sure a can is visible!")
        print("Press ENTER to start, ESC to abort during test")
        input()

        # Quick survey to find can
        survey = self._survey()
        if not survey['best_can']:
            print("ERROR: No can visible. Position robot facing a can.")
            return False

        result = self._phase_approach(for_stacking=False)

        print("\n" + "=" * 40)
        print(f"RESULT: {'SUCCESS' if result else 'FAILED'}")
        print("=" * 40)
        return result

    def test_phase_grab(self):
        """Test PHASE 3: GRAB - Requires robot positioned at can"""
        print("\n" + "=" * 60)
        print("=== TEST: PHASE 3 - GRAB ===")
        print("=" * 60)
        print("Position robot with can in claw reach!")
        print("Press ENTER to start")
        input()

        self._safe_claw_open()
        time.sleep(0.5)

        result = self._phase_grab()

        print("\n" + "=" * 40)
        print(f"RESULT: {'SUCCESS - Can grabbed!' if result else 'FAILED'}")
        print("=" * 40)
        return result

    def test_phase_backup_and_lift(self):
        """Test PHASE 4: BACKUP AND LIFT"""
        print("\n" + "=" * 60)
        print("=== TEST: PHASE 4 - BACKUP AND LIFT ===")
        print("=" * 60)
        print("Press ENTER to start")
        input()

        result = self._phase_backup_and_lift()

        print("\n" + "=" * 40)
        print(f"RESULT: {'SUCCESS' if result else 'FAILED'}")
        print(f"  Lift up: {self.motor._lift_up}")
        print("=" * 40)
        return result

    def test_phase_stack(self):
        """Test PHASE 4b: STACK - Drop, lower, grab sequence"""
        print("\n" + "=" * 60)
        print("=== TEST: PHASE 4b - STACK ===")
        print("=" * 60)
        print("Position robot with:")
        print("  - Can held in claw (lifted)")
        print("  - Target can below")
        print("Press ENTER to start")
        input()

        result = self._phase_stack()

        print("\n" + "=" * 40)
        print(f"RESULT: {'SUCCESS' if result else 'FAILED'}")
        print(f"  Cans collected: {self.cans_collected}")
        print("=" * 40)
        return result

    def test_phase_navigate_to_zone(self):
        """Test PHASE 5: NAVIGATE TO ZONE"""
        print("\n" + "=" * 60)
        print("=== TEST: PHASE 5 - NAVIGATE TO ZONE ===")
        print("=" * 60)
        print("Set locked_can_color first or it will default to 'green'")
        print(f"Current locked_can_color: {self.locked_can_color or 'None (will use green)'}")
        print("Press ENTER to start")
        input()

        if not self.locked_can_color:
            self.locked_can_color = 'green'

        result = self._phase_navigate_to_zone()

        print("\n" + "=" * 40)
        print(f"RESULT: {'SUCCESS' if result else 'FAILED'}")
        print("=" * 40)
        return result

    def test_phase_deposit(self):
        """Test PHASE 6: DEPOSIT"""
        print("\n" + "=" * 60)
        print("=== TEST: PHASE 6 - DEPOSIT ===")
        print("=" * 60)
        print("Press ENTER to start")
        input()

        self.cans_collected = 1  # Pretend we have a can
        result = self._phase_deposit()

        print("\n" + "=" * 40)
        print(f"RESULT: {'SUCCESS' if result else 'FAILED'}")
        print("=" * 40)
        return result

    def test_full_sequence(self):
        """Test complete single-can sequence"""
        print("\n" + "=" * 60)
        print("=== TEST: FULL SINGLE-CAN SEQUENCE ===")
        print("=" * 60)
        print("This will run: Search → Approach → Grab → Backup → Zone → Deposit")
        print("Press ENTER to start")
        input()

        self._safe_claw_open()
        self.cans_collected = 0
        self.locked_can_color = None

        # Phase 1: Search
        can = self._phase_search(run_number=1)
        if not can:
            print("FAILED at SEARCH")
            return False

        # Phase 2: Approach
        if not self._phase_approach(for_stacking=False):
            print("FAILED at APPROACH")
            return False

        # Phase 3: Grab
        if not self._phase_grab():
            print("FAILED at GRAB")
            return False

        # Phase 4: Backup (no lift for single can)
        self._reset_encoders("TEST_BACKUP")
        self.motor.move(-BACKUP_AFTER_GRAB_INCHES)
        self._log_encoders("TEST_BACKUP_END")

        # Phase 5: Navigate to zone
        self._phase_navigate_to_zone()

        # Phase 6: Deposit
        self._phase_deposit()

        print("\n" + "=" * 40)
        print("FULL SEQUENCE COMPLETE!")
        print("=" * 40)
        return True

    # =========================================================================
    # CALIBRATION TESTS
    # =========================================================================

    def test_claw(self):
        """
        Interactive claw calibration test.
        Tests grip strength, timing, and voltage recovery.

        Keys:
            O - Open claw
            C - Close claw
            +/= - Increase close position (stronger grip)
            -/_ - Decrease close position (weaker grip)
            L - Lift up
            M - Lift down (M for "lower")
            T - Test grab sequence (open → close → open)
            V - Voltage recovery test (close → wait → move motor)
            Q - Quit test
        """
        from config import CLAW_OPEN_POSITION, CLAW_CLOSE_POSITION

        print("\n" + "="*60)
        print("=== CLAW CALIBRATION TEST ===")
        print("="*60)
        print(f"  Current OPEN position:  {CLAW_OPEN_POSITION}")
        print(f"  Current CLOSE position: {CLAW_CLOSE_POSITION}")
        print()
        print("  Keys:")
        print("    O - Open claw")
        print("    C - Close claw")
        print("    +/= - Increase close position (stronger grip)")
        print("    -/_ - Decrease close position (weaker grip)")
        print("    L - Lift up")
        print("    M - Lift down")
        print("    T - Test grab sequence")
        print("    V - Voltage recovery test")
        print("    Q - Quit")
        print("="*60)

        test_close_pos = CLAW_CLOSE_POSITION
        cv2.namedWindow('Claw Test')

        while True:
            # Show camera feed
            img, dets, blues = self.frame()
            if img is not None:
                disp = self.yolo.draw(img.copy())
                disp = self.hsv.draw(disp)

                # Show current settings
                cv2.putText(disp, f"CLOSE POS: {test_close_pos}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(disp, f"CLAW POS: {self.claw.position}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(disp, f"LIFT UP: {self.motor._lift_up}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                cv2.imshow('Claw Test', disp)

            key = cv2.waitKey(50) & 0xFF

            if key == ord('q') or key == ord('Q'):
                print("\nExiting claw test.")
                break

            elif key == ord('o') or key == ord('O'):
                print("  Opening claw...")
                self.motor.stop()
                time.sleep(0.2)
                self.claw.open()
                time.sleep(0.5)
                print(f"  Claw opened. Position: {self.claw.position}")

            elif key == ord('c') or key == ord('C'):
                print(f"  Closing claw to {test_close_pos}...")
                self.motor.stop()
                time.sleep(0.2)
                self.claw.set_position(test_close_pos)
                time.sleep(0.5)
                print(f"  Claw closed. Position: {self.claw.position}")

            elif key == ord('+') or key == ord('='):
                test_close_pos = min(90, test_close_pos + 5)
                print(f"  Close position increased to {test_close_pos}")

            elif key == ord('-') or key == ord('_'):
                test_close_pos = max(-90, test_close_pos - 5)
                print(f"  Close position decreased to {test_close_pos}")

            elif key == ord('l') or key == ord('L'):
                print("  Lifting up...")
                self.motor.stop()
                time.sleep(0.2)
                if self.motor.lift_up():
                    print("  Lift UP complete")
                else:
                    print("  Already up")

            elif key == ord('m') or key == ord('M'):
                print("  Lowering down...")
                self.motor.stop()
                time.sleep(0.2)
                if self.motor.lift_down():
                    print("  Lift DOWN complete")
                else:
                    print("  Already down")

            elif key == ord('t') or key == ord('T'):
                print("  Testing grab sequence...")
                self.motor.stop()
                time.sleep(0.3)

                print("    1. Opening...")
                self.claw.open()
                time.sleep(0.5)

                print(f"    2. Closing to {test_close_pos}...")
                self.claw.set_position(test_close_pos)
                time.sleep(0.8)

                print("    3. Opening...")
                self.claw.open()
                time.sleep(0.5)

                print("  Grab sequence complete!")

            elif key == ord('v') or key == ord('V'):
                print("  Voltage recovery test...")
                self.motor.stop()
                time.sleep(0.3)

                print(f"    1. Closing claw to {test_close_pos}...")
                self.claw.set_position(test_close_pos)
                time.sleep(0.5)

                print("    2. Waiting 1s for voltage recovery...")
                time.sleep(1.0)

                print("    3. Testing motor (forward 3in)...")
                self.motor._raven = None  # Force reinit
                time.sleep(0.2)
                try:
                    self.motor.move(3)
                    print("    Motor OK!")
                except Exception as e:
                    print(f"    Motor FAILED: {e}")

                print("    4. Opening claw...")
                self.claw.open()
                time.sleep(0.5)

                print("  Voltage test complete!")

        cv2.destroyWindow('Claw Test')
        print(f"\nFinal test close position: {test_close_pos}")
        print(f"To save, update CLAW_CLOSE_POSITION in log.txt to {test_close_pos}")

    def test_lift(self):
        """
        Interactive lift stepper motor calibration test.
        CH5 provides 12V to Adafruit HAT, stepper1 (M1/M2) controls the motor.

        Lead screw calibration: 0.8cm per revolution, 200 steps per revolution
        Default: 7cm lift (Gemini recommendation)

        Keys:
            U - Lift UP (full movement)
            D - Lift DOWN (full movement)
            W/S - Increase/Decrease lift distance by 0.5cm
            A/Z - Increase/Decrease lift distance by 1.0cm
            +/= - Increase delay (slower, more torque)
            -/_ - Decrease delay (faster, less torque)
            1 - Single step UP
            2 - Single step DOWN
            P - Release stepper (stop holding)
            R - Reset lift state (mark as down)
            Q - Quit test
        """
        from config import (LIFT_STEPS, LIFT_STEP_DELAY, LIFT_DISTANCE_CM,
                           LEAD_SCREW_CM_PER_REV, STEPPER_STEPS_PER_REV,
                           LIFT_START_HEIGHT_CM, LIFT_CAN_HEIGHT_CM)
        from adafruit_motor import stepper

        # Current test values - start with configured distance
        test_cm = LIFT_DISTANCE_CM  # Default 7.0cm
        test_delay = LIFT_STEP_DELAY  # Default 0.003s

        def cm_to_steps(cm):
            return int((cm / LEAD_SCREW_CM_PER_REV) * STEPPER_STEPS_PER_REV)

        def steps_to_cm(steps):
            return (steps / STEPPER_STEPS_PER_REV) * LEAD_SCREW_CM_PER_REV

        def print_info(action=""):
            """Print current settings and what they mean."""
            test_steps = cm_to_steps(test_cm)
            est_time = test_steps * test_delay
            final_height = LIFT_START_HEIGHT_CM + test_cm

            print(f"\n  {action}")
            print(f"  ┌─────────────────────────────────────────────────────┐")
            print(f"  │  LIFT DISTANCE: {test_cm:.1f} cm  ({test_steps} steps)          │")
            print(f"  │  DELAY: {test_delay:.4f}s  (TIME: ~{est_time:.1f}s per lift)    │")
            print(f"  ├─────────────────────────────────────────────────────┤")
            print(f"  │  Start height:  {LIFT_START_HEIGHT_CM:.1f} cm (claw at ground)      │")
            print(f"  │  Final height:  {final_height:.1f} cm (after lift)            │")
            print(f"  │  Can height:    {LIFT_CAN_HEIGHT_CM:.1f} cm (needed to clear)      │")
            print(f"  │  Clearance:     {final_height - LIFT_CAN_HEIGHT_CM:+.1f} cm {'OK' if final_height >= LIFT_CAN_HEIGHT_CM else 'TOO LOW!'}                     │")
            print(f"  └─────────────────────────────────────────────────────┘")

        print("\n" + "="*65)
        print("        === LIFT STEPPER CALIBRATION TEST ===")
        print("="*65)
        print("  Hardware: CH5 → 12V → Adafruit HAT → Stepper1 (M1/M2)")
        print(f"  Lead screw: {LEAD_SCREW_CM_PER_REV} cm/rev, {STEPPER_STEPS_PER_REV} steps/rev")
        print()
        print("  ┌────────────────────────────────────────────────────────┐")
        print("  │  CONTROLS:                                             │")
        print("  │    [U] Lift UP    [D] Lift DOWN                        │")
        print("  │    [W] +0.5cm     [S] -0.5cm    (fine adjust)          │")
        print("  │    [A] +1.0cm     [Z] -1.0cm    (coarse adjust)        │")
        print("  │    [+] slower     [-] faster    (delay)                │")
        print("  │    [1] step up    [2] step down (single step)          │")
        print("  │    [P] release    [R] reset     [Q] quit               │")
        print("  └────────────────────────────────────────────────────────┘")
        print()
        print("  WHAT THE VALUES MEAN:")
        print("    ↑ More CM = Higher lift = More clearance for stacking")
        print("    ↓ Less CM = Lower lift  = Faster, less power usage")
        print("    ↑ More DELAY = Slower   = More torque, reliable")
        print("    ↓ Less DELAY = Faster   = Quick but may skip steps")
        print()
        print("  RECOMMENDATIONS:")
        print("    7cm @ 0.003s = ~5.3s lift (Gemini default, good balance)")
        print("    8cm @ 0.003s = ~6.0s lift (extra clearance)")
        print("    7cm @ 0.002s = ~3.5s lift (faster, may skip)")
        print("="*65)

        print_info("INITIAL VALUES")

        cv2.namedWindow('Lift Test')

        # Initialize stepper
        print("\nInitializing stepper (1s wake-up)...")
        try:
            self.motor._init_stepper()
            print("Stepper ready!")
        except Exception as e:
            print(f"Stepper init failed: {e}")
            return

        while True:
            test_steps = cm_to_steps(test_cm)
            est_time = test_steps * test_delay
            final_height = LIFT_START_HEIGHT_CM + test_cm
            clearance = final_height - LIFT_CAN_HEIGHT_CM

            # Show camera feed with lift info
            img, dets, blues = self.frame()
            if img is not None:
                disp = self.yolo.draw(img.copy())

                # Dark background for text
                cv2.rectangle(disp, (0, 0), (280, 160), (30, 30, 30), -1)

                # Title
                cv2.putText(disp, "LIFT STEPPER TEST", (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Main values
                cv2.putText(disp, f"Distance: {test_cm:.1f} cm", (10, 55),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(disp, f"Steps:    {test_steps}", (10, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                cv2.putText(disp, f"Delay:    {test_delay:.4f}s", (10, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                cv2.putText(disp, f"Time:     ~{est_time:.1f}s", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                # Clearance indicator
                if clearance >= 0:
                    cv2.putText(disp, f"Clearance: +{clearance:.1f}cm OK", (10, 145),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                else:
                    cv2.putText(disp, f"Clearance: {clearance:.1f}cm LOW!", (10, 145),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                # State indicator
                state_color = (0, 255, 255) if self.motor._lift_up else (255, 255, 0)
                cv2.putText(disp, f"{'UP' if self.motor._lift_up else 'DOWN'}", (220, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

                # Controls hint
                cv2.putText(disp, "[U/D]move [W/S/A/Z]cm [+/-]delay [Q]uit", (10, 460),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

                cv2.imshow('Lift Test', disp)

            key = cv2.waitKey(50) & 0xFF

            if key == ord('q') or key == ord('Q'):
                print("\nExiting lift test...")
                self.motor.lift_stop()
                break

            elif key == ord('p') or key == ord('P'):
                print("  Releasing stepper (motor can move freely now)")
                self.motor._stepper_kit.stepper1.release()

            elif key == ord('u') or key == ord('U'):
                print(f"\n  >>> LIFTING UP {test_cm:.1f}cm ({test_steps} steps)...")
                start = time.time()
                for i in range(test_steps):
                    self.motor._stepper_kit.stepper1.onestep(direction=stepper.FORWARD, style=stepper.DOUBLE)
                    time.sleep(test_delay)
                elapsed = time.time() - start
                self.motor._stepper_kit.stepper1.release()
                self.motor._lift_up = True
                print(f"  <<< Lift UP complete in {elapsed:.1f}s (released)")

            elif key == ord('d') or key == ord('D'):
                print(f"\n  >>> LOWERING DOWN {test_cm:.1f}cm ({test_steps} steps)...")
                start = time.time()
                for i in range(test_steps):
                    self.motor._stepper_kit.stepper1.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
                    time.sleep(test_delay)
                elapsed = time.time() - start
                self.motor._stepper_kit.stepper1.release()
                self.motor._lift_up = False
                print(f"  <<< Lift DOWN complete in {elapsed:.1f}s (released)")

            elif key == ord('1'):
                print("  Single step UP")
                self.motor._stepper_kit.stepper1.onestep(direction=stepper.FORWARD, style=stepper.DOUBLE)

            elif key == ord('2'):
                print("  Single step DOWN")
                self.motor._stepper_kit.stepper1.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)

            # Distance adjustments
            elif key == ord('w') or key == ord('W'):
                old_cm = test_cm
                test_cm = min(15.0, test_cm + 0.5)
                if test_cm != old_cm:
                    print_info(f"DISTANCE +0.5cm: {old_cm:.1f} → {test_cm:.1f} cm")

            elif key == ord('s') or key == ord('S'):
                old_cm = test_cm
                test_cm = max(1.0, test_cm - 0.5)
                if test_cm != old_cm:
                    print_info(f"DISTANCE -0.5cm: {old_cm:.1f} → {test_cm:.1f} cm")

            elif key == ord('a') or key == ord('A'):
                old_cm = test_cm
                test_cm = min(15.0, test_cm + 1.0)
                if test_cm != old_cm:
                    print_info(f"DISTANCE +1.0cm: {old_cm:.1f} → {test_cm:.1f} cm")

            elif key == ord('z') or key == ord('Z'):
                old_cm = test_cm
                test_cm = max(1.0, test_cm - 1.0)
                if test_cm != old_cm:
                    print_info(f"DISTANCE -1.0cm: {old_cm:.1f} → {test_cm:.1f} cm")

            # Delay adjustments
            elif key == ord('+') or key == ord('='):
                old_delay = test_delay
                test_delay = min(0.020, test_delay + 0.001)
                new_time = cm_to_steps(test_cm) * test_delay
                print(f"  DELAY +0.001s: {old_delay:.4f} → {test_delay:.4f}s (slower, ~{new_time:.1f}s)")

            elif key == ord('-') or key == ord('_'):
                old_delay = test_delay
                test_delay = max(0.001, test_delay - 0.001)
                new_time = cm_to_steps(test_cm) * test_delay
                print(f"  DELAY -0.001s: {old_delay:.4f} → {test_delay:.4f}s (faster, ~{new_time:.1f}s)")

            elif key == ord('r') or key == ord('R'):
                self.motor._lift_up = False
                print("  State reset to DOWN")

        cv2.destroyWindow('Lift Test')

        # Final summary
        test_steps = cm_to_steps(test_cm)
        est_time = test_steps * test_delay
        final_height = LIFT_START_HEIGHT_CM + test_cm

        print(f"\n" + "="*60)
        print(f"  FINAL CALIBRATED VALUES:")
        print(f"="*60)
        print(f"  Distance: {test_cm:.1f} cm ({test_steps} steps)")
        print(f"  Delay:    {test_delay:.4f}s")
        print(f"  Time:     ~{est_time:.1f}s per lift")
        print(f"  Height:   {LIFT_START_HEIGHT_CM:.1f} → {final_height:.1f} cm")
        print()
        print(f"  TO SAVE, update log.txt:")
        print(f"    LIFT_MARGIN_CM = {test_cm - (LIFT_CAN_HEIGHT_CM - LIFT_START_HEIGHT_CM):.1f}")
        print(f"    LIFT_STEP_DELAY = {test_delay}")
        print(f"  OR override directly:")
        print(f"    LIFT_STEPS = {test_steps}")
        print(f"="*60)


class TestRunner:
    """Test runner with phase unit tests."""

    def __init__(self):
        self.auto = FinalAutonomous()
        self.show_depth = False  # Toggle depth overlay with [D]
        self.click_depth = None  # (x, y, depth_m) from mouse click
        self.click_point = None  # (x, y) for drawing

    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks to show depth at that point."""
        if event == cv2.EVENT_LBUTTONDOWN:
            depth_m = self.auto.cam.get_depth(x, y)
            depth_cm = depth_m * 100
            horiz_cm = get_horizontal_distance(depth_cm)
            self.click_point = (x, y)
            self.click_depth = (depth_m, depth_cm, horiz_cm)
            print(f"  Click ({x}, {y}): depth={depth_cm:.1f}cm, horiz={horiz_cm:.1f}cm")

    def print_help(self):
        """Print available commands."""
        print("\n" + "=" * 60)
        print("AVAILABLE COMMANDS:")
        print("=" * 60)
        print("  AUTONOMOUS MODES:")
        print("  [K] - COMPETITION mode (2-stack → yellow → simple loop)")
        print("  [F] - Full autonomous (3-can STACKING mode)")
        print("  [N] - SIMPLE mode (no stacking - one can at a time)")
        print("  [Y] - SIMPLE mode with YELLOW priority")
        print("  [G] - SIMPLE mode with GREEN priority")
        print("  [R] - SIMPLE mode with RED priority")
        print("  [S] - Single-can test (one can only, then stop)")
        print()
        print("  CALIBRATION:")
        print("  [C] - Claw calibration")
        print("  [L] - Lift motor test (stepper calibration)")
        print("  [D] - Toggle depth overlay (click to see depth)")
        print()
        print("  PHASE TESTS (press number):")
        print("  [1] - Test Phase 1: SEARCH")
        print("  [2] - Test Phase 2: APPROACH")
        print("  [3] - Test Phase 3: GRAB")
        print("  [4] - Test Phase 4: BACKUP + LIFT")
        print("  [5] - Test Phase 4b: STACK")
        print("  [6] - Test Phase 5: NAVIGATE TO ZONE")
        print("  [7] - Test Phase 6: DEPOSIT")
        print("  [8] - Test FULL single-can sequence")
        print()
        print("  [ESC] - Abort current operation")
        print("  [H] - Show this help")
        print("  [Q] - Quit")
        print("=" * 60)

    def run(self):
        print("Initializing camera...")
        self.auto.cam.start()

        print("Warming up camera...")
        for i in range(10):
            img, _ = self.auto.cam.get_frames()
            if img is not None:
                print(f"  Frame {i+1}/10 received")
            time.sleep(0.1)
        print("Camera ready!")

        self.print_help()

        cv2.namedWindow('Final')
        cv2.setMouseCallback('Final', self.mouse_callback)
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

                # Depth overlay (toggle with D key)
                if self.show_depth:
                    depth_img = self.auto.cam.depth_image
                    if depth_img is not None:
                        # Normalize depth for colormap (0-3m range)
                        depth_normalized = np.clip(depth_img / 3000.0, 0, 1)
                        depth_colored = cv2.applyColorMap(
                            (depth_normalized * 255).astype(np.uint8),
                            cv2.COLORMAP_JET
                        )
                        # Blend with RGB (50% opacity)
                        disp = cv2.addWeighted(disp, 0.5, depth_colored, 0.5, 0)

                # Draw click point and depth
                if self.click_point and self.click_depth:
                    x, y = self.click_point
                    depth_m, depth_cm, horiz_cm = self.click_depth
                    # Draw crosshair
                    cv2.circle(disp, (x, y), 8, (0, 255, 0), 2)
                    cv2.line(disp, (x-12, y), (x+12, y), (0, 255, 0), 1)
                    cv2.line(disp, (x, y-12), (x, y+12), (0, 255, 0), 1)
                    # Show depth text
                    cv2.putText(disp, f"{depth_cm:.0f}cm ({horiz_cm:.0f}h)",
                               (x+10, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Status bar
                cv2.rectangle(disp, (0, 0), (640, 30), (40, 40, 40), -1)
                status_text = f"FPS:{fps} | YOLO:{len(dets)} | Blue:{len(blues)}"
                if self.auto.locked_can_color:
                    status_text += f" | LOCKED:{self.auto.locked_can_color}"
                cv2.putText(disp, status_text, (10, 22),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                # Instructions (smaller)
                cv2.rectangle(disp, (0, 35), (220, 160), (30, 30, 30), -1)
                cv2.putText(disp, "[K] COMPETITION (2-stack+yellow)", (5, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                cv2.putText(disp, "[F] 3-Stack [N] Simple loop", (5, 65),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 200), 1)
                cv2.putText(disp, "[Y]ellow [G]reen [R]ed priority", (5, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                cv2.putText(disp, "[S] Single-can test", (5, 95),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
                cv2.putText(disp, "[1-8] Phase tests", (5, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)
                cv2.putText(disp, "[C] Claw [L] Lift [D] Depth", (5, 125),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                cv2.putText(disp, "[H] Help [Q] Quit [ESC] Abort", (5, 140),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

                # Status
                if self.auto.status:
                    cv2.putText(disp, self.auto.status, (10, 460),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                cv2.imshow('Final', disp)

                k = cv2.waitKey(1) & 0xFF
                if k == ord('q') or k == ord('Q'):
                    break
                elif k == 27:  # ESC
                    self.auto.abort = True
                    print("ABORT signal sent!")
                elif k == ord('h') or k == ord('H'):
                    self.print_help()

                # === AUTONOMOUS MODES ===
                elif k == ord('k') or k == ord('K'):
                    # COMPETITION mode - 2-stack then yellow then simple loop
                    self.auto.run_competition_mode()
                elif k == ord('f') or k == ord('F'):
                    # Full stacking mode (3-can)
                    self.auto.run(stack_mode=True)
                elif k == ord('n') or k == ord('N'):
                    # Simple mode - no stacking, no color priority
                    self.auto.run_simple_mode(color_priority=None)
                elif k == ord('y') or k == ord('Y'):
                    # Simple mode with YELLOW priority (yellow > green > red)
                    self.auto.run_simple_mode(color_priority=['yellow', 'green', 'red'])
                elif k == ord('g') or k == ord('G'):
                    # Simple mode with GREEN priority (green > yellow > red)
                    self.auto.run_simple_mode(color_priority=['green', 'yellow', 'red'])
                elif k == ord('r') or k == ord('R'):
                    # Simple mode with RED priority (red > yellow > green)
                    self.auto.run_simple_mode(color_priority=['red', 'yellow', 'green'])
                elif k == ord('s') or k == ord('S'):
                    # Single-can test (old behavior)
                    self.auto.run(stack_mode=False)

                # === CALIBRATION ===
                elif k == ord('c') or k == ord('C'):
                    self.auto.test_claw()
                elif k == ord('l') or k == ord('L'):
                    self.auto.test_lift()
                elif k == ord('d') or k == ord('D'):
                    self.show_depth = not self.show_depth
                    print(f"Depth overlay: {'ON' if self.show_depth else 'OFF'}")

                # === PHASE TESTS ===
                elif k == ord('1'):
                    self.auto.test_phase_search()
                elif k == ord('2'):
                    self.auto.test_phase_approach()
                elif k == ord('3'):
                    self.auto.test_phase_grab()
                elif k == ord('4'):
                    self.auto.test_phase_backup_and_lift()
                elif k == ord('5'):
                    self.auto.test_phase_stack()
                elif k == ord('6'):
                    self.auto.test_phase_navigate_to_zone()
                elif k == ord('7'):
                    self.auto.test_phase_deposit()
                elif k == ord('8'):
                    self.auto.test_full_sequence()

        finally:
            self.auto.motor.stop()
            self.auto.cam.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    TestRunner().run()
