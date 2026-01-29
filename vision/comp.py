"""
MASLAB 2026 Competition Day - Simple Strategy (No Stacking)

SIMPLE MODE ONLY - No lift motor needed!
    For each can: Search > Approach > Grab > Backup > Zone > Deposit
    Repeat until time runs out
    Supports color priority (e.g., yellow first for more points)

This is the reliable fallback strategy when stacking is too risky.

Controls:
    [SPACE] - Start simple mode (any can)
    [Y] - Start with YELLOW priority
    [G] - Start with GREEN priority
    [R] - Start with RED priority
    [C] - Claw calibration
    [ESC] - Abort
    [Q] - Quit

All constants tunable via log.txt
"""

import cv2
import time
import math
from config import (
    FRAME_WIDTH, ANGLE,
    WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV, HEADING_KP,
    BLIND_SPOT_DEPTH_CM, FAST_APPROACH_THRESHOLD_CM,
    SLOW_APPROACH_SPEED, FAST_APPROACH_SPEED, BLIND_DRIVE_SPEED,
    LOST_CAN_BLIND_DRIVE_INCHES, BLUE_SAFETY_DISTANCE_M,
    BLUE_CROSSING_MARGIN_INCHES,
    FAST_START_INCHES, SEARCH_FORWARD_INCHES, SEARCH_FORWARD_INCHES_SUBSEQUENT,
    BACKUP_AFTER_GRAB_INCHES, BACKUP_AFTER_DEPOSIT_INCHES,
    CAMERA_TO_FRONT_OFFSET_INCHES,
)
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from motor import Motor
from claw import Claw

# =============================================================================
# COMPUTED CONSTANTS
# =============================================================================
COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_horizontal_distance(depth_cm):
    """Convert depth to horizontal distance (camera is tilted)."""
    angle_rad = math.radians(ANGLE)
    return depth_cm * math.cos(angle_rad)


def get_best_can(dets, target_color=None):
    """Find closest can, optionally filtering by color."""
    cans = [d for d in dets if d.is_can and d.depth_m > 0]
    if not cans:
        return None
    if target_color:
        color_cans = [c for c in cans if target_color in c.class_name]
        if color_cans:
            cans = color_cans
    return min(cans, key=lambda d: d.depth_m)


def blue_safe(blues):
    """Check if blue boundaries are at safe distance."""
    if not blues:
        return True, None
    nearest = min(blues, key=lambda b: b.depth_m if b.depth_m > 0 else 999)
    if nearest.depth_m > 0:
        return nearest.depth_m > BLUE_SAFETY_DISTANCE_M, nearest.depth_m
    return True, None


# =============================================================================
# SIMPLE AUTONOMOUS CLASS
# =============================================================================

class SimpleAutonomous:
    """
    Simple Strategy - One can at a time, no stacking, no lift.

    Flow per can:
        1. SEARCH - Survey ±20°, find can
        2. APPROACH - Visual steering to can, blind finish
        3. GRAB - Close claw
        4. BACKUP - Move backward
        5. NAVIGATE - Turn 180°, find zone
        6. DEPOSIT - Open claw, backup
        7. Turn 180°, repeat
    """

    def __init__(self):
        print("[INIT] Starting SimpleAutonomous...")
        self.cam = RealSenseCamera()
        self.yolo = YOLODetector()
        self.hsv = BlueBoundaryDetector()
        self.motor = Motor()
        self.claw = Claw()

        # State
        self.status = ""
        self.abort = False
        self.cans_collected = 0
        self.locked_can_color = None
        self.locked_can_depth_cm = None
        self.locked_can_x_offset = None
        self.last_survey = None

        print("[INIT] Ready!")

    def log(self, msg, level="INFO"):
        """Log with timestamp (includes milliseconds like final_test.py)."""
        timestamp = time.strftime('%H:%M:%S.') + f"{int(time.time() * 1000) % 1000:03d}"
        color = f" [{self.locked_can_color}]" if self.locked_can_color else ""
        print(f"  [{timestamp}] [{level}]{color} {msg}")
        self.status = msg

    def log_state(self):
        """Log current state for debugging."""
        self.log(f"STATE: cans={self.cans_collected}, color={self.locked_can_color}, "
                 f"depth={self.locked_can_depth_cm}cm", level="STATE")

    def _log_encoders(self, label=""):
        """Log current encoder values for debugging."""
        try:
            self.motor._init()
            left = self.motor._raven.get_motor_encoder(self.motor._L)
            right = self.motor._raven.get_motor_encoder(self.motor._R)
            left_in = left / COUNTS_PER_INCH
            right_in = right / COUNTS_PER_INCH
            self.log(f"ENC[{label}]: L={left}({left_in:.1f}in) R={right}({right_in:.1f}in)")
            return left, right
        except Exception as e:
            self.log(f"ENC[{label}]: Error - {e}", level="WARN")
            return 0, 0

    def _reset_encoders(self, label=""):
        """Reset encoders and log."""
        try:
            self.motor._init()
            self.motor._raven.set_motor_encoder(self.motor._L, 0)
            self.motor._raven.set_motor_encoder(self.motor._R, 0)
            self.log(f"ENC[{label}]: Reset to 0")
        except Exception as e:
            self.log(f"ENC[{label}]: Reset error - {e}", level="WARN")

    def frame(self):
        """Get frame with detections."""
        img, _ = self.cam.get_frames()
        if img is None:
            return None, [], []
        yolo_dets = self.yolo.detect(img, self.cam.get_depth_at_box)
        hsv_dets = self.hsv.detect(img, self.cam.get_depth)
        return img, yolo_dets, hsv_dets

    def _display(self, img, dets, blues, text=None):
        """Display frame for debugging."""
        if img is None:
            return
        disp = self.yolo.draw(img.copy())
        disp = self.hsv.draw(disp)

        cv2.rectangle(disp, (0, 0), (640, 25), (40, 40, 40), -1)
        status = f"Cans:{self.cans_collected} | YOLO:{len(dets)} | Blue:{len(blues)}"
        cv2.putText(disp, status, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if text:
            cv2.putText(disp, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        if self.status:
            cv2.putText(disp, self.status, (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow('CompDay', disp)
        if cv2.waitKey(1) & 0xFF == 27:
            self.abort = True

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

    def _safe_claw_open(self):
        """Open claw with full voltage recovery."""
        self._voltage_recovery_before_claw()
        self.claw.open()
        self._voltage_recovery_after_claw()

    def _safe_claw_close(self):
        """Close claw with full voltage recovery."""
        self._voltage_recovery_before_claw()
        self.claw.close()
        self._voltage_recovery_after_claw()

    # =========================================================================
    # PHASE 1: SURVEY
    # =========================================================================

    def _survey(self, target_color=None):
        """Survey ±20° looking for cans and zones."""
        self.log("SURVEY: Scanning ±20°...", level="SURVEY")
        self.motor.stop()
        time.sleep(0.2)

        survey_data = {
            'all_cans': [],
            'all_zones': [],
            'all_blues': [],
            'best_can': None
        }

        movements = [(20, 'right'), (-40, 'left'), (20, 'center')]

        for turn_deg, direction in movements:
            if self.abort:
                break

            if turn_deg != 0:
                try:
                    self.motor.turn(turn_deg)
                except Exception as e:
                    self.log(f"SURVEY: Turn error: {e}", level="ERROR")
                time.sleep(0.2)

            img, dets, blues = self.frame()
            if img is None:
                continue

            self._display(img, dets, blues, f"SURVEY: {direction}")

            for d in dets:
                if d.is_can and d.depth_m > 0:
                    survey_data['all_cans'].append({
                        'color': d.class_name.replace('_can', ''),
                        'depth_cm': d.depth_m * 100,
                        'x_offset': d.center[0] - FRAME_WIDTH // 2,
                        'direction': direction,
                        'confidence': d.confidence
                    })

            for d in dets:
                if d.is_zone and d.depth_m > 0:
                    survey_data['all_zones'].append({
                        'color': d.class_name.replace('_zone', ''),
                        'depth_cm': d.depth_m * 100,
                        'x_offset': d.center[0] - FRAME_WIDTH // 2,
                        'direction': direction
                    })

            for b in blues:
                if b.depth_m > 0:
                    survey_data['all_blues'].append({
                        'depth_cm': b.depth_m * 100,
                        'direction': direction
                    })

        # Find best can
        if survey_data['all_cans']:
            candidates = survey_data['all_cans']
            if target_color:
                matches = [c for c in candidates if c['color'] == target_color]
                if matches:
                    candidates = matches

            best = min(candidates, key=lambda c: c['depth_cm'])
            survey_data['best_can'] = best
            self.locked_can_color = best['color']
            self.locked_can_depth_cm = best['depth_cm']
            self.log(f"SURVEY: Found {best['color']} can @ {best['depth_cm']:.0f}cm", level="LOCK")

        self.last_survey = survey_data
        return survey_data

    # =========================================================================
    # PHASE 1B: TURN TO TARGET
    # =========================================================================

    def _turn_to_target(self, survey_data, target_type='can', target_color=None):
        """Turn toward target from survey."""
        if target_type == 'can':
            candidates = survey_data['all_cans']
        else:
            candidates = survey_data['all_zones']

        if target_color:
            candidates = [c for c in candidates if c['color'] == target_color]

        if not candidates:
            return None

        target = min(candidates, key=lambda c: c['depth_cm'])
        direction = target['direction']

        try:
            if direction == 'right':
                self.motor.turn(20)
            elif direction == 'left':
                self.motor.turn(-20)
        except Exception as e:
            self.log(f"TURN: Error: {e}", level="ERROR")
        time.sleep(0.2)

        if target_type == 'can':
            return self._align_to_can(target_color)
        else:
            return self._find_zone(target_color)

    def _find_zone(self, color):
        """Find zone after turning."""
        img, dets, _ = self.frame()
        if img is None:
            return None
        target_name = f"{color}_zone" if color else None
        for d in dets:
            if d.is_zone and d.depth_m > 0:
                if target_name is None or d.class_name == target_name:
                    return d
        return None

    # =========================================================================
    # PHASE 1C: ALIGN
    # =========================================================================

    def _align_to_can(self, target_color=None):
        """Center can in frame."""
        self.log("ALIGN: Centering...", level="ALIGN")

        for attempt in range(10):
            img, dets, _ = self.frame()
            if img is None:
                return None

            can = get_best_can(dets, target_color)
            if can is None:
                return None

            x_offset = can.center[0] - FRAME_WIDTH // 2
            if abs(x_offset) <= 40:
                self.log(f"ALIGN: Centered ({x_offset:+d}px)", level="ALIGN")
                return can

            turn_deg = -x_offset * 0.05
            turn_deg = max(-15, min(15, turn_deg))
            try:
                self.motor.turn(turn_deg)
            except Exception as e:
                self.log(f"ALIGN: Turn error: {e}", level="ERROR")
                return None
            time.sleep(0.15)

        return None

    # =========================================================================
    # PHASE 2: APPROACH (from final_test.py _approach_unified)
    # =========================================================================

    def _approach(self, target_color=None):
        """
        UNIFIED APPROACH: Align → Fast/Slow visual drive → Blind finish
        Copied from final_test.py _approach_unified (without stacking logic)

        Speed based on distance:
          - Far (>40cm):  FAST speed (60) with visual steering
          - Close (<40cm): SLOW speed (20) with visual steering
          - Blind (<35cm): Fixed 7.48in blind drive
        """
        self.log("=" * 50, level="APPROACH")
        self.log(f"APPROACH: Starting unified approach", level="APPROACH")
        self.log(f"  target_color: {target_color or 'any'}", level="APPROACH")
        self.log(f"  FAST threshold: >{FAST_APPROACH_THRESHOLD_CM}cm → speed {FAST_APPROACH_SPEED}", level="APPROACH")
        self.log(f"  SLOW threshold: <{FAST_APPROACH_THRESHOLD_CM}cm → speed {SLOW_APPROACH_SPEED}", level="APPROACH")
        self.log(f"  BLIND threshold: <{BLIND_SPOT_DEPTH_CM}cm → {LOST_CAN_BLIND_DRIVE_INCHES}in", level="APPROACH")
        self.log("=" * 50, level="APPROACH")

        # Constants (from final_test.py)
        STEERING_KP = 0.10
        MAX_STEERING = 8
        MAX_LOST_FRAMES = 5
        VISUAL_HEADING_KP = 0.01     # Encoder correction (gentler than blind)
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

        # Step 2: Check blue blocking (from final_test.py)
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

            self._display(img, dets, blues, f"APPROACH loop {loop_count}")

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
                    return self._blind_drive(LOST_CAN_BLIND_DRIVE_INCHES)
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
                BLIND_CENTER_TOLERANCE = 40  # pixels
                if abs(x_offset) > BLIND_CENTER_TOLERANCE:
                    # Not centered - keep steering
                    self.log(f"APPROACH: Near blind spot but not centered (offset={x_offset:+d}px), adjusting...", level="APPROACH")
                    steering = -x_offset * STEERING_KP
                    steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
                    left_speed = max(0, min(100, SLOW_APPROACH_SPEED - steering))
                    right_speed = max(0, min(100, SLOW_APPROACH_SPEED + steering))
                    self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
                    self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)
                    time.sleep(0.03)
                    continue

                # Centered - proceed with blind drive
                self.motor.stop()
                self.log("=" * 40, level="BLIND")
                self.log(f"APPROACH: At BLIND SPOT ({depth_cm:.0f}cm), CENTERED (offset={x_offset:+d}px)", level="BLIND")
                self._log_encoders("AT_BLIND_SPOT")

                # Calculate max blind drive based on blue (from final_test.py)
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
                return self._blind_drive(LOST_CAN_BLIND_DRIVE_INCHES, max_distance_inches=max_blind_inches)

            # Determine speed based on distance
            if depth_cm <= FAST_APPROACH_THRESHOLD_CM:
                speed = SLOW_APPROACH_SPEED
                mode = "SLOW"
            else:
                speed = FAST_APPROACH_SPEED
                mode = "FAST"

            # Visual steering
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

            # Encoder correction (from final_test.py)
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            encoder_diff = right_counts - left_counts
            encoder_correction = encoder_diff * VISUAL_HEADING_KP
            encoder_correction = max(-MAX_ENCODER_CORRECTION, min(MAX_ENCODER_CORRECTION, encoder_correction))

            # Combine: encoder correction + visual steering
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
    # PHASE 2B: BLIND DRIVE (from final_test.py _do_blind_drive)
    # =========================================================================

    def _blind_drive(self, distance_inches, max_distance_inches=None):
        """
        Drive straight forward using encoders with heading correction.
        Includes timeout and stuck detection. From final_test.py.

        Args:
            distance_inches: Target distance to drive
            max_distance_inches: Hard limit (e.g., based on blue distance). Won't exceed this.
        """
        # Apply max limit if specified (from final_test.py)
        if max_distance_inches is not None and distance_inches > max_distance_inches:
            self.log(f"BLIND: Limiting {distance_inches:.2f}in to {max_distance_inches:.2f}in (blue limit)")
            distance_inches = max_distance_inches

        self.log(f"BLIND: Starting {distance_inches:.2f}in drive at speed {BLIND_DRIVE_SPEED}...")
        target_counts = distance_inches * COUNTS_PER_INCH

        # Timeout and stuck detection config (from final_test.py)
        TIMEOUT_SEC = 5.0              # Hard timeout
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

            # Hard timeout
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
    # PHASE 3: GRAB
    # =========================================================================

    def _grab(self):
        """Close claw and verify."""
        self.log("GRAB: Closing claw...", level="GRAB")
        self._safe_claw_close()

        time.sleep(0.3)
        img, dets, _ = self.frame()

        can = get_best_can(dets) if img else None
        if can is None:
            self.log("GRAB: Verified (no can visible)", level="GRAB")
            self.cans_collected += 1
            return True

        if can.depth_m > 0:
            horiz_in = get_horizontal_distance(can.depth_m * 100) / 2.54
            if horiz_in < 6:
                self.log(f"GRAB: Verified (can close: {horiz_in:.1f}in)", level="GRAB")
                self.cans_collected += 1
                return True

        self.log("GRAB: Uncertain", level="WARN")
        return False

    # =========================================================================
    # PHASE 4: BACKUP
    # =========================================================================

    def _backup(self, distance_inches):
        """Back up specified distance."""
        self.log(f"BACKUP: {distance_inches}in...", level="BACKUP")
        self._reset_encoders("BACKUP")
        try:
            self.motor.move(-distance_inches)
        except Exception as e:
            self.log(f"BACKUP: Error: {e}", level="ERROR")
        self._log_encoders("BACKUP_END")
        time.sleep(0.2)

    # =========================================================================
    # PHASE 5: NAVIGATE TO ZONE
    # =========================================================================

    def _navigate_to_zone(self, color=None):
        """Find and approach deposit zone."""
        if color is None:
            color = self.locked_can_color or 'green'

        self.log(f"NAVIGATE: Looking for {color}_zone...", level="ZONE")

        self._reset_encoders("NAV_TURN")
        try:
            self.motor.turn(180)
        except Exception as e:
            self.log(f"NAVIGATE: Turn error: {e}", level="ERROR")
        self._log_encoders("NAV_TURN_END")
        time.sleep(0.3)

        survey = self._survey()

        if not survey['all_zones']:
            self.log("NAVIGATE: No zones found", level="WARN")
            return True

        matching = [z for z in survey['all_zones'] if z['color'] == color]
        if matching:
            zone = min(matching, key=lambda z: z['depth_cm'])
        else:
            self.log(f"NAVIGATE: No {color}_zone, using any", level="WARN")
            zone = min(survey['all_zones'], key=lambda z: z['depth_cm'])
            color = zone['color']

        self._turn_to_target(survey, target_type='zone', target_color=color)
        return self._approach_zone(color)

    # =========================================================================
    # PHASE 5B: APPROACH ZONE (from final_test.py)
    # =========================================================================

    def _approach_zone(self, color):
        """
        Visual approach to zone with precision mode for yellow.
        From final_test.py - includes loop counter, re-alignment, speed control.
        """
        is_yellow = (color == 'yellow')

        # Constants (from final_test.py)
        STEERING_KP = 0.10
        MAX_STEERING = 6
        MIN_DRIVE_SPEED = 12

        if is_yellow:
            DRIVE_SPEED = 12
            TARGET_DISTANCE = 1.0          # Stop at edge (9cm diagonal)
            CENTER_TOLERANCE = 30          # Tighter for small zone
            self.log("ZONE: Yellow - precision mode (9cm target)", level="ZONE")
        else:
            DRIVE_SPEED = 20
            TARGET_DISTANCE = 3.0
            CENTER_TOLERANCE = 40

        self.motor._init()
        target_name = f"{color}_zone"

        # Pre-alignment for yellow (from final_test.py)
        if is_yellow:
            self.log("YELLOW: Pre-aligning to zone center...", level="ZONE")
            self._align_to_zone(color, tolerance=CENTER_TOLERANCE)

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
            for d in dets:
                if d.is_zone and d.class_name == target_name and d.depth_m > 0:
                    zone = d
                    break

            if zone is None:
                self.motor.stop()
                self.log("ZONE: Lost - depositing here", level="WARN")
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

            # Yellow zone: periodic re-alignment (from final_test.py)
            if is_yellow and abs(x_offset) > CENTER_TOLERANCE:
                if loop_count % 20 == 0:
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
                    self.log(f"ZONE: Arrived ({robot_front_in:.1f}in)", level="ZONE")
                return True

            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

            # Speed based on distance error (from final_test.py)
            error = robot_front_in - TARGET_DISTANCE
            base_speed = max(MIN_DRIVE_SPEED, min(DRIVE_SPEED, error * 2))

            left_speed = max(0, min(100, base_speed - steering))
            right_speed = max(0, min(100, base_speed + steering))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            # Log for yellow (more verbose)
            if is_yellow and loop_count % 15 == 0:
                self.log(f"YELLOW: {robot_front_in:.1f}in away, offset={x_offset:+d}px, speed={base_speed:.0f}", level="ZONE")

            time.sleep(0.05)

        self.motor.stop()
        return False

    def _align_to_zone(self, color, tolerance=40):
        """
        Align robot to center on a zone (from final_test.py).
        Used for precision approach to small yellow zone.
        """
        self.log(f"ALIGN ZONE: Centering on {color}_zone...", level="ZONE")
        MAX_ATTEMPTS = 8
        target_name = f"{color}_zone"

        for attempt in range(MAX_ATTEMPTS):
            img, dets, _ = self.frame()
            if img is None:
                return False

            zone = None
            for d in dets:
                if d.is_zone and d.class_name == target_name and d.depth_m > 0:
                    zone = d
                    break

            if zone is None:
                self.log("ALIGN ZONE: Zone lost", level="WARN")
                return False

            x_offset = zone.center[0] - FRAME_WIDTH // 2

            if abs(x_offset) <= tolerance:
                self.log(f"ALIGN ZONE: Centered (offset {x_offset:+d}px)", level="ZONE")
                return True

            turn_deg = -x_offset * 0.05
            turn_deg = max(-15, min(15, turn_deg))
            try:
                self.motor.turn(turn_deg)
            except Exception as e:
                self.log(f"ALIGN ZONE: Turn error: {e}", level="ERROR")
                return False
            time.sleep(0.15)

        self.log("ALIGN ZONE: Max attempts reached", level="WARN")
        return False

    # =========================================================================
    # PHASE 6: DEPOSIT
    # =========================================================================

    def _deposit(self):
        """Release can and backup."""
        self.log("DEPOSIT: Releasing...", level="DEPOSIT")
        self._safe_claw_open()
        time.sleep(0.3)
        self._reset_encoders("DEPOSIT_BACKUP")
        try:
            self.motor.move(-BACKUP_AFTER_DEPOSIT_INCHES)
        except Exception as e:
            self.log(f"DEPOSIT: Backup error: {e}", level="ERROR")
        self._log_encoders("DEPOSIT_BACKUP_END")
        self.cans_collected = 0
        self.log("DEPOSIT: Complete", level="DEPOSIT")

    # =========================================================================
    # PHASE 7: FAST BURST (called ONCE per run, before priority search)
    # =========================================================================

    def _fast_burst(self):
        """Fast burst forward at start of run. Called ONCE before priority search."""
        img, dets, blues = self.frame()
        burst_safe = True
        if blues:
            for b in blues:
                if b.depth_m > 0 and b.depth_m < (FAST_START_INCHES / 39.37 + 0.1):
                    self.log(f"BURST: Blue at {b.depth_m*100:.0f}cm - skip!", level="WARN")
                    burst_safe = False
                    break

        if burst_safe:
            self.log(f"BURST: Fast forward {FAST_START_INCHES}in", level="SEARCH")
            self._reset_encoders("FAST_START")
            try:
                self.motor.move(FAST_START_INCHES)
            except Exception as e:
                self.log(f"BURST: Error: {e}", level="ERROR")
            self._log_encoders("FAST_END")
            time.sleep(0.2)
        else:
            self.log("BURST: Skipped (blue too close)", level="SEARCH")

    # =========================================================================
    # PHASE 8: SEARCH (survey + forward movements only, no burst)
    # =========================================================================

    def _search(self, run_number, target_color=None):
        """Find a can. No fast burst here - that's done separately."""
        self.log(f"SEARCH: Run #{run_number}, target={target_color or 'any'}", level="SEARCH")

        # Survey immediately (burst already done before priority loop)
        survey = self._survey(target_color=target_color)
        if survey['best_can']:
            can = self._turn_to_target(survey, target_type='can', target_color=target_color)
            if can:
                return can

        forward_dist = SEARCH_FORWARD_INCHES if run_number == 1 else SEARCH_FORWARD_INCHES_SUBSEQUENT

        for attempt in range(3):
            if self.abort:
                return None

            self.log(f"SEARCH: Move forward {forward_dist}in (attempt {attempt+1})", level="SEARCH")
            self._reset_encoders(f"SEARCH_FWD_{attempt}")
            try:
                self.motor.move(forward_dist)
            except Exception as e:
                self.log(f"SEARCH: Move error: {e}", level="ERROR")
            self._log_encoders(f"SEARCH_FWD_{attempt}_END")
            time.sleep(0.2)

            survey = self._survey(target_color=target_color)
            if survey['best_can']:
                can = self._turn_to_target(survey, target_type='can', target_color=target_color)
                if can:
                    return can

        if target_color:
            self.log(f"SEARCH: No {target_color}, trying any", level="SEARCH")
            survey = self._survey(target_color=None)
            if survey['best_can']:
                return self._turn_to_target(survey, target_type='can')

        self.log("SEARCH: No can found", level="WARN")
        return None

    # =========================================================================
    # MAIN RUN - SIMPLE MODE
    # =========================================================================

    def run(self, color_priority=None):
        """
        SIMPLE MODE: One can at a time, no stacking, no lift.

        Args:
            color_priority: List like ['yellow', 'green', 'red'] or None for any
        """
        print("\n" + "=" * 60)
        print("  SIMPLE MODE - Competition Day")
        if color_priority:
            print(f"  Priority: {' > '.join(color_priority)}")
        else:
            print("  Priority: Closest can")
        print("=" * 60)

        self.abort = False
        self.cans_collected = 0
        self.locked_can_color = None
        run_number = 1
        total_deposited = 0

        self.log("INIT: Opening claw...", level="INIT")
        self._safe_claw_open()

        while not self.abort:
            print(f"\n{'=' * 50}")
            print(f"  RUN #{run_number} | Total: {total_deposited}")
            print(f"{'=' * 50}")

            self.cans_collected = 0
            self.locked_can_color = None

            # FAST BURST - only on run 1, ONCE before any searches
            if run_number == 1:
                self._fast_burst()

            # SEARCH (survey + forward only, no burst)
            can = None
            if color_priority:
                for target in color_priority:
                    self.log(f"Looking for {target}...", level="SEARCH")
                    can = self._search(run_number, target_color=target)
                    if can:
                        break
                if can is None:
                    self.log("No priority color found, trying any...", level="SEARCH")
                    can = self._search(run_number, target_color=None)
            else:
                can = self._search(run_number, target_color=None)

            if can is None:
                self.log("No can found - ending", level="WARN")
                break

            # APPROACH
            if not self._approach(target_color=self.locked_can_color):
                self.log("Approach failed", level="WARN")
                run_number += 1
                continue

            # GRAB
            if not self._grab():
                self.log("Grab failed", level="WARN")
                run_number += 1
                continue

            grabbed_color = self.locked_can_color
            self.log(f"Grabbed {grabbed_color} can!", level="GRAB")

            # BACKUP (no lift!)
            self._backup(BACKUP_AFTER_GRAB_INCHES)

            # NAVIGATE TO ZONE
            self._navigate_to_zone(color=grabbed_color)

            # DEPOSIT (no lift!)
            self._deposit()

            total_deposited += 1
            self.log(f"Run #{run_number} complete. Total: {total_deposited}", level="INFO")

            # Turn for next
            self.log("Turning 180° for next run...", level="INFO")
            self._reset_encoders("NEXT_TURN")
            try:
                self.motor.turn(180)
            except Exception as e:
                self.log(f"Turn error: {e}", level="ERROR")
            self._log_encoders("NEXT_TURN_END")
            time.sleep(0.3)

            run_number += 1

        self.motor.stop()

        print(f"\n{'=' * 60}")
        print(f"  COMPLETE!")
        print(f"  Total deposited: {total_deposited}")
        print(f"  Runs: {run_number - 1}")
        print(f"{'=' * 60}")

        return total_deposited

    # =========================================================================
    # CLAW TEST
    # =========================================================================

    def test_claw(self):
        """Interactive claw test."""
        from config import CLAW_OPEN_POSITION, CLAW_CLOSE_POSITION

        print("\n" + "=" * 50)
        print("CLAW TEST")
        print(f"  Open: {CLAW_OPEN_POSITION}, Close: {CLAW_CLOSE_POSITION}")
        print("  O=Open, C=Close, +/-=Adjust, Q=Quit")
        print("=" * 50)

        test_pos = CLAW_CLOSE_POSITION
        cv2.namedWindow('Claw')

        while True:
            img, dets, blues = self.frame()
            if img is not None:
                disp = self.yolo.draw(img.copy())
                cv2.putText(disp, f"Close: {test_pos}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow('Claw', disp)

            k = cv2.waitKey(50) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('o'):
                self.claw.open()
            elif k == ord('c'):
                self.claw.set_position(test_pos)
            elif k == ord('+') or k == ord('='):
                test_pos = min(90, test_pos + 5)
                print(f"  Close position: {test_pos}")
            elif k == ord('-'):
                test_pos = max(-90, test_pos - 5)
                print(f"  Close position: {test_pos}")

        cv2.destroyWindow('Claw')
        print(f"Final position: {test_pos}")


# =============================================================================
# MAIN
# =============================================================================

class Runner:
    def __init__(self):
        self.auto = SimpleAutonomous()

    def run(self):
        print("Starting camera...")
        self.auto.cam.start()

        for i in range(10):
            self.auto.frame()
            time.sleep(0.1)

        print("\n" + "=" * 50)
        print("COMPETITION DAY - Simple Mode")
        print("=" * 50)
        print("[SPACE] Start (any can)")
        print("[Y] Yellow priority")
        print("[G] Green priority")
        print("[R] Red priority")
        print("[C] Claw test")
        print("[ESC] Abort  [Q] Quit")
        print("=" * 50)

        cv2.namedWindow('CompDay')

        try:
            while True:
                img, dets, blues = self.auto.frame()
                if img is not None:
                    disp = self.auto.yolo.draw(img.copy())
                    disp = self.auto.hsv.draw(disp)

                    cv2.rectangle(disp, (0, 0), (640, 25), (40, 40, 40), -1)
                    cv2.putText(disp, f"YOLO:{len(dets)} Blue:{len(blues)}", (10, 18),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                    cv2.rectangle(disp, (0, 30), (200, 100), (30, 30, 30), -1)
                    cv2.putText(disp, "[SPACE] Start", (5, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    cv2.putText(disp, "[Y]ellow [G]reen [R]ed", (5, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                    cv2.putText(disp, "[C] Claw [Q] Quit", (5, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

                    cv2.imshow('CompDay', disp)

                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'):
                    break
                elif k == 27:
                    self.auto.abort = True
                    print("ABORT!")
                elif k == ord(' '):
                    self.auto.run(color_priority=None)
                elif k == ord('y'):
                    self.auto.run(color_priority=['yellow', 'green', 'red'])
                elif k == ord('g'):
                    self.auto.run(color_priority=['green', 'yellow', 'red'])
                elif k == ord('r'):
                    self.auto.run(color_priority=['red', 'yellow', 'green'])
                elif k == ord('c'):
                    self.auto.test_claw()

        finally:
            self.auto.motor.stop()
            self.auto.cam.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    Runner().run()
