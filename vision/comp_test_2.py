"""
MASLAB 2026 Competition Autonomous - 2-Can Stack Strategy

STRATEGY OVERVIEW:
==================
Phase 1: 2-CAN STACK (uses lift TWICE - 2 up, 2 down)
    Can 1: Search → Approach → Grab → Backup → LIFT UP
    Can 2: Search (same color) → Approach → Drop → LIFT DOWN → Grab → LIFT UP
    Navigate to zone → LIFT DOWN → Deposit

Phase 2: YELLOW CAN (NO lift)
    Search yellow → Approach → Grab → Backup → Zone → Deposit

Phase 3: SIMPLE LOOP (NO lift, repeat until done)
    Search any → Approach → Grab → Backup → Zone → Deposit → Repeat

LIFT BUDGET: Only 4 operations total (2 up + 2 down), ALL in Phase 1

Controls:
    [SPACE] - Start competition mode
    [ESC] - Abort
    [Q] - Quit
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
    BACKUP_AFTER_GRAB_INCHES, BACKUP_AFTER_DEPOSIT_INCHES, STACK_BACKUP_INCHES,
    CAMERA_TO_FRONT_OFFSET_INCHES,
    LIFT_STEP_DELAY, LEAD_SCREW_CM_PER_REV, STEPPER_STEPS_PER_REV,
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
    """
    Convert depth from camera to horizontal distance on ground.
    Camera is tilted at ANGLE degrees from horizontal.
    """
    angle_rad = math.radians(ANGLE)
    horizontal_cm = depth_cm * math.cos(angle_rad)
    return horizontal_cm


def get_best_can(dets, target_color=None):
    """
    Find the best (closest) can from detections.

    Args:
        dets: List of detections
        target_color: If set, prefer this color (e.g., 'yellow', 'green', 'red')

    Returns:
        Detection object or None
    """
    cans = [d for d in dets if d.is_can and d.depth_m > 0]
    if not cans:
        return None

    # Filter by color if specified
    if target_color:
        color_cans = [c for c in cans if target_color in c.class_name]
        if color_cans:
            cans = color_cans

    return min(cans, key=lambda d: d.depth_m)


def blue_safe(blues):
    """
    Check if blue boundaries are at safe distance.
    Returns (is_safe, nearest_blue_m).
    """
    if not blues:
        return True, None
    nearest = min(blues, key=lambda b: b.depth_m if b.depth_m > 0 else 999)
    if nearest.depth_m > 0:
        is_safe = nearest.depth_m > BLUE_SAFETY_DISTANCE_M
        return is_safe, nearest.depth_m
    return True, None


# =============================================================================
# MAIN COMPETITION CLASS
# =============================================================================

class CompetitionAutonomous:
    """
    2-Can Stack Competition Strategy

    Optimized for limited lift operations (only 4 total).
    """

    def __init__(self):
        print("[INIT] Initializing hardware...")
        self.cam = RealSenseCamera()
        self.yolo = YOLODetector()
        self.hsv = BlueBoundaryDetector()
        self.motor = Motor()
        self.claw = Claw()

        # State tracking
        self.status = ""
        self.abort = False
        self.cans_collected = 0

        # Locked can info (from survey)
        self.locked_can_color = None
        self.locked_can_depth_cm = None
        self.locked_can_x_offset = None

        # Survey data
        self.last_survey = None

        # Lift tracking
        self.lift_ups_used = 0
        self.lift_downs_used = 0

        print("[INIT] Hardware initialized")

    # =========================================================================
    # LOGGING
    # =========================================================================

    def log(self, msg, level="INFO"):
        """Log message with timestamp."""
        timestamp = time.strftime('%H:%M:%S')
        color_info = f" [{self.locked_can_color}]" if self.locked_can_color else ""
        print(f"[{timestamp}] [{level}]{color_info} {msg}")
        self.status = msg

    # =========================================================================
    # FRAME ACQUISITION
    # =========================================================================

    def frame(self):
        """
        Get current frame with all detections.

        Returns:
            (image, yolo_detections, blue_detections)

        CONCERNS:
            - Camera may return None if not ready
            - YOLO inference takes ~50-100ms
            - Blue HSV detection is fast but lighting-sensitive
        """
        img, _ = self.cam.get_frames()
        if img is None:
            return None, [], []
        yolo_dets = self.yolo.detect(img, self.cam.get_depth_at_box)
        hsv_dets = self.hsv.detect(img, self.cam.get_depth)
        return img, yolo_dets, hsv_dets

    # =========================================================================
    # CLAW OPERATIONS (with voltage recovery)
    # =========================================================================

    def _safe_claw_open(self):
        """
        Open claw with voltage recovery.

        SEQUENCE:
            1. Stop motors (prevent voltage sag)
            2. Wait 0.5s for voltage to stabilize
            3. Open claw
            4. Wait 0.8s for power recovery
            5. Force motor reinit

        CONCERNS:
            - Claw servo draws significant current
            - Without recovery, motors may brown out
            - Takes ~1.5s total - factor into timing
        """
        self.motor.stop()
        time.sleep(0.5)
        self.claw.open()
        time.sleep(0.8)
        self.motor._raven = None  # Force reinit

    def _safe_claw_close(self):
        """
        Close claw with voltage recovery.

        Same concerns as _safe_claw_open.
        """
        self.motor.stop()
        time.sleep(0.5)
        self.claw.close()
        time.sleep(0.8)
        self.motor._raven = None  # Force reinit

    # =========================================================================
    # PHASE 1A: SURVEY - Look around to find cans/zones
    # =========================================================================

    def phase_survey(self, target_color=None):
        """
        Survey surroundings: look right 20°, left 20°, return to center.

        SEQUENCE:
            1. Stop and stabilize
            2. Turn RIGHT 20° → scan
            3. Turn LEFT 40° (to left 20°) → scan
            4. Turn RIGHT 20° (back to center)
            5. At each position: detect cans, zones, blues

        Args:
            target_color: Prefer cans of this color (e.g., 'yellow')

        Returns:
            dict with 'all_cans', 'all_zones', 'best_can', etc.

        CONCERNS:
            - Turn accuracy depends on IMU calibration
            - Takes ~3-5 seconds total
            - May miss cans if they're at exact boundary of scan
            - Detections are snapshots - cans may move (other robots)
        """
        self.log("SURVEY: Starting ±20° scan...", level="SURVEY")
        self.motor.stop()
        time.sleep(0.2)

        survey_data = {
            'all_cans': [],
            'all_zones': [],
            'all_blues': [],
            'best_can': None,
            'directions': {}
        }

        # Scan sequence: right → left → center
        movements = [
            (20, 'right'),    # Turn right 20°
            (-40, 'left'),    # Turn left 40° (now at left 20°)
            (20, 'center'),   # Turn right 20° (back to center)
        ]

        for turn_deg, direction in movements:
            if self.abort:
                break

            # Turn
            if turn_deg != 0:
                self.log(f"SURVEY: Turning {turn_deg:+d}° to {direction}", level="SURVEY")
                self.motor.turn(turn_deg)
                time.sleep(0.2)

            # Get detections
            img, dets, blues = self.frame()
            if img is None:
                continue

            # Process cans
            for d in dets:
                if d.is_can and d.depth_m > 0:
                    can_info = {
                        'color': d.class_name.replace('_can', ''),
                        'depth_cm': d.depth_m * 100,
                        'x_offset': d.center[0] - FRAME_WIDTH // 2,
                        'direction': direction,
                        'confidence': d.confidence
                    }
                    survey_data['all_cans'].append(can_info)
                    self.log(f"  Found {can_info['color']} can @ {can_info['depth_cm']:.0f}cm [{direction}]", level="DETECT")

            # Process zones
            for d in dets:
                if d.is_zone and d.depth_m > 0:
                    zone_info = {
                        'color': d.class_name.replace('_zone', ''),
                        'depth_cm': d.depth_m * 100,
                        'x_offset': d.center[0] - FRAME_WIDTH // 2,
                        'direction': direction
                    }
                    survey_data['all_zones'].append(zone_info)
                    self.log(f"  Found {zone_info['color']} zone @ {zone_info['depth_cm']:.0f}cm [{direction}]", level="DETECT")

            # Process blues
            for b in blues:
                if b.depth_m > 0:
                    survey_data['all_blues'].append({
                        'depth_cm': b.depth_m * 100,
                        'direction': direction
                    })

            survey_data['directions'][direction] = len([d for d in dets if d.is_can])

        # Find best can
        if survey_data['all_cans']:
            candidates = survey_data['all_cans']

            # Prefer target color if specified
            if target_color:
                color_matches = [c for c in candidates if c['color'] == target_color]
                if color_matches:
                    candidates = color_matches
                    self.log(f"SURVEY: Found {len(color_matches)} {target_color} cans", level="SURVEY")

            # Pick closest
            best = min(candidates, key=lambda c: c['depth_cm'])
            survey_data['best_can'] = best

            # Lock onto this can
            self.locked_can_color = best['color']
            self.locked_can_depth_cm = best['depth_cm']
            self.locked_can_x_offset = best['x_offset']

            self.log(f"SURVEY: Locked on {best['color']} can @ {best['depth_cm']:.0f}cm", level="LOCK")

        self.last_survey = survey_data
        return survey_data

    # =========================================================================
    # PHASE 1B: TURN TO TARGET - Face the target found in survey
    # =========================================================================

    def phase_turn_to_target(self, survey_data, target_type='can', target_color=None):
        """
        Turn toward a target found in survey.

        SEQUENCE:
            1. Find target in survey data
            2. Determine turn angle based on direction
            3. Execute turn
            4. Re-detect to confirm

        Args:
            survey_data: Result from phase_survey()
            target_type: 'can' or 'zone'
            target_color: Filter by color

        Returns:
            Detection if found after turning, None otherwise

        CONCERNS:
            - Survey data is stale after turning
            - Target may have moved
            - Turn may overshoot/undershoot
        """
        # Get candidates
        if target_type == 'can':
            candidates = survey_data['all_cans']
        else:
            candidates = survey_data['all_zones']

        # Filter by color
        if target_color:
            candidates = [c for c in candidates if c['color'] == target_color]

        if not candidates:
            self.log(f"TURN: No {target_color or ''} {target_type} in survey", level="WARN")
            return None

        # Pick closest
        target = min(candidates, key=lambda c: c['depth_cm'])

        # Determine turn angle
        direction = target['direction']
        if direction == 'right':
            turn_angle = 20
        elif direction == 'left':
            turn_angle = -20
        else:
            turn_angle = 0

        # Execute turn
        if turn_angle != 0:
            self.log(f"TURN: Turning {turn_angle:+d}° toward {target_type}", level="TURN")
            self.motor.turn(turn_angle)
            time.sleep(0.2)

        # Re-detect
        return self.phase_align(target_color)

    # =========================================================================
    # PHASE 1C: ALIGN - Center target in frame
    # =========================================================================

    def phase_align(self, target_color=None):
        """
        Align robot so target is centered in frame.

        SEQUENCE:
            1. Get frame and find target
            2. Calculate x offset from center
            3. If centered (within tolerance) → done
            4. Else: small turn toward target, repeat

        Args:
            target_color: Filter by color

        Returns:
            Detection if aligned, None if lost

        CONCERNS:
            - Max 10 attempts to prevent infinite loop
            - Target may move during alignment
            - Small turns may accumulate error
            - Tolerance of 40px = ~5° off center
        """
        self.log("ALIGN: Centering target...", level="ALIGN")
        CENTER_TOLERANCE = 40  # pixels
        MAX_ATTEMPTS = 10

        for attempt in range(MAX_ATTEMPTS):
            img, dets, _ = self.frame()
            if img is None:
                return None

            # Find target can
            can = get_best_can(dets, target_color)
            if can is None:
                self.log("ALIGN: Target lost", level="WARN")
                return None

            # Check offset
            x_offset = can.center[0] - FRAME_WIDTH // 2

            if abs(x_offset) <= CENTER_TOLERANCE:
                self.log(f"ALIGN: Centered (offset {x_offset:+d}px)", level="ALIGN")
                return can

            # Calculate turn
            turn_deg = -x_offset * 0.05  # ~0.05 deg per pixel
            turn_deg = max(-15, min(15, turn_deg))

            self.log(f"ALIGN: offset={x_offset:+d}px, turning {turn_deg:+.1f}°", level="ALIGN")
            self.motor.turn(turn_deg)
            time.sleep(0.15)

        self.log("ALIGN: Max attempts reached", level="WARN")
        return None

    # =========================================================================
    # PHASE 2: APPROACH - Drive toward target with visual steering
    # =========================================================================

    def phase_approach(self, target_color=None, for_stacking=False):
        """
        Approach target using visual steering until close enough for grab.

        SEQUENCE:
            1. Align to target
            2. Check blue boundaries blocking path
            3. Visual steering loop:
               - Get frame, find target
               - Calculate steering from x offset
               - Speed based on distance (fast >40cm, slow <40cm)
               - Drive with differential steering
            4. When target enters blind spot (<35cm) → blind drive

        Args:
            target_color: Follow this color can
            for_stacking: If True, use slow speed (already close)

        Returns:
            True if approach succeeded

        CONCERNS:
            - Target may be occluded or move
            - Blue boundary may block path
            - Blind spot at <35cm requires encoder-only drive
            - Lost target for 5+ frames triggers blind drive
            - Loop runs at ~30Hz, logs every 10 loops
        """
        self.log("APPROACH: Starting...", level="APPROACH")

        # Step 1: Align
        can = self.phase_align(target_color)
        if can is None:
            self.log("APPROACH: Alignment failed", level="ERROR")
            return False

        depth_cm = can.depth_m * 100
        self.log(f"APPROACH: Aligned, target at {depth_cm:.0f}cm", level="APPROACH")

        # Step 2: Check blue blocking
        img, dets, blues = self.frame()
        if blues:
            for b in blues:
                if b.depth_m > 0 and b.depth_m < can.depth_m + 0.2:
                    self.log(f"APPROACH: Blue blocking at {b.depth_m*100:.0f}cm!", level="WARN")
                    # Could return False here, but let's try anyway

        # Step 3: Visual approach loop
        self.motor._init()
        STEERING_KP = 0.10
        MAX_STEERING = 8
        MAX_LOST_FRAMES = 5

        lost_frames = 0
        loop_count = 0

        while not self.abort:
            loop_count += 1

            img, dets, blues = self.frame()
            if img is None:
                self.motor.stop()
                return False

            # Find target
            can = get_best_can(dets, target_color)

            # Handle lost target
            if can is None or can.depth_m <= 0:
                lost_frames += 1
                self.log(f"APPROACH: Target lost ({lost_frames}/{MAX_LOST_FRAMES})", level="WARN")
                if lost_frames >= MAX_LOST_FRAMES:
                    self.motor.stop()
                    self.log("APPROACH: Triggering blind drive", level="APPROACH")
                    return self.phase_blind_drive(LOST_CAN_BLIND_DRIVE_INCHES)
                time.sleep(0.03)
                continue

            lost_frames = 0
            depth_cm = can.depth_m * 100
            x_offset = can.center[0] - FRAME_WIDTH // 2

            # Update locked info
            self.locked_can_depth_cm = depth_cm
            self.locked_can_x_offset = x_offset

            # Check blind spot threshold
            if depth_cm <= BLIND_SPOT_DEPTH_CM:
                # Must be centered before going blind
                if abs(x_offset) > 40:
                    self.log(f"APPROACH: Near blind but not centered ({x_offset:+d}px)", level="APPROACH")
                    # Keep steering
                    steering = -x_offset * STEERING_KP
                    steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
                    self.motor._raven.set_motor_speed_factor(self.motor._L, SLOW_APPROACH_SPEED - steering, reverse=True)
                    self.motor._raven.set_motor_speed_factor(self.motor._R, SLOW_APPROACH_SPEED + steering, reverse=False)
                    time.sleep(0.03)
                    continue

                # Centered - go blind
                self.motor.stop()
                self.log(f"APPROACH: At blind spot ({depth_cm:.0f}cm), centered", level="APPROACH")
                return self.phase_blind_drive(LOST_CAN_BLIND_DRIVE_INCHES)

            # Determine speed
            if for_stacking or depth_cm <= FAST_APPROACH_THRESHOLD_CM:
                speed = SLOW_APPROACH_SPEED
            else:
                speed = FAST_APPROACH_SPEED

            # Visual steering
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

            left_speed = max(0, min(100, speed - steering))
            right_speed = max(0, min(100, speed + steering))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            # Log periodically
            if loop_count % 10 == 0:
                self.log(f"APPROACH: {depth_cm:.0f}cm, offset={x_offset:+d}px, speed={speed}", level="APPROACH")

            time.sleep(0.03)

        self.motor.stop()
        return False

    # =========================================================================
    # PHASE 2B: BLIND DRIVE - Encoder-based drive when camera can't see
    # =========================================================================

    def phase_blind_drive(self, distance_inches):
        """
        Drive straight forward using only encoders (no vision).

        SEQUENCE:
            1. Reset encoders
            2. Drive forward with heading correction
            3. Stop when target distance reached

        Args:
            distance_inches: How far to drive (7.48in is calibrated value)

        Returns:
            True if completed

        CONCERNS:
            - No visual feedback - can't correct for target movement
            - Relies on encoder accuracy
            - Heading correction prevents drift but not perfect
            - 5 second timeout prevents getting stuck
            - Stuck detection boosts speed if no progress
        """
        self.log(f"BLIND: Driving {distance_inches:.2f}in...", level="BLIND")

        target_counts = distance_inches * COUNTS_PER_INCH
        TIMEOUT_SEC = 5.0
        STUCK_THRESHOLD = 0.3

        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)

        start_time = time.time()
        last_progress_time = start_time
        last_counts = 0
        speed = BLIND_DRIVE_SPEED

        while True:
            if self.abort:
                self.motor.stop()
                return False

            elapsed = time.time() - start_time
            if elapsed > TIMEOUT_SEC:
                self.motor.stop()
                self.log(f"BLIND: Timeout after {elapsed:.1f}s", level="WARN")
                return False

            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            avg_counts = (left_counts + right_counts) / 2

            if avg_counts >= target_counts:
                break

            # Stuck detection
            if elapsed > 0.5:
                if avg_counts > last_counts + 10:
                    last_progress_time = time.time()
                    last_counts = avg_counts
                elif time.time() - last_progress_time > STUCK_THRESHOLD:
                    if speed < 30:
                        speed = min(speed + 10, 30)
                        self.log(f"BLIND: Stuck, boosting to {speed}", level="WARN")
                        last_progress_time = time.time()

            # Heading correction
            diff = right_counts - left_counts
            correction = diff * HEADING_KP
            correction = max(-5, min(5, correction))

            left_speed = max(0, min(100, speed + correction))
            right_speed = max(0, min(100, speed - correction))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            time.sleep(0.01)

        self.motor.stop()
        actual = avg_counts / COUNTS_PER_INCH
        self.log(f"BLIND: Complete, drove {actual:.2f}in", level="BLIND")
        return True

    # =========================================================================
    # PHASE 3: GRAB - Close claw on target
    # =========================================================================

    def phase_grab(self):
        """
        Close claw to grab the can.

        SEQUENCE:
            1. Close claw with voltage recovery
            2. Wait for can to settle
            3. Verify grab succeeded

        Returns:
            True if grab verified

        CONCERNS:
            - Claw may not fully close on can
            - Can may slip out
            - Verification checks if can is still visible (shouldn't be if grabbed)
            - Takes ~2 seconds total
        """
        self.log("GRAB: Closing claw...", level="GRAB")
        self._safe_claw_close()

        # Verify
        self.log("GRAB: Verifying...", level="GRAB")
        time.sleep(0.3)

        img, dets, _ = self.frame()
        if img is None:
            return True  # Can't verify, assume success

        can = get_best_can(dets)
        if can is None:
            self.log("GRAB: Verified - no can visible (in claw)", level="GRAB")
            self.cans_collected += 1
            return True

        # Can visible - check if very close (in claw)
        if can.depth_m > 0:
            horiz_in = get_horizontal_distance(can.depth_m * 100) / 2.54
            if horiz_in < 6:
                self.log(f"GRAB: Verified - can very close ({horiz_in:.1f}in)", level="GRAB")
                self.cans_collected += 1
                return True

            self.log(f"GRAB: Uncertain - can at {horiz_in:.1f}in", level="WARN")
            return False

        self.cans_collected += 1
        return True

    # =========================================================================
    # PHASE 4: BACKUP - Move backward after grabbing
    # =========================================================================

    def phase_backup(self, distance_inches):
        """
        Back up a specified distance.

        Args:
            distance_inches: How far to back up

        CONCERNS:
            - May bump into obstacles behind
            - No rear sensors - driving blind
        """
        self.log(f"BACKUP: Moving back {distance_inches}in...", level="BACKUP")
        self.motor.move(-distance_inches)
        time.sleep(0.2)
        self.log("BACKUP: Complete", level="BACKUP")

    # =========================================================================
    # PHASE 5: LIFT UP - Raise the claw
    # =========================================================================

    def phase_lift_up(self):
        """
        Raise the lift mechanism.

        SEQUENCE:
            1. Initialize stepper (powers HAT)
            2. Step motor FORWARD
            3. Release stepper (prevent overheating)

        Returns:
            True if successful

        CONCERNS:
            - Takes ~6 seconds (2000 steps @ 0.003s)
            - Motor draws significant current
            - Must release after to prevent overheating
            - Track lift_ups_used to stay within budget
        """
        if self.lift_ups_used >= 2:
            self.log("LIFT UP: Budget exceeded (2 max)!", level="ERROR")
            return False

        self.log(f"LIFT UP: Starting (#{self.lift_ups_used + 1} of 2)...", level="LIFT")

        if self.motor.lift_up():
            self.lift_ups_used += 1
            self.log(f"LIFT UP: Complete (used {self.lift_ups_used}/2)", level="LIFT")
            return True
        else:
            self.log("LIFT UP: Failed!", level="ERROR")
            return False

    # =========================================================================
    # PHASE 6: LIFT DOWN - Lower the claw
    # =========================================================================

    def phase_lift_down(self):
        """
        Lower the lift mechanism.

        Returns:
            True if successful

        CONCERNS:
            - Same timing/power concerns as lift_up
            - Gravity assists but controlled descent
            - Track lift_downs_used to stay within budget
        """
        if self.lift_downs_used >= 2:
            self.log("LIFT DOWN: Budget exceeded (2 max)!", level="ERROR")
            return False

        self.log(f"LIFT DOWN: Starting (#{self.lift_downs_used + 1} of 2)...", level="LIFT")

        if self.motor.lift_down():
            self.lift_downs_used += 1
            self.log(f"LIFT DOWN: Complete (used {self.lift_downs_used}/2)", level="LIFT")
            return True
        else:
            self.log("LIFT DOWN: Failed!", level="ERROR")
            return False

    # =========================================================================
    # PHASE 7: NAVIGATE TO ZONE - Turn and find matching zone
    # =========================================================================

    def phase_navigate_to_zone(self, color=None):
        """
        Find and approach the deposit zone.

        SEQUENCE:
            1. Turn 180° (zones typically behind us)
            2. Survey for zones
            3. Turn toward matching zone
            4. Approach zone

        Args:
            color: Target zone color (defaults to locked_can_color)

        Returns:
            True if reached zone

        CONCERNS:
            - Zone may not be visible after 180° turn
            - Uses fallback to ANY zone if matching not found
            - Yellow zone is tiny (9cm) - special handling
        """
        if color is None:
            color = self.locked_can_color or 'green'

        self.log(f"NAVIGATE: Looking for {color}_zone...", level="ZONE")

        # Turn 180°
        self.log("NAVIGATE: Turning 180°...", level="ZONE")
        self.motor.turn(180)
        time.sleep(0.3)

        # Survey for zones
        survey = self.phase_survey()

        if not survey['all_zones']:
            self.log("NAVIGATE: No zones found!", level="WARN")
            return True  # Deposit here anyway

        # Find matching zone
        matching = [z for z in survey['all_zones'] if z['color'] == color]

        if matching:
            zone = min(matching, key=lambda z: z['depth_cm'])
            self.log(f"NAVIGATE: Found {color}_zone @ {zone['depth_cm']:.0f}cm", level="ZONE")
        else:
            # Fallback to any zone
            self.log(f"NAVIGATE: No {color}_zone, using closest zone", level="WARN")
            zone = min(survey['all_zones'], key=lambda z: z['depth_cm'])
            color = zone['color']

        # Turn to zone
        self.phase_turn_to_target(survey, target_type='zone', target_color=color)

        # Approach zone
        return self.phase_approach_zone(color)

    # =========================================================================
    # PHASE 7B: APPROACH ZONE - Drive to zone for deposit
    # =========================================================================

    def phase_approach_zone(self, color):
        """
        Approach zone using visual steering.

        Args:
            color: Zone color

        Returns:
            True if reached zone

        CONCERNS:
            - Yellow zone is only 9cm - need precision!
            - Stop at edge for yellow, inside for others
            - May lose zone detection - deposit wherever we are
        """
        is_yellow = (color == 'yellow')

        if is_yellow:
            # Precision mode for tiny yellow zone
            TARGET_DISTANCE = 1.0  # Stop at edge
            DRIVE_SPEED = 12
            self.log("ZONE APPROACH: Yellow zone - precision mode!", level="ZONE")
        else:
            TARGET_DISTANCE = 3.0  # Stop inside
            DRIVE_SPEED = 20

        self.motor._init()
        target_name = f"{color}_zone"

        while not self.abort:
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
                self.log("ZONE APPROACH: Lost zone - depositing here", level="WARN")
                return True

            # Blue safety
            safe, _ = blue_safe(blues)
            if not safe:
                self.motor.stop()
                return True

            # Calculate distance
            depth_m = zone.depth_m
            horiz_cm = get_horizontal_distance(depth_m * 100)
            horiz_in = horiz_cm / 2.54
            robot_front_in = horiz_in - CAMERA_TO_FRONT_OFFSET_INCHES

            if robot_front_in <= TARGET_DISTANCE:
                self.motor.stop()
                self.log(f"ZONE APPROACH: Arrived ({robot_front_in:.1f}in)", level="ZONE")
                return True

            # Visual steering
            x_offset = zone.center[0] - FRAME_WIDTH // 2
            steering = -x_offset * 0.10
            steering = max(-6, min(6, steering))

            left_speed = max(0, min(100, DRIVE_SPEED - steering))
            right_speed = max(0, min(100, DRIVE_SPEED + steering))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            time.sleep(0.05)

        self.motor.stop()
        return False

    # =========================================================================
    # PHASE 8: DEPOSIT - Release cans in zone
    # =========================================================================

    def phase_deposit(self, use_lift=False):
        """
        Release cans into the zone.

        SEQUENCE:
            1. If use_lift and lift is up: lower lift
            2. Open claw
            3. Back up

        Args:
            use_lift: Whether to lower lift before releasing

        CONCERNS:
            - Cans may tip over when released
            - Backing up may knock cans out of zone
        """
        self.log("DEPOSIT: Releasing...", level="DEPOSIT")

        # Lower if needed
        if use_lift and self.motor._lift_up:
            self.phase_lift_down()
            time.sleep(0.3)

        # Open claw
        self._safe_claw_open()
        time.sleep(0.3)

        # Backup
        self.motor.move(-BACKUP_AFTER_DEPOSIT_INCHES)

        deposited = self.cans_collected
        self.cans_collected = 0
        self.log(f"DEPOSIT: Released {deposited} can(s)", level="DEPOSIT")
        return deposited

    # =========================================================================
    # PARTIAL LIFT - Small adjustment after stacking phase
    # =========================================================================

    def lower_claw_partial(self, cm):
        """
        Lower claw by a specific amount (not full lift cycle).

        Used after stacking to reset claw to ground level.
        Does NOT count toward lift budget.

        Args:
            cm: How many cm to lower
        """
        from adafruit_motor import stepper

        steps = int((cm / LEAD_SCREW_CM_PER_REV) * STEPPER_STEPS_PER_REV)
        self.log(f"PARTIAL LOWER: {cm}cm = {steps} steps", level="LIFT")

        try:
            self.motor._init_stepper()
            for i in range(steps):
                self.motor._stepper_kit.stepper1.onestep(
                    direction=stepper.BACKWARD,
                    style=stepper.DOUBLE
                )
                time.sleep(LIFT_STEP_DELAY)
            self.motor._stepper_kit.stepper1.release()
            self.log("PARTIAL LOWER: Complete", level="LIFT")
        except Exception as e:
            self.log(f"PARTIAL LOWER: Error - {e}", level="ERROR")

    # =========================================================================
    # MAIN COMPETITION SEQUENCE
    # =========================================================================

    def run(self):
        """
        MAIN COMPETITION SEQUENCE

        PHASE 1: 2-CAN STACK
            Can 1: Survey → Approach → Grab → Backup → LIFT UP
            Can 2: Survey → Approach → Open → LIFT DOWN → Grab → LIFT UP
            Navigate → LIFT DOWN → Deposit

        PHASE 2: YELLOW CAN (no lift)
            Survey yellow → Approach → Grab → Backup → Zone → Deposit

        PHASE 3: SIMPLE LOOP (no lift)
            Repeat: Survey → Approach → Grab → Backup → Zone → Deposit
        """
        print("\n" + "=" * 70)
        print("  COMPETITION MODE - 2-Can Stack Strategy")
        print("  Lift budget: 2 UP + 2 DOWN")
        print("=" * 70)

        # Reset
        self.abort = False
        self.cans_collected = 0
        self.lift_ups_used = 0
        self.lift_downs_used = 0
        total_deposited = 0

        # Initialize
        self.log("INIT: Opening claw...", level="INIT")
        self._safe_claw_open()
        if self.motor._lift_up:
            self.motor.lift_down()
            time.sleep(0.3)

        # =================================================================
        # PHASE 1: 2-CAN STACK
        # =================================================================
        print(f"\n{'=' * 60}")
        print("  PHASE 1: 2-CAN STACK")
        print(f"{'=' * 60}")

        stack_color = None
        phase1_success = False

        # ----- CAN 1 -----
        self.log("\n--- CAN 1: Search → Approach → Grab → Backup → Lift ---", level="CAN1")

        # Survey
        survey = self.phase_survey(target_color=None)
        if survey['best_can'] and not self.abort:
            stack_color = self.locked_can_color
            self.log(f"CAN 1: Found {stack_color} can", level="CAN1")

            # Turn to target
            self.phase_turn_to_target(survey, target_type='can', target_color=stack_color)

            # Approach
            if self.phase_approach(target_color=stack_color):
                # Grab
                if self.phase_grab():
                    self.log(f"CAN 1: Grabbed {stack_color} can!", level="CAN1")

                    # Backup
                    self.phase_backup(STACK_BACKUP_INCHES)

                    # LIFT UP #1
                    if self.phase_lift_up():

                        # ----- CAN 2 -----
                        self.log("\n--- CAN 2: Search → Approach → Stack ---", level="CAN2")

                        # Survey for same color
                        survey2 = self.phase_survey(target_color=stack_color)
                        if survey2['best_can'] and not self.abort:
                            self.log(f"CAN 2: Found another {stack_color} can", level="CAN2")

                            # Turn to target
                            self.phase_turn_to_target(survey2, target_type='can', target_color=stack_color)

                            # Approach (slow - for stacking)
                            if self.phase_approach(target_color=stack_color, for_stacking=True):

                                # STACK SEQUENCE
                                self.log("CAN 2: Stacking sequence...", level="STACK")

                                # Open claw (drop can 1 onto can 2)
                                self.log("STACK: Opening claw...", level="STACK")
                                self._safe_claw_open()
                                time.sleep(0.3)

                                # LIFT DOWN #1
                                if self.phase_lift_down():
                                    time.sleep(0.3)

                                    # Grab the stack
                                    self.log("STACK: Grabbing stack...", level="STACK")
                                    self._safe_claw_close()
                                    self.cans_collected = 2
                                    self.log("STACK: Holding 2 cans!", level="STACK")

                                    # LIFT UP #2
                                    if self.phase_lift_up():
                                        phase1_success = True
                                    else:
                                        self.log("STACK: Lift up #2 failed", level="WARN")
                                else:
                                    self.log("STACK: Lift down failed", level="WARN")
                            else:
                                self.log("CAN 2: Approach failed", level="WARN")
                        else:
                            self.log(f"CAN 2: No more {stack_color} cans", level="WARN")
                    else:
                        self.log("CAN 1: Lift up failed", level="WARN")
                else:
                    self.log("CAN 1: Grab failed", level="WARN")
            else:
                self.log("CAN 1: Approach failed", level="WARN")
        else:
            self.log("CAN 1: No can found", level="WARN")

        # ----- DEPOSIT 2-CAN STACK -----
        if self.cans_collected > 0 and not self.abort:
            self.log("\n--- DEPOSITING STACK ---", level="DEPOSIT")

            # Navigate to zone
            self.phase_navigate_to_zone(color=stack_color)

            # Deposit with lift down
            deposited = self.phase_deposit(use_lift=True)
            total_deposited += deposited

            self.log(f"PHASE 1 COMPLETE: Deposited {deposited} cans", level="PHASE1")

        # Partial lower for ground grabs
        self.log("\nAdjusting claw for ground level...", level="ADJUST")
        self.lower_claw_partial(3.0)

        # Turn for next phase
        self.motor.turn(180)
        time.sleep(0.3)

        self.log(f"\nLift budget: {self.lift_ups_used}/2 up, {self.lift_downs_used}/2 down", level="INFO")
        self.log("NO MORE LIFT OPERATIONS FROM HERE!", level="INFO")

        # =================================================================
        # PHASE 2: YELLOW CAN (no lift)
        # =================================================================
        if not self.abort:
            print(f"\n{'=' * 60}")
            print("  PHASE 2: YELLOW CAN (No Lift)")
            print(f"{'=' * 60}")

            self.log("\n--- YELLOW: Search → Approach → Grab → Zone → Deposit ---", level="YELLOW")
            self.cans_collected = 0
            self.locked_can_color = None

            survey = self.phase_survey(target_color='yellow')
            if survey['best_can'] and not self.abort:
                self.log("YELLOW: Found yellow can!", level="YELLOW")

                self.phase_turn_to_target(survey, target_type='can', target_color='yellow')

                if self.phase_approach(target_color='yellow'):
                    if self.phase_grab():
                        self.log("YELLOW: Grabbed!", level="YELLOW")

                        self.phase_backup(BACKUP_AFTER_GRAB_INCHES)
                        self.phase_navigate_to_zone(color='yellow')
                        deposited = self.phase_deposit(use_lift=False)
                        total_deposited += deposited
                    else:
                        self.log("YELLOW: Grab failed", level="WARN")
                else:
                    self.log("YELLOW: Approach failed", level="WARN")
            else:
                self.log("YELLOW: No yellow can found", level="WARN")

            self.motor.turn(180)
            time.sleep(0.3)

        # =================================================================
        # PHASE 3: SIMPLE LOOP (no lift)
        # =================================================================
        simple_run = 1
        while not self.abort:
            print(f"\n{'=' * 60}")
            print(f"  PHASE 3: SIMPLE LOOP (Run #{simple_run})")
            print(f"  Total deposited: {total_deposited}")
            print(f"{'=' * 60}")

            self.cans_collected = 0
            self.locked_can_color = None

            # Survey
            survey = self.phase_survey(target_color=None)
            if not survey['best_can']:
                self.log("SIMPLE: No can found - ending", level="WARN")
                break

            # Turn to target
            self.phase_turn_to_target(survey, target_type='can')

            # Approach
            if not self.phase_approach():
                self.log("SIMPLE: Approach failed", level="WARN")
                simple_run += 1
                continue

            # Grab
            if not self.phase_grab():
                self.log("SIMPLE: Grab failed", level="WARN")
                simple_run += 1
                continue

            grabbed_color = self.locked_can_color

            # Backup (NO LIFT)
            self.phase_backup(BACKUP_AFTER_GRAB_INCHES)

            # Navigate to zone
            self.phase_navigate_to_zone(color=grabbed_color)

            # Deposit (NO LIFT)
            deposited = self.phase_deposit(use_lift=False)
            total_deposited += deposited

            self.log(f"SIMPLE #{simple_run}: Deposited {grabbed_color} can", level="SIMPLE")

            # Turn for next
            self.motor.turn(180)
            time.sleep(0.3)

            simple_run += 1

        # Done
        self.motor.stop()

        print(f"\n{'=' * 70}")
        print(f"  COMPETITION COMPLETE!")
        print(f"  Total deposited: {total_deposited}")
        print(f"  Lift ops used: {self.lift_ups_used} up, {self.lift_downs_used} down")
        print(f"{'=' * 70}")

        return total_deposited


# =============================================================================
# TEST RUNNER
# =============================================================================

class TestRunner:
    def __init__(self):
        self.auto = CompetitionAutonomous()

    def run(self):
        print("Starting camera...")
        self.auto.cam.start()

        print("Warming up...")
        for i in range(10):
            self.auto.frame()
            time.sleep(0.1)

        print("\n" + "=" * 50)
        print("COMPETITION MODE READY")
        print("=" * 50)
        print("[SPACE] - Start competition")
        print("[ESC] - Abort")
        print("[Q] - Quit")
        print("=" * 50)

        cv2.namedWindow('Competition')

        try:
            while True:
                img, dets, blues = self.auto.frame()
                if img is not None:
                    disp = self.auto.yolo.draw(img.copy())
                    disp = self.auto.hsv.draw(disp)

                    # Status
                    cv2.rectangle(disp, (0, 0), (640, 25), (40, 40, 40), -1)
                    status = f"Cans:{self.auto.cans_collected} | Lifts:{self.auto.lift_ups_used}up/{self.auto.lift_downs_used}dn"
                    cv2.putText(disp, status, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                    cv2.putText(disp, "[SPACE] Start  [ESC] Abort  [Q] Quit", (10, 470),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

                    cv2.imshow('Competition', disp)

                k = cv2.waitKey(1) & 0xFF
                if k == ord('q') or k == ord('Q'):
                    break
                elif k == 27:  # ESC
                    self.auto.abort = True
                    print("ABORT!")
                elif k == ord(' '):
                    self.auto.run()

        finally:
            self.auto.motor.stop()
            self.auto.cam.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    TestRunner().run()
