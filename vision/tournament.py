"""
MASLAB 2026 Tournament - Exploration Phase

EXPLORATION (Linear 3-stop pattern):
    1. Snapshot forward (at origin)
    2. Drive 2'6" → snapshot forward → scan left/right (at 30")
    3. Drive 2'6" → snapshot forward → scan left/right (at 60")
    4. Drive 2'6" → snapshot forward → scan left/right (at 90")
    5. Turn 180°, drive 90" back to origin
    6. Turn 180° to face the board
    7. Correct heading to exactly 0°

Windows:
    - Tournament: YOLO detections + depth labels
    - Depth: Colorized depth map (LIDAR view)
    - Map: Cartesian map of found objects
    - Camera: Live feed during scanning

Controls:
    [E] - Run exploration
    [G] - Game phase (use map + visual)
    [S] - EMERGENCY STOP (open claw, reset position)
    [M] - Show learned data
    [T] - Test detection
    [ESC] - Abort
    [Q] - Quit
"""

import cv2
import time
import math
import numpy as np
from config import (FRAME_WIDTH, FRAME_HEIGHT, ANGLE,
                    BLIND_SPOT_DEPTH_CM, STEERING_KP, MAX_STEERING,
                    CENTER_TOLERANCE_PX, DRIVE_SPEED, BLUE_SAFETY_DISTANCE_M,
                    WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV)
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from motor import Motor

# =============================================================================
# LINEAR EXPLORATION CONSTANTS (all distances in inches)
# =============================================================================
STEP_DIST = 30            # Distance per step: 2ft 6in
NUM_STEPS = 3             # Number of forward steps
RETURN_DIST = 90          # Return distance: 7ft 6in
SCAN_PAUSE = 0.0          # No pause - camera is always ready
TURN_SETTLE = 0.0         # No pause - motors stop before returning

# =============================================================================
# GAME PHASE CONSTANTS
# =============================================================================
EXIT_BOX_DIST = 12        # Drive 1 foot to exit starting box
BLIND_DRIVE_INCHES = 7.48 # Proven value from final_test.py testing
BLIND_CENTER_TOLERANCE = 40  # Must be within 40px of center before blind drive

# =============================================================================
# SEARCH PATTERN CONSTANTS
# =============================================================================
SEARCH_FORWARD_INCHES = 12    # Drive forward this much between surveys
SEARCH_SURVEY_ANGLE = 30      # Survey left/right by this angle
SEARCH_MAX_ATTEMPTS = 8       # Maximum search attempts before giving up
SEARCH_DRIVE_SPEED = 25       # Speed while searching

# =============================================================================
# ARENA BOUNDARY - Stay on our half!
# =============================================================================
# Arena is ~20' x 10', divided by blue line into two 10' x 10' halves.
# Our zones are on our side. Enemy zones are ILLEGAL to use.
# Robot starts at (0,0). Our half extends roughly 10' (120") forward.
# Zones beyond this are enemy zones - DO NOT TARGET THEM.
OUR_HALF_MAX_Y = 110  # inches - zones beyond this Y are enemy territory
OUR_HALF_MAX_DIST = 120  # inches - max distance from origin for our zones

from claw import Claw


class TournamentExploration:
    def __init__(self):
        print("[INIT] Starting...")
        self.cam = RealSenseCamera()
        self.yolo = YOLODetector()
        self.hsv = BlueBoundaryDetector()
        self.motor = Motor()
        self.claw = Claw()
        self.abort = False

        # Learned data
        self.cans_found = {}   # {color: [{world_x, world_y, ...}, ...]}
        self.zones_found = {}  # {color: {world_x, world_y, ...}}

        # Position tracking
        self.pos_x = 0.0
        self.pos_y = 0.0
        self._start_heading = 0.0

        # Map visualization - 5ft each side, 10ft forward
        # 60" left + 60" right = 120" wide, 120" forward
        self.map_scale = 3  # pixels per inch
        self.map_width = 360   # 120 inches (60 left + 60 right)
        self.map_height = 380  # 120 inches forward + small buffer behind
        self.map_origin_x = 180  # center horizontally
        self.map_origin_y = 365  # near bottom (120" forward = 360px)
        self.map_img = None
        self._init_map()

        print("[INIT] Ready!")

    def _init_map(self):
        """Initialize blank map."""
        w, h = self.map_width, self.map_height
        self.map_img = np.ones((h, w, 3), dtype=np.uint8) * 50  # Dark gray background
        # Draw grid lines every 24" (2 feet) scaled
        grid_spacing = 24 * self.map_scale
        for i in range(0, w, grid_spacing):
            cv2.line(self.map_img, (i, 0), (i, h), (70, 70, 70), 1)
        for i in range(0, h, grid_spacing):
            cv2.line(self.map_img, (0, i), (w, i), (70, 70, 70), 1)
        # Mark origin (starting position)
        ox, oy = self.map_origin_x, self.map_origin_y
        cv2.circle(self.map_img, (ox, oy), 5, (255, 255, 255), -1)
        cv2.putText(self.map_img, "START", (ox - 20, oy + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    def _update_map(self):
        """Update map with current data."""
        self._init_map()  # Reset

        sc = self.map_scale
        ox, oy = self.map_origin_x, self.map_origin_y
        w, h = self.map_width, self.map_height

        # Colors for objects
        COLORS = {'red': (0, 0, 255), 'green': (0, 255, 0), 'yellow': (0, 255, 255)}

        # Draw robot position (blue circle)
        rx = int(ox + self.pos_x * sc)
        ry = int(oy - self.pos_y * sc)  # Y is inverted (up = positive)
        cv2.circle(self.map_img, (rx, ry), 8, (255, 100, 0), -1)

        # Draw robot heading line
        h_rad = math.radians(self._get_heading())
        hx = int(rx + 25 * math.sin(h_rad))
        hy = int(ry - 25 * math.cos(h_rad))
        cv2.line(self.map_img, (rx, ry), (hx, hy), (255, 100, 0), 2)

        # Draw cans
        for color, cans in self.cans_found.items():
            col = COLORS.get(color, (200, 200, 200))
            for c in cans:
                cx = int(ox + c['world_x'] * sc)
                cy = int(oy - c['world_y'] * sc)
                if 0 <= cx < w and 0 <= cy < h:
                    cv2.circle(self.map_img, (cx, cy), 8, col, -1)

        # Draw zones (squares)
        for color, z in self.zones_found.items():
            col = COLORS.get(color, (200, 200, 200))
            zx = int(ox + z['world_x'] * sc)
            zy = int(oy - z['world_y'] * sc)
            if 0 <= zx < w and 0 <= zy < h:
                cv2.rectangle(self.map_img, (zx-12, zy-12), (zx+12, zy+12), col, 2)

        # Show map
        cv2.imshow('Map', self.map_img)

    def log(self, msg):
        print(f"  [{time.strftime('%H:%M:%S')}] {msg}")

    # =========================================================================
    # IMU HEADING
    # =========================================================================
    def _init_imu(self):
        """Initialize motor/IMU and record start heading."""
        self.motor._init()
        self._start_heading = self.motor._heading()
        self.log(f"IMU start heading: {self._start_heading:.1f}°")

    def _get_heading(self):
        """Get heading relative to start (0° = original forward)."""
        current = self.motor._heading()
        rel = current - self._start_heading
        while rel > 180: rel -= 360
        while rel <= -180: rel += 360
        return rel

    def _normalize(self, angle):
        while angle > 180: angle -= 360
        while angle <= -180: angle += 360
        return angle

    # =========================================================================
    # POSITION TRACKING
    # =========================================================================
    def _update_pos(self, dist):
        """Update position after moving dist inches."""
        h = math.radians(self._get_heading())
        self.pos_x += dist * math.sin(h)
        self.pos_y += dist * math.cos(h)

    def _log_pos(self, label=""):
        h = self._get_heading()
        self.log(f"{label} Pos: ({self.pos_x:.1f}\", {self.pos_y:.1f}\") heading {h:.0f}°")

    # =========================================================================
    # DETECTION - Get what camera sees right now
    # =========================================================================
    def _detect_objects(self, show_feed=True):
        """
        Single frame detection - camera runs continuously, no need for multiple frames.
        Returns: (cans, zones) where each is list of dicts with color, depth, x_offset
        """
        cans = []
        zones = []

        img, depth_frame = self.cam.get_frames()
        if img is None:
            return cans, zones

        dets = self.yolo.detect(img, self.cam.get_depth_at_box)

        # Show real-time YOLO + LIDAR feed
        if show_feed:
            disp = self.yolo.draw(img.copy())

            # Draw depth info for each detection (LIDAR-style)
            for d in dets:
                if d.depth_m > 0:
                    depth_cm = d.depth_m * 100
                    horiz_cm = depth_cm * math.cos(math.radians(ANGLE))
                    depth_in = horiz_cm / 2.54
                    cx, cy = d.center
                    label = f"{depth_in:.0f}in ({depth_cm:.0f}cm)"
                    cv2.putText(disp, label, (cx - 40, cy - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

            # Add position/heading overlay
            h = self._get_heading()
            cv2.putText(disp, f"Pos: ({self.pos_x:.0f}\", {self.pos_y:.0f}\") H: {h:.0f}deg",
                       (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow('Camera', disp)
            cv2.waitKey(1)

        # Get all zone detections first (for filtering cans inside zones)
        zone_dets = [d for d in dets if d.is_zone]

        for d in dets:
            if d.depth_m <= 0:
                continue

            # Calculate horizontal distance
            depth_cm = d.depth_m * 100
            horiz_cm = depth_cm * math.cos(math.radians(ANGLE))
            depth_in = horiz_cm / 2.54

            # X offset from center
            x_off = d.center[0] - FRAME_WIDTH // 2
            # Convert to angle (~30° FOV per side)
            angle_off = (x_off / (FRAME_WIDTH / 2)) * 30

            obj = {
                'color': d.class_name.replace('_can', '').replace('_zone', ''),
                'depth_in': depth_in,
                'depth_cm': depth_cm,
                'x_offset': x_off,
                'angle_offset': angle_off,
                'confidence': d.confidence,
            }

            if d.is_can:
                # Skip cans that are inside zones
                if zone_dets and self._is_can_inside_zone(d, zone_dets):
                    self.log(f"    Skipping {obj['color']} can - inside zone")
                    continue
                cans.append(obj)
            elif d.is_zone:
                zones.append(obj)

        return cans, zones

    def _record_can(self, can, robot_heading):
        """
        Record a can with world position (coordinates from start point 0,0).
        Uses depth like LIDAR: world_pos = robot_pos + depth * direction
        """
        color = can['color']

        # World angle = robot heading + camera angle offset
        world_angle = self._normalize(robot_heading + can['angle_offset'])

        # Calculate world position from start (0,0)
        # Like LIDAR: position = robot_position + distance * unit_vector(angle)
        h_rad = math.radians(world_angle)
        obj_x = self.pos_x + can['depth_in'] * math.sin(h_rad)
        obj_y = self.pos_y + can['depth_in'] * math.cos(h_rad)

        # Check ALL colors for duplicates (same position = same object)
        DUPLICATE_THRESHOLD = 3  # inches
        for col, cans_list in self.cans_found.items():
            for existing in cans_list:
                dist = math.sqrt((existing['world_x'] - obj_x)**2 +
                                (existing['world_y'] - obj_y)**2)
                if dist < DUPLICATE_THRESHOLD:
                    return  # Already recorded this object

        if color not in self.cans_found:
            self.cans_found[color] = []

        self.cans_found[color].append({
            'world_x': obj_x,
            'world_y': obj_y,
            'angle': world_angle,
            'distance': can['depth_in'],
        })
        self.log(f"    ★ NEW CAN {color.upper()} at ({obj_x:.0f}\", {obj_y:.0f}\") from origin")

    def _record_zone(self, zone, robot_heading):
        """Record a zone with world position. Rejects enemy zones (too far from origin)."""
        color = zone['color']

        if color in self.zones_found:
            return  # Already have this zone

        world_angle = self._normalize(robot_heading + zone['angle_offset'])
        h_rad = math.radians(world_angle)
        obj_x = self.pos_x + zone['depth_in'] * math.sin(h_rad)
        obj_y = self.pos_y + zone['depth_in'] * math.cos(h_rad)

        # ENEMY ZONE CHECK: Is this zone on our half of the arena?
        dist_from_origin = math.sqrt(obj_x**2 + obj_y**2)
        if obj_y > OUR_HALF_MAX_Y or dist_from_origin > OUR_HALF_MAX_DIST:
            self.log(f"    ⚠ IGNORED {color.upper()} zone at ({obj_x:.0f}\", {obj_y:.0f}\") - ENEMY TERRITORY!")
            return

        self.zones_found[color] = {
            'world_x': obj_x,
            'world_y': obj_y,
            'angle': world_angle,
            'distance': zone['depth_in'],
            'seen_from': (self.pos_x, self.pos_y),
        }
        self.log(f"    ★ RECORDED {color.upper()} zone at ({obj_x:.0f}\", {obj_y:.0f}\") - OUR ZONE")

    # =========================================================================
    # EXPLORATION (LINEAR PATTERN)
    # =========================================================================
    def _snapshot(self, label=""):
        """Take a snapshot: detect objects and record them."""
        if self.abort:
            return
        self.log(f"  📷 SNAPSHOT: {label}")
        # No pause needed - camera runs continuously
        cans, zones = self._detect_objects()

        current_h = self._get_heading()

        # Log and record
        if cans:
            for c in cans:
                self.log(f"    CAN {c['color'].upper()} @ {c['depth_in']:.0f}\" ({c['depth_cm']:.0f}cm)")
                self._record_can(c, current_h)
        if zones:
            for z in zones:
                self.log(f"    ZONE {z['color'].upper()} @ {z['depth_in']:.0f}\" ({z['depth_cm']:.0f}cm)")
                self._record_zone(z, current_h)
        if not cans and not zones:
            self.log(f"    (nothing)")

        self._update_map()
        cv2.waitKey(1)

    def explore(self):
        """
        LINEAR 3-STOP EXPLORATION:
        1. Snapshot forward (at origin)
        2. Drive 2'6" → snapshot forward → scan left/right
        3. Repeat for 3 stops total (at 30", 60", 90")
        4. Turn 180°, drive 90" back to origin
        5. Turn 180° to face the board
        6. Correct heading to exactly 0°
        """
        explore_start_time = time.time()
        self.log("=" * 50)
        self.log("LINEAR EXPLORATION START")
        self.log("=" * 50)

        # Open claw first
        self.log("Opening claw...")
        self.claw.open()
        time.sleep(0.1)

        # Reset
        self.cans_found = {}
        self.zones_found = {}
        self.pos_x = 0.0
        self.pos_y = 0.0
        self._init_imu()
        self._init_map()
        cv2.namedWindow('Map')
        cv2.namedWindow('Camera')
        self._log_pos("START")
        self._update_map()

        # =====================================================================
        # INITIAL SNAPSHOT AT ORIGIN
        # =====================================================================
        self.log("--- Snapshot at origin ---")
        self._snapshot("origin")
        if self.abort: return

        # =====================================================================
        # LINEAR FORWARD PATH WITH 3 STOPS
        # =====================================================================
        for step in range(1, NUM_STEPS + 1):
            if self.abort: return

            dist_in = step * STEP_DIST
            is_last_stop = (step == NUM_STEPS)
            scan_angle = 60 if is_last_stop else 90  # 60° at last stop for max visibility
            self.log(f"--- STEP {step}: Drive to {dist_in}\" ---")

            # Drive forward
            self.motor.move(STEP_DIST)
            self._update_pos(STEP_DIST)
            self._log_pos(f"At {dist_in}\"")

            # Snapshot forward
            self._snapshot(f"forward ({dist_in}\")")
            if self.abort: return

            # Scan left
            self.log(f"  Scanning left ({scan_angle}°)...")
            self.motor.turn(-scan_angle)
            time.sleep(TURN_SETTLE)
            self._snapshot(f"left ({dist_in}\")")
            if self.abort: return

            # Scan right (turn 2x angle from left = now facing right)
            self.log(f"  Scanning right ({scan_angle}°)...")
            self.motor.turn(scan_angle * 2)
            time.sleep(TURN_SETTLE)
            self._snapshot(f"right ({dist_in}\")")
            if self.abort: return

            # At last stop: turn directly to face origin (saves a turn!)
            # After scanning right, we're at +scan_angle from forward
            # To face origin (180° from forward), turn (180 - scan_angle) more
            if is_last_stop:
                turn_to_origin = 180 - scan_angle  # 180 - 60 = 120°
                self.log(f"  Turning {turn_to_origin}° to face origin (optimized)...")
                self.motor.turn(turn_to_origin)
                time.sleep(TURN_SETTLE)
            else:
                # Return to forward
                self.log(f"  Returning to forward...")
                self.motor.turn(-scan_angle)
                time.sleep(TURN_SETTLE)

        # =====================================================================
        # RETURN TO ORIGIN (turn already done at last stop)
        # =====================================================================
        if self.abort: return

        self.log(f"--- Driving {RETURN_DIST}\" back to origin ---")
        self.motor.move(RETURN_DIST)
        # Reset position to origin (encoder-based return should be accurate)
        self.pos_x = 0.0
        self.pos_y = 0.0
        self._log_pos("Back at origin")
        if self.abort: return

        # =====================================================================
        # FACE THE BOARD + HEADING CORRECTION
        # =====================================================================
        self.log("--- Turning 180° to face the board ---")
        self.motor.turn(180)
        time.sleep(TURN_SETTLE)

        # Correct heading to exactly 0° (compensate for accumulated error)
        final_heading = self._get_heading()
        if abs(final_heading) > 2:
            self.log(f"  Heading correction: {final_heading:.1f}° -> 0°")
            self.motor.turn(-final_heading)
            time.sleep(TURN_SETTLE)

        self._log_pos("FINAL")

        # Print timing
        explore_duration = time.time() - explore_start_time
        self.log(f"")
        self.log(f"⏱️  EXPLORATION TIME: {explore_duration:.1f} seconds")
        if explore_duration > 30:
            self.log(f"⚠️  WARNING: Exceeded 30 second limit by {explore_duration - 30:.1f}s!")
        else:
            self.log(f"✓  Within 30 second limit ({30 - explore_duration:.1f}s remaining)")

        # Print results
        self._print_results()

    def _print_results(self):
        """Print everything found during exploration."""
        print("\n" + "=" * 60)
        print("EXPLORATION RESULTS")
        print("=" * 60)

        self._log_pos("Final position")

        print("\n*** CANS FOUND ***")
        total_cans = 0
        for color, cans in self.cans_found.items():
            print(f"  {color.upper()}: {len(cans)} can(s)")
            for i, c in enumerate(cans):
                print(f"    #{i+1}: world=({c['world_x']:.0f}\", {c['world_y']:.0f}\") "
                      f"angle={c['angle']:.0f}° dist={c['distance']:.0f}\"")
                total_cans += 1
        if total_cans == 0:
            print("  (none found)")

        print("\n*** ZONES FOUND ***")
        if self.zones_found:
            for color, z in self.zones_found.items():
                print(f"  {color.upper()}: world=({z['world_x']:.0f}\", {z['world_y']:.0f}\") "
                      f"angle={z['angle']:.0f}° dist={z['distance']:.0f}\"")
        else:
            print("  (none found)")

        print("\n" + "=" * 60)
        print(f"TOTAL: {total_cans} cans, {len(self.zones_found)} zones")
        print("=" * 60 + "\n")

    # =========================================================================
    # GAME PHASE
    # =========================================================================
    def _find_nearest_can(self):
        """Find the nearest can from exploration data. Returns (color, can_data) or (None, None)."""
        nearest = None
        nearest_dist = float('inf')
        nearest_color = None

        for color, cans in self.cans_found.items():
            for c in cans:
                # Distance from current position
                dx = c['world_x'] - self.pos_x
                dy = c['world_y'] - self.pos_y
                dist = math.sqrt(dx*dx + dy*dy)
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest = c
                    nearest_color = color

        if nearest:
            self.log(f"Nearest can: {nearest_color.upper()} at ({nearest['world_x']:.0f}\", {nearest['world_y']:.0f}\") dist={nearest_dist:.0f}\"")
        return nearest_color, nearest

    def _get_can_in_view(self):
        """Check if any can is currently in camera view. Returns (color, detection) or (None, None).
        NOTE: This uses _detect_objects which takes 3 frames - slow! Use _fast_detect for approach loop."""
        cans, _ = self._detect_objects(show_feed=True)
        if cans:
            # Return the closest/largest can
            best = max(cans, key=lambda c: c['confidence'])
            return best['color'], best
        return None, None

    def _is_can_inside_zone(self, can_det, zone_dets):
        """
        Check if a can detection overlaps with any zone detection.
        A can is "inside" a zone if their bounding boxes overlap significantly.

        Args:
            can_det: Can detection object
            zone_dets: List of zone detection objects

        Returns True if can appears to be inside a zone.
        """
        cx, cy, cw, ch = can_det.bbox
        can_center_x = cx + cw // 2
        can_bottom_y = cy + ch  # Bottom of can bbox

        for zone in zone_dets:
            zx, zy, zw, zh = zone.bbox

            # Check if can's center X is within zone's X range
            # and can's bottom is within or below zone's top
            if (zx <= can_center_x <= zx + zw and
                can_bottom_y >= zy):  # Can bottom is at or below zone top
                return True

        return False

    def _fast_detect(self, target_color=None):
        """
        Fast single-frame detection for approach loop.
        FILTERS OUT cans that appear to be inside zones.

        Args:
            target_color: If specified, only detect cans of this color.
                         If None, detect any can (closest).

        Returns (color, depth_cm, x_offset) or (None, None, None).
        """
        img, depth_frame = self.cam.get_frames()
        if img is None:
            return None, None, None

        dets = self.yolo.detect(img, self.cam.get_depth_at_box)

        # Get all zones in frame (for filtering cans inside zones)
        zones = [d for d in dets if d.is_zone]

        # Find cans, optionally filtered by color
        cans = [d for d in dets if d.is_can and d.depth_m > 0]

        if target_color:
            # Filter to only target color
            cans = [d for d in cans if d.class_name.replace('_can', '') == target_color]

        # FILTER OUT cans that are inside zones
        if zones:
            filtered_cans = []
            for can in cans:
                if self._is_can_inside_zone(can, zones):
                    color = can.class_name.replace('_can', '')
                    self.log(f"  Skipping {color} can - inside zone")
                else:
                    filtered_cans.append(can)
            cans = filtered_cans

        if not cans:
            return None, None, None

        best = min(cans, key=lambda d: d.depth_m)  # Closest can (of target color)
        depth_cm = best.depth_m * 100
        x_offset = best.center[0] - FRAME_WIDTH // 2
        color = best.class_name.replace('_can', '')

        # Display
        disp = self.yolo.draw(img.copy())
        label = f"{color.upper()} {depth_cm:.0f}cm x={x_offset:+d}"
        cv2.putText(disp, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if target_color:
            cv2.putText(disp, f"TARGET: {target_color.upper()}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow('Camera', disp)
        cv2.waitKey(1)

        return color, depth_cm, x_offset

    def _angle_to_target(self, target_x, target_y):
        """Calculate angle to turn toward a target world position."""
        dx = target_x - self.pos_x
        dy = target_y - self.pos_y
        target_angle = math.degrees(math.atan2(dx, dy))  # 0° = forward (+Y)
        current_heading = self._get_heading()
        turn_angle = self._normalize(target_angle - current_heading)
        return turn_angle

    def _get_encoder_distance_inches(self):
        """Calculate distance driven from encoder counts."""
        left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
        right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
        avg_counts = (left_counts + right_counts) / 2
        wheel_circumference = math.pi * WHEEL_DIAMETER_INCHES
        distance = (avg_counts / ENCODER_COUNTS_PER_REV) * wheel_circumference
        return distance

    def _update_pos_from_encoders(self):
        """Update position based on encoder counts since last reset."""
        dist = self._get_encoder_distance_inches()
        if dist > 0:
            h = math.radians(self._get_heading())
            self.pos_x += dist * math.sin(h)
            self.pos_y += dist * math.cos(h)

    def _visual_approach(self, target_color=None):
        """
        Approach a can using visual feedback.

        Args:
            target_color: If specified, only track cans of this color.
                         LOCKS onto this color throughout the approach.

        Returns (success, color, final_depth_cm) when can reaches blind spot.

        Uses fast single-frame detection, proper steering sign, and
        center verification before blind drive.
        """
        if target_color:
            self.log(f"Starting visual approach to {target_color.upper()} can...")
        else:
            self.log("Starting visual approach...")

        # Reset encoders for drift correction during approach
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)

        lost_frames = 0
        max_lost = 5
        last_depth_cm = 999
        last_color = target_color  # Start with target color
        loop_count = 0
        start_time = time.time()
        MAX_APPROACH_TIME = 15  # seconds

        # Steering constants (matched to final_test.py)
        APPROACH_STEERING_KP = 0.10
        APPROACH_MAX_STEERING = 8
        ENCODER_KP = 0.01
        MAX_ENCODER_COR = 3

        while not self.abort:
            loop_count += 1

            # Timeout check
            if time.time() - start_time > MAX_APPROACH_TIME:
                self.motor.stop()
                self._update_pos_from_encoders()
                self.log(f"  Approach TIMEOUT after {MAX_APPROACH_TIME}s - aborting")
                return False, None, 0

            # FAST single-frame detection - FILTERED by target color if specified
            color, depth_cm, x_offset = self._fast_detect(target_color)

            if depth_cm is None:
                lost_frames += 1
                self.motor.stop()  # STOP immediately when can lost!

                # If we were reasonably close, do blind drive to try to reach it
                # Camera blind spot is ~35cm, but detection can fail earlier
                if last_depth_cm <= 55:  # Within ~22 inches - close enough to try blind drive
                    self._update_pos_from_encoders()
                    self.log(f"  Can lost at {last_depth_cm:.0f}cm - attempting blind drive")
                    return True, last_color, last_depth_cm

                # Lost too far away - give a few frames to re-acquire
                if lost_frames >= max_lost:
                    self._update_pos_from_encoders()
                    self.log(f"  Can lost at {last_depth_cm:.0f}cm after {max_lost} frames - aborting")
                    return False, None, 0

                self.log(f"  Can lost at {last_depth_cm:.0f}cm, waiting to re-acquire ({lost_frames}/{max_lost})...")
                time.sleep(0.05)
                continue

            lost_frames = 0
            last_depth_cm = depth_cm
            last_color = color

            # Check if at blind spot threshold
            if depth_cm <= BLIND_SPOT_DEPTH_CM:
                # STOP and CENTER before going blind!
                self.motor.stop()
                self.log(f"  At blind spot ({depth_cm:.0f}cm) - CENTERING before blind drive...")

                # Centering loop - keep adjusting until centered
                center_attempts = 0
                while abs(x_offset) > BLIND_CENTER_TOLERANCE and center_attempts < 50:
                    center_attempts += 1

                    # Turn toward the can (small increments)
                    turn_amount = -x_offset * 0.03  # Small gain for fine adjustment
                    turn_amount = max(-8, min(8, turn_amount))  # Limit turn size

                    if abs(turn_amount) < 1:
                        turn_amount = 1 if x_offset < 0 else -1  # Minimum turn

                    self.log(f"    Centering: x={x_offset:+d}px, turn {turn_amount:.1f}deg")
                    self.motor.turn(turn_amount)
                    time.sleep(0.1)

                    # Re-detect after turn (same target color)
                    color, depth_cm, x_offset = self._fast_detect(target_color)
                    if depth_cm is None:
                        # Lost can during centering - it's in the claw zone!
                        self._update_pos_from_encoders()
                        self.log(f"    Can disappeared during centering - IN BLIND ZONE")
                        return True, last_color, last_depth_cm

                    last_color = color
                    last_depth_cm = depth_cm

                # Now we're centered - proceed to blind drive
                self._update_pos_from_encoders()
                self.log(f"  CENTERED ({x_offset:+d}px) - BLIND DRIVE")
                return True, color, depth_cm

            # Visual steering: NEGATIVE sign (if can is right, x_offset > 0, steer right = slow right wheel)
            steering = -x_offset * APPROACH_STEERING_KP
            steering = max(-APPROACH_MAX_STEERING, min(APPROACH_MAX_STEERING, steering))

            # Encoder correction for drift
            left_counts = abs(self.motor._raven.get_motor_encoder(self.motor._L))
            right_counts = abs(self.motor._raven.get_motor_encoder(self.motor._R))
            encoder_diff = right_counts - left_counts
            encoder_cor = encoder_diff * ENCODER_KP
            encoder_cor = max(-MAX_ENCODER_COR, min(MAX_ENCODER_COR, encoder_cor))

            # Speed based on distance
            if depth_cm > 60:
                speed = 35
            elif depth_cm > 45:
                speed = 25
            else:
                speed = 18

            # Apply speeds directly (like final_test.py)
            left_speed = speed + encoder_cor - steering
            right_speed = speed - encoder_cor + steering
            left_speed = max(0, min(100, left_speed))
            right_speed = max(0, min(100, right_speed))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            # Log every 10 loops
            if loop_count % 10 == 0:
                self.log(f"  {depth_cm:.0f}cm x={x_offset:+d} L={left_speed:.0f} R={right_speed:.0f}")

            time.sleep(0.02)

        self.motor.stop()
        self._update_pos_from_encoders()
        return False, None, 0

    def _blind_grab(self, last_depth_cm=None):
        """
        Drive forward blind and close claw. No lift - we push cans to zones.

        Args:
            last_depth_cm: Last known depth to can (cm). Used to calculate drive distance.
                          If None, uses default BLIND_DRIVE_INCHES.
        """
        # Calculate blind drive distance based on where we lost the can
        if last_depth_cm and last_depth_cm > 0:
            # Convert depth to horizontal distance
            horiz_cm = last_depth_cm * math.cos(math.radians(ANGLE))
            horiz_in = horiz_cm / 2.54
            # Subtract camera-to-front offset, add small margin
            drive_dist = horiz_in - 1.3 + 1.0  # 1" margin to ensure we reach it
            drive_dist = max(3.0, min(12.0, drive_dist))  # Clamp to reasonable range
        else:
            drive_dist = BLIND_DRIVE_INCHES

        self.log(f"Blind drive {drive_dist:.1f}\" and grab...")

        # Reset encoders for accurate blind drive
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)

        # Step 1: Blind drive forward
        self.motor.move(drive_dist)
        time.sleep(0.1)

        # Step 2: Close claw
        self.claw.close()
        time.sleep(0.3)

        # Quick verification - check claw position
        claw_pos = self.claw.position
        if claw_pos is not None and claw_pos > 50:
            self.log(f"Claw closed at position {claw_pos} - likely grabbed!")
            return True
        else:
            self.log(f"Claw position {claw_pos} - may have missed")
            return False

    # =========================================================================
    # ZONE FINDING AND APPROACH (same visual servo as cans)
    # =========================================================================
    def _find_target_zone(self, can_color):
        """
        Find the target zone for a can. Prefers matching color, falls back to nearest.

        Args:
            can_color: Color of the can we're holding ('red', 'green', 'yellow')

        Returns:
            (zone_color, zone_data) or (None, None) if no zones known
        """
        # First, try to find matching color zone
        if can_color in self.zones_found:
            self.log(f"Found matching {can_color} zone!")
            return can_color, self.zones_found[can_color]

        # No matching zone - find nearest zone of any color
        if not self.zones_found:
            self.log("No zones found during exploration!")
            return None, None

        nearest_dist = float('inf')
        nearest_color = None
        nearest_zone = None

        for color, zone in self.zones_found.items():
            dx = zone['world_x'] - self.pos_x
            dy = zone['world_y'] - self.pos_y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_color = color
                nearest_zone = zone

        self.log(f"No {can_color} zone found, using nearest: {nearest_color} zone at {nearest_dist:.0f}\"")
        return nearest_color, nearest_zone

    def _fast_detect_zone(self, target_color=None):
        """
        Fast single-frame detection for zones.
        Filters out zones that appear to be in enemy territory.

        Args:
            target_color: If specified, prefer this color zone. If not visible,
                         fall back to any zone (for deposit fallback).

        Returns (color, depth_cm, x_offset) or (None, None, None).
        """
        img, depth_frame = self.cam.get_frames()
        if img is None:
            return None, None, None

        dets = self.yolo.detect(img, self.cam.get_depth_at_box)

        # Find zones and filter out enemy territory
        zones = []
        current_heading = self._get_heading()
        for d in dets:
            if not d.is_zone or d.depth_m <= 0:
                continue

            # Estimate world position of this zone
            depth_cm = d.depth_m * 100
            horiz_cm = depth_cm * math.cos(math.radians(ANGLE))
            depth_in = horiz_cm / 2.54
            x_off = d.center[0] - FRAME_WIDTH // 2
            angle_off = (x_off / (FRAME_WIDTH / 2)) * 30
            world_angle = self._normalize(current_heading + angle_off)
            h_rad = math.radians(world_angle)
            zone_x = self.pos_x + depth_in * math.sin(h_rad)
            zone_y = self.pos_y + depth_in * math.cos(h_rad)

            # Check if this zone is on OUR side
            dist_from_origin = math.sqrt(zone_x**2 + zone_y**2)
            if zone_y > OUR_HALF_MAX_Y or dist_from_origin > OUR_HALF_MAX_DIST:
                # This is an ENEMY zone - skip it!
                continue

            zones.append(d)

        if not zones:
            return None, None, None

        # If target color specified, prefer that color
        if target_color:
            target_zones = [d for d in zones if d.class_name.replace('_zone', '') == target_color]
            if target_zones:
                zones = target_zones  # Use only target color zones
            # If no target zones, fall back to any zone on our side

        best = min(zones, key=lambda d: d.depth_m)  # Closest zone

        # FOR ZONES: Sample depth at BOTTOM of bbox (nearest edge to robot)
        # instead of center, since zones are large floor rectangles
        bx, by, bw, bh = best.bbox
        bottom_y = by + bh - 5  # Bottom of bbox, slightly inset
        bottom_x = bx + bw // 2  # Center horizontally
        depth_at_bottom = self.cam.get_depth(bottom_x, bottom_y)

        # Use bottom depth if valid, otherwise fall back to center depth
        if depth_at_bottom > 0:
            depth_cm = depth_at_bottom * 100
        else:
            depth_cm = best.depth_m * 100  # Fallback to center

        x_offset = best.center[0] - FRAME_WIDTH // 2
        color = best.class_name.replace('_zone', '')

        # Display
        disp = self.yolo.draw(img.copy())
        label = f"ZONE {color.upper()} {depth_cm:.0f}cm (edge) x={x_offset:+d}"
        cv2.putText(disp, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if target_color:
            cv2.putText(disp, f"TARGET: {target_color.upper()} zone", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        # Draw marker at bottom sampling point
        cv2.circle(disp, (int(bottom_x), int(bottom_y)), 5, (0, 255, 255), -1)
        cv2.imshow('Camera', disp)
        cv2.waitKey(1)

        return color, depth_cm, x_offset

    def _fast_detect_zone_strict(self, target_color):
        """
        Strict zone detection - ONLY returns the target color zone.
        No fallback to other colors. Use when we KNOW the target zone exists.

        Returns (color, depth_cm, x_offset) or (None, None, None).
        """
        img, depth_frame = self.cam.get_frames()
        if img is None:
            return None, None, None

        dets = self.yolo.detect(img, self.cam.get_depth_at_box)

        # Find ONLY target color zones on our side
        zones = []
        current_heading = self._get_heading()
        for d in dets:
            if not d.is_zone or d.depth_m <= 0:
                continue

            # Must be target color
            if d.class_name.replace('_zone', '') != target_color:
                continue

            # Check if on our side
            depth_cm = d.depth_m * 100
            horiz_cm = depth_cm * math.cos(math.radians(ANGLE))
            depth_in = horiz_cm / 2.54
            x_off = d.center[0] - FRAME_WIDTH // 2
            angle_off = (x_off / (FRAME_WIDTH / 2)) * 30
            world_angle = self._normalize(current_heading + angle_off)
            h_rad = math.radians(world_angle)
            zone_x = self.pos_x + depth_in * math.sin(h_rad)
            zone_y = self.pos_y + depth_in * math.cos(h_rad)

            dist_from_origin = math.sqrt(zone_x**2 + zone_y**2)
            if zone_y > OUR_HALF_MAX_Y or dist_from_origin > OUR_HALF_MAX_DIST:
                continue  # Enemy zone

            zones.append(d)

        if not zones:
            return None, None, None

        best = min(zones, key=lambda d: d.depth_m)

        # Sample depth at bottom of bbox
        bx, by, bw, bh = best.bbox
        bottom_y = by + bh - 5
        bottom_x = bx + bw // 2
        depth_at_bottom = self.cam.get_depth(bottom_x, bottom_y)

        if depth_at_bottom > 0:
            depth_cm = depth_at_bottom * 100
        else:
            depth_cm = best.depth_m * 100

        x_offset = best.center[0] - FRAME_WIDTH // 2
        color = best.class_name.replace('_zone', '')

        # Display
        disp = self.yolo.draw(img.copy())
        label = f"ZONE {color.upper()} {depth_cm:.0f}cm (STRICT)"
        cv2.putText(disp, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.circle(disp, (int(bottom_x), int(bottom_y)), 5, (0, 255, 255), -1)
        cv2.imshow('Camera', disp)
        cv2.waitKey(1)

        return color, depth_cm, x_offset

    def _visual_approach_zone(self, target_color=None):
        """
        Approach a zone using visual feedback, then BLIND DRIVE to finish.

        Problem: As near edge enters blind spot, robot sees far edge as "near edge"
        and keeps driving, overshooting the zone.

        Solution: When zone edge is close (~50cm), STOP, center, then blind drive
        the remaining distance. Same strategy as can approach.

        Returns (success, color) when at zone.
        """
        # Zone approach parameters
        BLIND_THRESHOLD_CM = 50  # Switch to blind drive when edge is this close
        STEERING_KP = 0.10
        MAX_STEERING = 8
        CENTER_TOLERANCE = 30  # Must be within 30px of center before blind drive

        if target_color:
            self.log(f"Starting visual approach to {target_color.upper()} zone...")
        else:
            self.log(f"Starting visual approach to zone...")

        # Reset encoders
        self.motor._init()
        self.motor._raven.set_motor_encoder(self.motor._L, 0)
        self.motor._raven.set_motor_encoder(self.motor._R, 0)

        lost_frames = 0
        max_lost = 10
        last_color = target_color
        last_horiz_cm = 999
        loop_count = 0
        start_time = time.time()
        MAX_APPROACH_TIME = 20  # seconds (zones can be farther)

        while not self.abort:
            loop_count += 1

            # Timeout check
            if time.time() - start_time > MAX_APPROACH_TIME:
                self.motor.stop()
                self._update_pos_from_encoders()
                self.log(f"  Zone approach TIMEOUT after {MAX_APPROACH_TIME}s")
                return True, last_color  # Deposit here anyway

            color, depth_cm, x_offset = self._fast_detect_zone(target_color)

            if depth_cm is None:
                lost_frames += 1
                if lost_frames >= max_lost:
                    self.motor.stop()
                    self._update_pos_from_encoders()
                    self.log(f"  Zone lost - depositing here")
                    return True, last_color
                time.sleep(0.02)
                continue

            lost_frames = 0
            last_color = color

            # Convert to horizontal distance
            horiz_cm = depth_cm * math.cos(math.radians(ANGLE))
            last_horiz_cm = horiz_cm

            # BLIND DRIVE THRESHOLD: When close enough, stop and center
            if horiz_cm <= BLIND_THRESHOLD_CM:
                self.motor.stop()
                self.log(f"  Zone edge at {horiz_cm:.0f}cm - CENTERING then blind drive...")

                # Center on zone before blind drive
                center_attempts = 0
                while abs(x_offset) > CENTER_TOLERANCE and center_attempts < 30:
                    center_attempts += 1
                    turn_amount = -x_offset * 0.03
                    turn_amount = max(-6, min(6, turn_amount))
                    if abs(turn_amount) < 1:
                        turn_amount = 1 if x_offset < 0 else -1
                    self.motor.turn(turn_amount)
                    time.sleep(0.08)

                    # Re-detect
                    color, depth_cm, x_offset = self._fast_detect_zone(target_color)
                    if depth_cm is None:
                        break
                    horiz_cm = depth_cm * math.cos(math.radians(ANGLE))
                    last_horiz_cm = horiz_cm
                    last_color = color

                # Calculate blind drive distance
                # Drive to where zone edge was + 20cm margin into the zone
                # (zones are short, their edge enters blind spot earlier than expected)
                blind_drive_cm = last_horiz_cm + 20
                blind_drive_in = blind_drive_cm / 2.54
                blind_drive_in = max(3.0, min(25.0, blind_drive_in))  # Clamp 3-25"

                self.log(f"  CENTERED - blind driving {blind_drive_in:.1f}\" into zone")
                self._update_pos_from_encoders()  # Update before blind drive
                self.motor.move(blind_drive_in)
                self._update_pos(blind_drive_in)  # Add blind drive distance
                time.sleep(0.1)

                return True, last_color

            # Visual steering (far from zone)
            steering = -x_offset * STEERING_KP
            steering = max(-MAX_STEERING, min(MAX_STEERING, steering))

            # Speed based on distance
            if horiz_cm > 100:
                speed = 35
            elif horiz_cm > 70:
                speed = 25
            else:
                speed = 18

            left_speed = max(0, min(100, speed - steering))
            right_speed = max(0, min(100, speed + steering))

            self.motor._raven.set_motor_speed_factor(self.motor._L, left_speed, reverse=True)
            self.motor._raven.set_motor_speed_factor(self.motor._R, right_speed, reverse=False)

            if loop_count % 15 == 0:
                self.log(f"  Zone {horiz_cm:.0f}cm x={x_offset:+d} spd={speed}")

            time.sleep(0.02)

        self.motor.stop()
        self._update_pos_from_encoders()
        return False, None

    def _deposit_at_zone(self):
        """
        Release can at zone. We're already AT the zone (distance-based approach).
        Just open claw and back up - NO blind drive needed!
        """
        self.log("Depositing can at zone...")

        # Small nudge forward to ensure we're in the zone
        nudge_dist = 3.0  # Just 3 inches
        self.log(f"  Nudging {nudge_dist}\" into zone...")
        self.motor.move(nudge_dist)
        self._update_pos(nudge_dist)
        time.sleep(0.1)

        # Release can
        self.log("  Releasing can...")
        self.claw.open()
        time.sleep(0.3)

        # Back up to clear the can
        backup_dist = 8.0  # Back up 8 inches
        self.log(f"  Backing up {backup_dist}\"...")
        self.motor.move(-backup_dist)
        self._update_pos(-backup_dist)
        time.sleep(0.1)

        self.log("Deposit complete!")

    def _update_visible_area(self):
        """
        Update map based on what robot currently sees.
        Removes cans from map if we're looking at that area and don't see them.
        Adds new cans if we see them.
        FILTERS OUT cans that are inside zones.
        """
        img, depth_frame = self.cam.get_frames()
        if img is None:
            return

        dets = self.yolo.detect(img, self.cam.get_depth_at_box)
        current_heading = self._get_heading()

        # Get zone detections for filtering cans inside zones
        zone_dets = [d for d in dets if d.is_zone]

        # Calculate the area we're currently looking at (cone of vision)
        # Camera FOV is roughly 60 degrees total (30 left, 30 right)
        view_angle_left = self._normalize(current_heading - 30)
        view_angle_right = self._normalize(current_heading + 30)

        # Get all cans we currently see (excluding those inside zones)
        seen_cans = []
        for d in dets:
            if d.is_can and d.depth_m > 0:
                # Skip cans inside zones
                if zone_dets and self._is_can_inside_zone(d, zone_dets):
                    continue
                depth_cm = d.depth_m * 100
                horiz_cm = depth_cm * math.cos(math.radians(ANGLE))
                depth_in = horiz_cm / 2.54
                x_off = d.center[0] - FRAME_WIDTH // 2
                angle_off = (x_off / (FRAME_WIDTH / 2)) * 30
                world_angle = self._normalize(current_heading + angle_off)
                h_rad = math.radians(world_angle)
                world_x = self.pos_x + depth_in * math.sin(h_rad)
                world_y = self.pos_y + depth_in * math.cos(h_rad)
                color = d.class_name.replace('_can', '')
                seen_cans.append({
                    'color': color,
                    'world_x': world_x,
                    'world_y': world_y,
                    'depth_in': depth_in,
                })

        # Update/add seen cans
        for can in seen_cans:
            self._record_can({
                'color': can['color'],
                'depth_in': can['depth_in'],
                'angle_offset': 0,  # Already converted to world coords
            }, current_heading)

        # Remove cans that should be visible but aren't (they moved or were collected)
        # Only check cans within our viewing distance (say, 60 inches)
        MAX_VIEW_DIST = 60
        for color in list(self.cans_found.keys()):
            remaining = []
            for can in self.cans_found[color]:
                # Calculate if this can should be visible
                dx = can['world_x'] - self.pos_x
                dy = can['world_y'] - self.pos_y
                dist = math.sqrt(dx*dx + dy*dy)
                can_angle = math.degrees(math.atan2(dx, dy))

                # Check if can is in our field of view and close enough
                angle_diff = abs(self._normalize(can_angle - current_heading))
                in_view = angle_diff < 30 and dist < MAX_VIEW_DIST

                if in_view:
                    # Can should be visible - check if we actually see it
                    found_match = False
                    for seen in seen_cans:
                        seen_dist = math.sqrt((seen['world_x'] - can['world_x'])**2 +
                                            (seen['world_y'] - can['world_y'])**2)
                        if seen_dist < 6:  # Within 6 inches = same can
                            found_match = True
                            break
                    if found_match:
                        remaining.append(can)
                    else:
                        self.log(f"  Removed {color} can at ({can['world_x']:.0f}\", {can['world_y']:.0f}\") - no longer visible")
                else:
                    # Can not in view - keep it
                    remaining.append(can)

            if remaining:
                self.cans_found[color] = remaining
            elif color in self.cans_found:
                del self.cans_found[color]

        self._update_map()

    def _check_blue_safe(self):
        """Check if blue boundary is at safe distance. Returns (is_safe, nearest_depth_m)."""
        img, _ = self.cam.get_frames()
        if img is None:
            return True, None
        blues = self.hsv.detect(img, self.cam.get_depth)
        if not blues:
            return True, None
        nearest = min(blues, key=lambda b: b.depth_m if b.depth_m > 0 else 999)
        if nearest.depth_m > 0:
            is_safe = nearest.depth_m > BLUE_SAFETY_DISTANCE_M
            return is_safe, nearest.depth_m
        return True, None

    def _search_for_can(self):
        """
        Search pattern: drive forward, survey left/right, repeat.
        Stops if blue line detected or can found.
        Runs INDEFINITELY until can found or user aborts (ESC/Q).
        Returns (color, depth_cm, x_offset) if can found, or (None, None, None) on abort.
        """
        self.log("=" * 50)
        self.log("SEARCH PATTERN - Looking for cans (ESC to abort)")
        self.log("=" * 50)

        attempt = 0
        while True:
            attempt += 1
            if self.abort:
                return None, None, None

            # Check for ESC key during search
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                self.log("Search aborted by user")
                self.abort = True
                return None, None, None

            self.log(f"--- Search attempt {attempt} ---")

            # First check current view
            color, depth_cm, x_offset = self._fast_detect()
            if depth_cm is not None:
                self.log(f"  Found {color} can at {depth_cm:.0f}cm!")
                return color, depth_cm, x_offset

            # Check blue safety before moving
            is_safe, blue_dist = self._check_blue_safe()
            if not is_safe:
                self.log(f"  Blue line at {blue_dist*100:.0f}cm - turning away")
                self.motor.turn(90)  # Turn away from blue
                continue

            # Survey left
            self.log(f"  Surveying left ({SEARCH_SURVEY_ANGLE}°)...")
            self.motor.turn(-SEARCH_SURVEY_ANGLE)
            color, depth_cm, x_offset = self._fast_detect()
            if depth_cm is not None:
                self.log(f"  Found {color} can at {depth_cm:.0f}cm!")
                return color, depth_cm, x_offset

            # Survey right (2x angle to go from left to right)
            self.log(f"  Surveying right ({SEARCH_SURVEY_ANGLE}°)...")
            self.motor.turn(SEARCH_SURVEY_ANGLE * 2)
            color, depth_cm, x_offset = self._fast_detect()
            if depth_cm is not None:
                self.log(f"  Found {color} can at {depth_cm:.0f}cm!")
                return color, depth_cm, x_offset

            # Return to forward
            self.motor.turn(-SEARCH_SURVEY_ANGLE)

            # Check blue again before driving forward
            is_safe, blue_dist = self._check_blue_safe()
            if not is_safe:
                self.log(f"  Blue line ahead at {blue_dist*100:.0f}cm - turning")
                self.motor.turn(60)
                continue

            # Drive forward a bit
            self.log(f"  Driving forward {SEARCH_FORWARD_INCHES}\"...")
            self.motor.move(SEARCH_FORWARD_INCHES)
            self._update_pos(SEARCH_FORWARD_INCHES)

            # Check for can after driving
            color, depth_cm, x_offset = self._fast_detect()
            if depth_cm is not None:
                self.log(f"  Found {color} can at {depth_cm:.0f}cm!")
                return color, depth_cm, x_offset

        # This line is unreachable now (loop runs forever until break/return)
        return None, None, None

    def _search_for_zone(self, target_color, strict=False):
        """
        Search for a zone by surveying ±30°.

        Args:
            target_color: The zone color we want
            strict: If True, ONLY accept target_color zone (use when we know it exists)
                   If False, accept any zone as fallback

        Survey pattern: center → right 30° → left 60° (to -30°)
        If zone found, robot stays pointing at it.

        Returns True if zone found and robot is facing it, False otherwise.
        """
        mode = "STRICT" if strict else "any"
        self.log(f"Searching for {target_color.upper()} zone ({mode} mode)...")

        # Track cumulative angle so we know where we are
        current_angle = 0

        # Survey positions: center, right, left
        survey_sequence = [
            (0, "center"),      # Look where we are
            (30, "right"),      # Turn right 30°
            (-60, "left"),      # Turn left 60° (now at -30° from start)
        ]

        for turn_amount, direction in survey_sequence:
            if turn_amount != 0:
                self.motor.turn(turn_amount)
                current_angle += turn_amount

            # In strict mode, only detect the target color
            if strict:
                color, depth_cm, x_offset = self._fast_detect_zone_strict(target_color)
            else:
                color, depth_cm, x_offset = self._fast_detect_zone(target_color)

            if depth_cm is not None:
                self.log(f"  Found {color.upper()} zone at {depth_cm:.0f}cm ({direction})!")
                return True

        # No zone found - return to center before giving up
        if current_angle != 0:
            self.motor.turn(-current_angle)

        self.log("  No zone found in survey")
        return False

    def game_phase(self):
        """
        CONTINUOUS GAME LOOP - Push cans to zones, no stacking.

        Loop until ESC:
            1. Search for a can
            2. Visual approach + grab
            3. Find target zone (matching color or nearest)
            4. Navigate toward zone
            5. Visual approach to zone
            6. Deposit (release + backup)
            7. Update map (remove collected cans)
            8. Repeat
        """
        self.log("=" * 50)
        self.log("GAME PHASE - Continuous can collection (ESC to stop)")
        self.log("=" * 50)

        # Reset position/heading (user manually places robot at origin facing forward)
        self.pos_x = 0.0
        self.pos_y = 0.0
        self._init_imu()  # Reset IMU heading reference
        self.log(f"Position reset to origin (0, 0), heading calibrated")
        self._update_map()

        # Open claw to start
        self.claw.open()

        cans_deposited = 0

        while not self.abort:
            # Check for ESC
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                self.log("Game phase aborted by user")
                break

            self.log("\n" + "=" * 50)
            self.log(f"=== CAN #{cans_deposited + 1} ===")
            self.log("=" * 50)

            # Update map with what we currently see
            self._update_visible_area()

            # =====================================================
            # STEP 1: FIND A CAN (use map, verify with visual)
            # =====================================================
            self.log("--- STEP 1: Finding a can ---")

            target_color = None
            depth_cm = None

            # First check if we see a can right now
            color, depth_cm, x_offset = self._fast_detect()

            if depth_cm is not None:
                target_color = color
                self.log(f"  Can visible: {target_color.upper()} at {depth_cm:.0f}cm")
            else:
                # No can visible - use map to turn toward nearest can
                hint_color, hint_can = self._find_nearest_can()

                if hint_can is not None:
                    turn_angle = self._angle_to_target(hint_can['world_x'], hint_can['world_y'])
                    self.log(f"  Map: {hint_color.upper()} can at ({hint_can['world_x']:.0f}\", {hint_can['world_y']:.0f}\")")
                    self.log(f"  Turning {turn_angle:.0f}° toward it...")
                    if abs(turn_angle) > 5:
                        self.motor.turn(turn_angle)
                    target_color = hint_color

                    # Check if we see it now after turning
                    color, depth_cm, x_offset = self._fast_detect()
                    if depth_cm is not None:
                        target_color = color
                        self.log(f"  Now visible: {target_color.upper()} at {depth_cm:.0f}cm")
                else:
                    # No cans in map - do a simple search
                    self.log("  No cans in map - searching...")
                    color, depth_cm, x_offset = self._search_for_can()
                    if depth_cm is not None:
                        target_color = color

            # If still no can, turn 90° and retry
            if target_color is None:
                self.log("  No can found - turning 90° and retrying...")
                self.motor.turn(90)
                continue

            self.log(f"  Target: {target_color.upper()}")

            # =====================================================
            # STEP 2: APPROACH AND GRAB CAN (locked onto target_color)
            # =====================================================
            self.log(f"--- STEP 2: Approaching {target_color.upper()} can ---")
            success, grabbed_color, final_depth = self._visual_approach(target_color)
            if not success:
                self.log("  Visual approach failed, trying again...")
                continue

            # grabbed_color should match target_color (since we locked onto it)
            if grabbed_color != target_color:
                self.log(f"  Warning: grabbed {grabbed_color} but targeted {target_color}")

            self.log("--- STEP 2b: Grabbing can ---")
            grab_success = self._blind_grab(final_depth)
            if not grab_success:
                self.log("  Grab may have failed, continuing anyway...")

            self.log(f"  GRABBED: {grabbed_color.upper()} can")

            # Remove this can from our map BY COLOR (not position)
            self._remove_can_from_map(grabbed_color)

            # =====================================================
            # STEP 3: FIND TARGET ZONE
            # =====================================================
            # Strategy:
            # 1. ALWAYS turn 180° first (zones are behind after grabbing)
            # 2. Then use map data as HINT to refine direction
            # 3. Visual search from there
            # =====================================================
            self.log("--- STEP 3: Finding zone ---")

            # ALWAYS turn 180° first - zones are behind us after grabbing
            self.log("  Turning 180° (zones behind after grab)...")
            self.motor.turn(180)

            # If we know where the zone is, use it as a hint to refine direction
            if grabbed_color in self.zones_found:
                zone_data = self.zones_found[grabbed_color]
                hint_angle = self._angle_to_target(zone_data['world_x'], zone_data['world_y'])
                self.log(f"  {grabbed_color.upper()} zone hint at ({zone_data['world_x']:.0f}\", {zone_data['world_y']:.0f}\")")
                self.log(f"  Current pos: ({self.pos_x:.0f}\", {self.pos_y:.0f}\"), heading: {self._get_heading():.0f}°")
                # Only use hint if it's a reasonable adjustment (not a huge turn)
                if abs(hint_angle) < 90:
                    self.log(f"  Adjusting {hint_angle:.0f}° toward zone hint...")
                    self.motor.turn(hint_angle)
                else:
                    self.log(f"  Hint angle {hint_angle:.0f}° too large - ignoring, will search visually")
            else:
                self.log(f"  No {grabbed_color} zone in map - will search visually")

            # Move forward a bit before visual search (helps camera see zone)
            self.log("  Moving 3\" forward before visual search...")
            self.motor.move(3)
            self._update_pos(3)

            # Survey for zone - ONLY accept matching color if we know it exists
            matching_zone_exists = grabbed_color in self.zones_found
            zone_found = self._search_for_zone(grabbed_color, strict=matching_zone_exists)

            # If not found, move forward and try again (3" at a time, up to 24")
            if not zone_found:
                self.log("  No zone visible - searching forward...")
                for search_step in range(8):  # Max 8 x 3" = 24"
                    # Update map with what we see
                    self._update_visible_area()

                    # Check blue safety before moving
                    is_safe, blue_dist = self._check_blue_safe()
                    if not is_safe:
                        self.log(f"  Blue line at {blue_dist*100:.0f}cm - stopping search")
                        break

                    self.log(f"  Moving forward 3\" (step {search_step + 1}/8)...")
                    self.motor.move(3)
                    self._update_pos(3)

                    zone_found = self._search_for_zone(grabbed_color, strict=matching_zone_exists)
                    if zone_found:
                        break

            if not zone_found:
                # No zone found after searching - just release here
                self.log("  No zone found after search - releasing can here")
                self.claw.open()
                self.motor.move(-6)  # Back up
                self._update_pos(-6)
                cans_deposited += 1
                continue

            # =====================================================
            # STEP 4: APPROACH ZONE (prefer matching color)
            # =====================================================
            self.log(f"--- STEP 4: Approaching zone (prefer {grabbed_color}) ---")
            zone_success, zone_color = self._visual_approach_zone(grabbed_color)
            if not zone_success:
                self.log("  Zone approach failed - releasing here")
                self.claw.open()
                self.motor.move(-6)
                self._update_pos(-6)
                cans_deposited += 1
                continue

            # =====================================================
            # STEP 5: DEPOSIT (check for existing cans first)
            # =====================================================
            self.log("--- STEP 5: Depositing ---")

            # Check if there are already cans in this zone area
            has_cans, can_info = self._check_zone_has_cans()
            if has_cans:
                self.log(f"  Zone has existing {can_info['color']} can at {can_info['depth_cm']:.0f}cm")
                self.log(f"  Shifting slightly to avoid collision...")
                self.motor.turn(15)  # Turn 15° to deposit beside existing can

            self._deposit_at_zone()

            cans_deposited += 1
            self.log(f"\n*** CAN #{cans_deposited} DEPOSITED in {zone_color} zone! ***\n")

            # =====================================================
            # STEP 6: RESET FOR NEXT CAN
            # =====================================================
            self.log("--- STEP 6: Resetting for next can ---")
            # Turn 180° (facing into zone, need to face arena)
            self.log("  Turning 180° to face arena...")
            self.motor.turn(180)
            # Move forward a bit into arena
            self.log("  Moving 6\" into arena...")
            self.motor.move(6)
            self._update_pos(6)
            # Update map
            self._update_visible_area()
            self._update_map()

        # End of game
        self.motor.stop()
        self.log("=" * 50)
        self.log(f"GAME COMPLETE: {cans_deposited} cans deposited")
        self.log("=" * 50)

        return cans_deposited

    def _check_zone_has_cans(self, target_color=None):
        """
        Check if there are cans already in/near the zone we're approaching.
        This helps avoid depositing on top of existing cans.

        Returns (has_cans, can_info) where can_info has color and position if found.
        """
        img, _ = self.cam.get_frames()
        if img is None:
            return False, None

        dets = self.yolo.detect(img, self.cam.get_depth_at_box)

        # Look for cans that are CLOSE (within 40cm = in/near zone)
        for d in dets:
            if d.is_can and d.depth_m > 0 and d.depth_m < 0.4:  # Within 40cm
                depth_cm = d.depth_m * 100
                color = d.class_name.replace('_can', '')
                self.log(f"  WARNING: {color.upper()} can detected at {depth_cm:.0f}cm (in zone area)")
                return True, {'color': color, 'depth_cm': depth_cm}

        return False, None

    def emergency_stop(self):
        """
        EMERGENCY STOP - Panic button.

        1. Stops motors immediately
        2. Opens claw (releases any held can)
        3. Resets position to (0, 0) - user will manually reposition robot
        4. Keeps map data intact

        After pressing S, manually place robot at starting position,
        then press G to resume game mode.
        """
        self.log("=" * 50)
        self.log("!!! EMERGENCY STOP !!!")
        self.log("=" * 50)

        # Stop everything
        self.motor.stop()
        self.claw.open()
        time.sleep(0.3)

        # Reset position (user will place robot at origin)
        self.pos_x = 0.0
        self.pos_y = 0.0

        self.log("Motors stopped, claw opened")
        self.log("Position reset to (0, 0)")
        self.log("")
        self.log(">>> Place robot at starting position <<<")
        self.log(">>> Press G to resume game mode <<<")
        self.log("=" * 50)

    def _remove_can_from_map(self, grabbed_color):
        """
        Remove a can of the specified color from our internal map.
        Removes the nearest can of that color to our current position.

        Args:
            grabbed_color: The color of the can we just grabbed.
        """
        if grabbed_color not in self.cans_found:
            self.log(f"  Warning: No {grabbed_color} cans in map to remove")
            return

        # Find nearest can of this color
        cans = self.cans_found[grabbed_color]
        nearest_dist = float('inf')
        nearest_idx = -1

        for i, c in enumerate(cans):
            dx = c['world_x'] - self.pos_x
            dy = c['world_y'] - self.pos_y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_idx = i

        if nearest_idx >= 0:
            removed = self.cans_found[grabbed_color].pop(nearest_idx)
            self.log(f"  Removed {grabbed_color} can from map at ({removed['world_x']:.0f}\", {removed['world_y']:.0f}\")")
            if not self.cans_found[grabbed_color]:
                del self.cans_found[grabbed_color]


# =============================================================================
# MAIN
# =============================================================================
def main():
    exp = TournamentExploration()

    print("Starting camera...")
    exp.cam.start()

    # Warm up camera
    for _ in range(10):
        exp.cam.get_frames()
        time.sleep(0.1)

    print("\n" + "=" * 40)
    print("TOURNAMENT MODE")
    print("=" * 40)
    print("[E] - Run exploration (30s)")
    print("[G] - Game phase (map + visual)")
    print("[S] - EMERGENCY STOP (open claw, reset position)")
    print("[M] - Show learned data")
    print("[T] - Test detection")
    print("[ESC] - Abort current action")
    print("[Q] - Quit")
    print("=" * 40)

    cv2.namedWindow('Tournament')
    cv2.namedWindow('Depth')

    try:
        while True:
            # Show camera feed with detections + depth map
            img, depth_frame = exp.cam.get_frames()
            if img is not None:
                # YOLO detections with depth labels
                disp = exp.yolo.draw(img.copy())
                dets = exp.yolo.detect(img, exp.cam.get_depth_at_box)
                for d in dets:
                    if d.depth_m > 0:
                        depth_cm = d.depth_m * 100
                        horiz_cm = depth_cm * math.cos(math.radians(ANGLE))
                        depth_in = horiz_cm / 2.54
                        cx, cy = d.center
                        cv2.putText(disp, f"{depth_in:.0f}in", (cx - 20, cy - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                cv2.imshow('Tournament', disp)

                # Depth map visualization (LIDAR-style)
                if depth_frame is not None:
                    # depth_frame is already a numpy array from get_frames()
                    depth_img = np.asanyarray(depth_frame)
                    # Normalize to 0-255 for visualization (0-3m range)
                    depth_colormap = cv2.applyColorMap(
                        cv2.convertScaleAbs(depth_img, alpha=0.08),  # Scale for 0-3m
                        cv2.COLORMAP_JET
                    )
                    cv2.imshow('Depth', depth_colormap)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == 27:  # ESC
                exp.abort = True
                print("ABORT!")
            elif key == ord('e'):
                exp.abort = False
                exp.explore()
            elif key == ord('g'):
                exp.abort = False
                count = exp.game_phase()
                print(f"\n*** Game phase: {count} cans deposited ***\n")
            elif key == ord('s'):
                exp.abort = True
                exp.emergency_stop()
            elif key == ord('m'):
                exp._print_results()
            elif key == ord('t'):
                # Test single detection
                print("\n--- TEST DETECTION ---")
                cans, zones = exp._detect_objects()
                print(f"Detected {len(cans)} cans, {len(zones)} zones")
                for c in cans:
                    print(f"  CAN {c['color']} @ {c['depth_in']:.0f}\" conf={c['confidence']:.2f}")
                for z in zones:
                    print(f"  ZONE {z['color']} @ {z['depth_in']:.0f}\"")

    finally:
        exp.motor.stop()
        exp.cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
