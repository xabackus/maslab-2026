"""
MASLAB 2026 Tournament - Exploration Phase

EXPLORATION (T-shaped pattern):
    1. Drive 3ft forward, snapshot
    2. Turn left 90°, snapshot | Turn right 180°, snapshot | Turn left 90° (face forward)
    3. Drive 3ft forward, snapshot
    4. Turn left 90°, snapshot
    5. Drive 2ft forward, snapshot | Turn 180°, snapshot | Drive 2ft, snapshot
    6. Turn 180°, drive 2ft back to center
    7. Turn left 90° (face origin), drive 6ft to origin
    8. Turn 180° to prepare for competition

Windows:
    - Tournament: YOLO detections + depth labels
    - Depth: Colorized depth map (LIDAR view)
    - Map: Cartesian map of found objects
    - Camera: Live feed during scanning

Controls:
    [E] - Run exploration
    [M] - Show learned data
    [T] - Test detection
    [ESC] - Abort
    [Q] - Quit
"""

import cv2
import time
import math
import numpy as np
from config import FRAME_WIDTH, FRAME_HEIGHT, ANGLE
from depth import RealSenseCamera
from yolo import YOLODetector
from motor import Motor

# =============================================================================
# T-PATTERN EXPLORATION CONSTANTS (all distances in inches)
# =============================================================================
T_STEM_DIST_1 = 36        # First leg: 3 feet forward
T_STEM_DIST_2 = 36        # Second leg: 3 more feet forward (total 6ft to T-junction)
T_ARM_DIST = 24           # T-arm: 2 feet left/right
T_RETURN_DIST = 72        # Return: 6 feet back to origin
SCAN_PAUSE = 0.5          # Pause time for snapshot
from claw import Claw


class TournamentExploration:
    def __init__(self):
        print("[INIT] Starting...")
        self.cam = RealSenseCamera()
        self.yolo = YOLODetector()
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

        # Map visualization (200x200 image, 1 pixel = 1 inch, center = 100,100)
        self.map_img = None
        self._init_map()

        print("[INIT] Ready!")

    def _init_map(self):
        """Initialize blank map."""
        self.map_img = np.ones((200, 200, 3), dtype=np.uint8) * 50  # Dark gray background
        # Draw grid lines every 24" (2 feet)
        for i in range(0, 200, 24):
            cv2.line(self.map_img, (i, 0), (i, 200), (70, 70, 70), 1)
            cv2.line(self.map_img, (0, i), (200, i), (70, 70, 70), 1)
        # Mark origin
        cv2.circle(self.map_img, (100, 100), 3, (255, 255, 255), -1)

    def _update_map(self):
        """Update map with current data."""
        self._init_map()  # Reset

        # Colors for objects
        COLORS = {'red': (0, 0, 255), 'green': (0, 255, 0), 'yellow': (0, 255, 255)}

        # Draw robot position (blue triangle)
        rx = int(100 + self.pos_x)
        ry = int(100 - self.pos_y)  # Y is inverted (up = positive)
        cv2.circle(self.map_img, (rx, ry), 5, (255, 100, 0), -1)

        # Draw robot heading line
        h_rad = math.radians(self._get_heading())
        hx = int(rx + 15 * math.sin(h_rad))
        hy = int(ry - 15 * math.cos(h_rad))
        cv2.line(self.map_img, (rx, ry), (hx, hy), (255, 100, 0), 2)

        # Draw cans
        for color, cans in self.cans_found.items():
            col = COLORS.get(color, (200, 200, 200))
            for c in cans:
                cx = int(100 + c['world_x'])
                cy = int(100 - c['world_y'])
                if 0 <= cx < 200 and 0 <= cy < 200:
                    cv2.circle(self.map_img, (cx, cy), 4, col, -1)

        # Draw zones (squares)
        for color, z in self.zones_found.items():
            col = COLORS.get(color, (200, 200, 200))
            zx = int(100 + z['world_x'])
            zy = int(100 - z['world_y'])
            if 0 <= zx < 200 and 0 <= zy < 200:
                cv2.rectangle(self.map_img, (zx-6, zy-6), (zx+6, zy+6), col, 2)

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
        Take multiple frames and return detected cans and zones.
        Returns: (cans, zones) where each is list of dicts with color, depth, x_offset
        """
        cans = []
        zones = []

        # Take 3 frames for stability
        for _ in range(3):
            img, depth_frame = self.cam.get_frames()
            if img is None:
                continue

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
                        # Draw depth text near detection
                        cx, cy = d.center
                        label = f"{depth_in:.0f}in ({depth_cm:.0f}cm)"
                        cv2.putText(disp, label, (cx - 40, cy - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                # Add position/heading overlay
                h = self._get_heading()
                cv2.putText(disp, f"Pos: ({self.pos_x:.0f}\", {self.pos_y:.0f}\") H: {h:.0f}deg",
                           (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Show depth at center of frame (like LIDAR forward distance)
                center_depth = self.cam.get_depth(FRAME_WIDTH // 2, FRAME_HEIGHT // 2)
                if center_depth > 0:
                    cd_cm = center_depth * 100
                    cd_in = cd_cm * math.cos(math.radians(ANGLE)) / 2.54
                    cv2.putText(disp, f"Center: {cd_in:.0f}in", (10, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                cv2.imshow('Camera', disp)
                cv2.waitKey(1)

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
                    cans.append(obj)
                elif d.is_zone:
                    zones.append(obj)

            time.sleep(0.05)

        return cans, zones

    # =========================================================================
    # 3-DIRECTION SCAN (forward, right, left)
    # =========================================================================
    def _scan_3dir(self, scan_num):
        """
        3-direction scan: forward, right (+90°), left (-90°).
        Uses large turns to minimize error accumulation.
        Pattern: scan forward → turn 90° right → scan → turn 180° left → scan → turn 90° right (back)
        """
        self.log(f"=== 3-DIR SCAN #{scan_num} ===")
        start_h = self._get_heading()
        PAUSE = 0.5

        # Direction labels for logging
        directions = ["FORWARD", "RIGHT", "LEFT"]
        turns = [0, 90, -180, 90]  # turn amounts: none, +90, -180 (to left), +90 (back)

        for i, direction in enumerate(directions):
            if self.abort:
                return

            # Turn if needed
            if turns[i] != 0:
                self.log(f"  Turning {turns[i]:+d}°...")
                self.motor.turn(turns[i])
                time.sleep(0.3)

            current_h = self._get_heading()
            self.log(f"  Scanning {direction} (IMU: {current_h:.0f}°)")

            # Pause and detect
            time.sleep(PAUSE)
            cans, zones = self._detect_objects()

            # Log what we see
            if cans:
                for c in cans:
                    self.log(f"    CAN {c['color'].upper()} @ {c['depth_in']:.0f}\" ({c['depth_cm']:.0f}cm) conf={c['confidence']:.2f}")
            if zones:
                for z in zones:
                    self.log(f"    ZONE {z['color'].upper()} @ {z['depth_in']:.0f}\" ({z['depth_cm']:.0f}cm)")
            if not cans and not zones:
                self.log(f"    (nothing)")

            # Record objects with world positions
            for c in cans:
                self._record_can(c, current_h)
            for z in zones:
                self._record_zone(z, current_h)

            # Update map
            self._update_map()
            cv2.waitKey(1)

        # Return to forward heading
        self.log(f"  Returning to forward...")
        self.motor.turn(90)  # +90 to get back from left (-90) to forward (0)
        time.sleep(0.3)

        current = self._get_heading()
        self.log(f"  Final heading: {current:.0f}° (started at {start_h:.0f}°)")
        self.log(f"=== SCAN #{scan_num} COMPLETE ===")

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
        """Record a zone with world position."""
        color = zone['color']

        if color in self.zones_found:
            return  # Already have this zone

        world_angle = self._normalize(robot_heading + zone['angle_offset'])
        h_rad = math.radians(world_angle)
        obj_x = self.pos_x + zone['depth_in'] * math.sin(h_rad)
        obj_y = self.pos_y + zone['depth_in'] * math.cos(h_rad)

        self.zones_found[color] = {
            'world_x': obj_x,
            'world_y': obj_y,
            'angle': world_angle,
            'distance': zone['depth_in'],
            'seen_from': (self.pos_x, self.pos_y),
        }
        self.log(f"    ★ RECORDED {color.upper()} zone at ({obj_x:.0f}\", {obj_y:.0f}\")")

    # =========================================================================
    # EXPLORATION (T-PATTERN)
    # =========================================================================
    def _snapshot(self, label=""):
        """Take a snapshot: detect objects and record them."""
        if self.abort:
            return
        self.log(f"  📷 SNAPSHOT: {label}")
        time.sleep(SCAN_PAUSE)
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
        T-PATTERN EXPLORATION:
        1. Drive 3ft forward, snapshot
        2. Turn left 90°, snapshot | Turn right 180°, snapshot | Turn left 90°
        3. Drive 3ft forward, snapshot
        4. Turn left 90°, snapshot
        5. Drive 2ft, snapshot | Turn 180°, snapshot | Drive 2ft, snapshot
        6. Turn 180°, drive 2ft back to T-junction
        7. Turn left 90° (face origin), drive 6ft to origin
        8. Turn 180° to prepare for competition
        """
        self.log("=" * 50)
        self.log("T-PATTERN EXPLORATION START")
        self.log("=" * 50)

        # Open claw first
        self.log("Opening claw...")
        self.claw.open()
        time.sleep(0.5)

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
        # STEM OF T: Drive forward along center
        # =====================================================================
        self.log("--- STEP 1: Drive 3ft forward ---")
        self.motor.move(T_STEM_DIST_1)
        self._update_pos(T_STEM_DIST_1)
        self._log_pos("After 3ft")
        self._snapshot("center (3ft)")
        if self.abort: return

        # Look left and right at first stop
        self.log("--- STEP 2: Scan left/right ---")
        self.motor.turn(-90)  # Turn left 90°
        time.sleep(0.3)
        self._snapshot("left")
        if self.abort: return

        self.motor.turn(180)  # Turn right 180° (now facing right)
        time.sleep(0.3)
        self._snapshot("right")
        if self.abort: return

        self.motor.turn(-90)  # Turn left 90° (back to forward)
        time.sleep(0.3)

        # Continue forward
        self.log("--- STEP 3: Drive 3ft more to T-junction ---")
        self.motor.move(T_STEM_DIST_2)
        self._update_pos(T_STEM_DIST_2)
        self._log_pos("At T-junction (6ft)")
        self._snapshot("center (6ft)")
        if self.abort: return

        # =====================================================================
        # LEFT ARM OF T
        # =====================================================================
        self.log("--- STEP 4: Turn left, explore left arm ---")
        self.motor.turn(-90)  # Turn left 90°
        time.sleep(0.3)
        self._snapshot("facing left arm")
        if self.abort: return

        self.log("--- STEP 5: Drive 2ft left ---")
        self.motor.move(T_ARM_DIST)
        # Update position (now moving in -X direction)
        h_rad = math.radians(self._get_heading())
        self.pos_x += T_ARM_DIST * math.sin(h_rad)
        self.pos_y += T_ARM_DIST * math.cos(h_rad)
        self._log_pos("End of left arm")
        self._snapshot("left arm end")
        if self.abort: return

        # =====================================================================
        # CROSS TO RIGHT ARM
        # =====================================================================
        self.log("--- STEP 6: Turn 180°, look back ---")
        self.motor.turn(180)
        time.sleep(0.3)
        self._snapshot("from left arm looking back")
        if self.abort: return

        self.log("--- STEP 7: Drive 2ft back to T-junction ---")
        self.motor.move(T_ARM_DIST)
        h_rad = math.radians(self._get_heading())
        self.pos_x += T_ARM_DIST * math.sin(h_rad)
        self.pos_y += T_ARM_DIST * math.cos(h_rad)
        self._log_pos("Back at T-junction")
        self._snapshot("T-junction center")
        if self.abort: return

        self.log("--- STEP 8: Continue to right arm ---")
        self.motor.move(T_ARM_DIST)
        h_rad = math.radians(self._get_heading())
        self.pos_x += T_ARM_DIST * math.sin(h_rad)
        self.pos_y += T_ARM_DIST * math.cos(h_rad)
        self._log_pos("End of right arm")
        self._snapshot("right arm end")
        if self.abort: return

        # =====================================================================
        # RETURN TO ORIGIN
        # =====================================================================
        self.log("--- STEP 9: Turn 180°, drive back to T-junction ---")
        self.motor.turn(180)
        time.sleep(0.3)
        self.motor.move(T_ARM_DIST)
        h_rad = math.radians(self._get_heading())
        self.pos_x += T_ARM_DIST * math.sin(h_rad)
        self.pos_y += T_ARM_DIST * math.cos(h_rad)
        self._log_pos("Back at T-junction")
        if self.abort: return

        self.log("--- STEP 10: Turn left 90° (face origin) ---")
        self.motor.turn(-90)  # Now facing back toward origin
        time.sleep(0.3)

        self.log("--- STEP 11: Drive 6ft to origin ---")
        self.motor.move(T_RETURN_DIST)
        self.pos_x = 0.0
        self.pos_y = 0.0
        self._log_pos("Back at origin")
        if self.abort: return

        self.log("--- STEP 12: Turn 180° to face forward ---")
        self.motor.turn(180)
        time.sleep(0.3)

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
    print("TOURNAMENT - EXPLORATION MODE")
    print("=" * 40)
    print("[E] - Run exploration")
    print("[M] - Show learned data")
    print("[T] - Test detection (single frame)")
    print("[ESC] - Abort")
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
