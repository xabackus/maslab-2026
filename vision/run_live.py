"""
Live Detection [YOLO (7 classes) + HSV (blue boundary) with RealSense depth]

Usage: python3 run_live.py [--test image] [--model weights.pt]
Keys: q=quit, s=save, SPACE=pause, d=depth, CLICK=info
"""

import cv2
import numpy as np
import time
import argparse
import math

from config import (
    FRAME_WIDTH, FRAME_HEIGHT, CAMERA_HEIGHT_CM,
    MIN_CONFIDENCE, BBOX_MARGIN, MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX,
    CENTER_TOLERANCE_PX, BLUE_SAFETY_DISTANCE_M, CLAW_REACH_INCHES
)
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector


def get_horizontal_distance(depth_raw_cm):
    """
    Convert raw depth (slant distance) to horizontal distance using trigonometry.

        Camera
           |\ANGLE
           | \  depth_raw (hypotenuse)
    height |  \
           |   \
           |____\ Object
         horizontal

    We know cos(ANGLE) to be 0.52249856471. 
    """
    return (0.52249856471*depth_raw_cm)


def is_ready_to_measure(det: Detection):
    """
    Check if detection meets all conditions for precise measurement.
    Returns (ready, reason_string).
    """
    x, y, w, h = det.bbox

    if det.confidence < MIN_CONFIDENCE:
        return False, f"conf {det.confidence:.0%}"

    # Fully visible check
    if x < BBOX_MARGIN or y < BBOX_MARGIN:
        return False, "clipped L/T"
    if x + w > FRAME_WIDTH - BBOX_MARGIN or y + h > FRAME_HEIGHT - BBOX_MARGIN:
        return False, "clipped R/B"

    # Size check
    if h < MIN_CAN_HEIGHT_PX:
        return False, f"far (h={h})"
    if h > MAX_CAN_HEIGHT_PX:
        return False, f"close (h={h})"

    # Center check
    cx = det.center[0]
    offset = cx - FRAME_WIDTH // 2
    if abs(offset) > CENTER_TOLERANCE_PX:
        return False, f"off {offset:+d}px"

    return True, "READY"


def get_bottom_midpoint_depth(det: Detection, camera):
    """Get depth at bottom midpoint of bounding box (where can touches floor)."""
    x, y, w, h = det.bbox
    bottom_x = x + w // 2
    bottom_y = min(y + h - 5, FRAME_HEIGHT - 1)

    # Sample small region for noise robustness
    depths = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            px = max(0, min(bottom_x + dx, FRAME_WIDTH - 1))
            py = max(0, min(bottom_y + dy, FRAME_HEIGHT - 1))
            d = camera.get_depth(px, py)
            if d > 0:
                depths.append(d)

    return np.median(depths) if depths else 0.0


class LiveDetector:
    """Combined YOLO and HSV live detection with motor/claw integration."""

    def __init__(self, model_path=None):
        self.camera = RealSenseCamera()
        self.yolo = YOLODetector(model_path=model_path)
        self.hsv = BlueBoundaryDetector()

        # Motor and claw (lazy loaded)
        self._motor = None
        self._claw = None

        self.paused = False
        self.show_depth = True
        self.snap_count = 0
        self.pixel_info = ""
        self.status_msg = ""

    @property
    def motor(self):
        if self._motor is None:
            from motor import Motor
            self._motor = Motor()
        return self._motor

    @property
    def claw(self):
        if self._claw is None:
            from claw import Claw
            self._claw = Claw()
        return self._claw

    def _on_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.camera.color_image is None:
            return
        h, w = self.camera.color_image.shape[:2]
        ix = max(0, min(int(x * w / FRAME_WIDTH), w - 1))
        iy = max(0, min(int(y * h / FRAME_HEIGHT), h - 1))
        bgr = self.camera.color_image[iy, ix]
        hsv = cv2.cvtColor(self.camera.color_image[iy:iy+1, ix:ix+1], cv2.COLOR_BGR2HSV)[0, 0]

        depth_raw_m = self.camera.get_depth(ix, iy)
        depth_raw_cm = depth_raw_m * 100
        horizontal_cm = get_horizontal_distance(depth_raw_cm)

        self.pixel_info = f"({ix},{iy}) RGB:{bgr[2]},{bgr[1]},{bgr[0]} HSV:{hsv[0]},{hsv[1]},{hsv[2]} Raw:{depth_raw_cm:.1f}cm Horiz:{horizontal_cm:.1f}cm"
        print(self.pixel_info)

    def _draw_target_info(self, display, target_det):
        """Draw target can info with ready-to-measure status."""
        if target_det is None:
            return display

        x, y, w, h = target_det.bbox
        ready, reason = is_ready_to_measure(target_det)

        # Highlight color based on ready status
        color = (0, 255, 0) if ready else (0, 165, 255)

        # Draw thick border around target
        cv2.rectangle(display, (x-2, y-2), (x+w+2, y+h+2), color, 3)

        # Draw bottom midpoint marker
        bmx, bmy = x + w//2, y + h
        cv2.circle(display, (bmx, bmy), 6, (255, 0, 255), -1)
        cv2.circle(display, (bmx, bmy), 6, (255, 255, 255), 2)

        # Get depths
        depth_center_m = target_det.depth_m
        depth_bottom_m = get_bottom_midpoint_depth(target_det, self.camera)

        depth_center_cm = depth_center_m * 100
        depth_bottom_cm = depth_bottom_m * 100
        horiz_cm = get_horizontal_distance(depth_bottom_cm)
        horiz_in = horiz_cm / 2.54

        # Info panel at bottom
        panel_h = 85
        dh, dw = display.shape[:2]
        cv2.rectangle(display, (0, dh - panel_h), (dw, dh), (30, 30, 30), -1)

        # Line 1: Target info
        line1 = f"TARGET: {target_det.class_name} {target_det.confidence:.0%} | bbox h={h}px"
        cv2.putText(display, line1, (10, dh - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Line 2: Depth info
        line2 = f"Center: {depth_center_cm:.1f}cm | Bottom: {depth_bottom_cm:.1f}cm | Horiz: {horiz_cm:.1f}cm ({horiz_in:.1f}in)"
        cv2.putText(display, line2, (10, dh - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Line 3: Ready status
        line3 = f"Status: {reason}"
        cv2.putText(display, line3, (10, dh - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Line 4: Move distance if ready
        if ready and horiz_in > CLAW_REACH_INCHES:
            move_dist = horiz_in - CLAW_REACH_INCHES
            line4 = f"Press 'm' to move {move_dist:.1f}in"
            cv2.putText(display, line4, (10, dh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        return display

    def _move_to_target(self, target_det):
        """Move to target can using two-phase approach."""
        if target_det is None:
            self.status_msg = "No target!"
            return

        ready, reason = is_ready_to_measure(target_det)
        if not ready:
            self.status_msg = f"Not ready: {reason}"
            return

        # Measure at bottom midpoint
        depth_m = get_bottom_midpoint_depth(target_det, self.camera)
        if depth_m <= 0:
            self.status_msg = "Invalid depth!"
            return

        depth_cm = depth_m * 100
        horiz_cm = get_horizontal_distance(depth_cm)
        horiz_in = horiz_cm / 2.54

        move_dist = horiz_in - CLAW_REACH_INCHES
        if move_dist <= 0:
            self.status_msg = "Already in reach!"
            return

        self.status_msg = f"Moving {move_dist:.1f}in..."
        print(f"\nMoving {move_dist:.1f} inches to target...")
        actual = self.motor.move(move_dist)
        self.status_msg = f"Moved {actual:.1f}in"

    def run(self):
        """Main detection loop."""
        self.camera.start()
        cv2.namedWindow('MASLAB Vision')
        cv2.setMouseCallback('MASLAB Vision', self._on_click)
        print(f"\nCamera height: {CAMERA_HEIGHT_CM}cm")
        print("Keys: q=quit, s=save, SPACE=pause, d=depth, m=move, g=grab, o=open")
        print("CLICK on pixels for info\n")

        fps, fps_count, fps_time = 0, 0, time.time()
        color_img, depth_img, yolo_dets, blue_dets = None, None, [], []
        target_det = None

        try:
            while True:
                if not self.paused:
                    color_img, depth_img = self.camera.get_frames()
                    if color_img is None:
                        continue
                    yolo_dets = self.yolo.detect(color_img, depth_func=self.camera.get_depth_at_box)
                    blue_dets = self.hsv.detect(color_img, depth_func=self.camera.get_depth)

                    # Find nearest can as target
                    cans = [d for d in yolo_dets if d.is_can and d.depth_m > 0]
                    target_det = min(cans, key=lambda d: d.depth_m) if cans else None

                    fps_count += 1
                    if time.time() - fps_time >= 1.0:
                        fps, fps_count, fps_time = fps_count, 0, time.time()

                # Draw detections
                display = self.hsv.draw(self.yolo.draw(color_img.copy()))

                # Draw target info
                display = self._draw_target_info(display, target_det)

                # Depth overlay (small corner view)
                if self.show_depth and depth_img is not None and depth_img.max() > 0:
                    depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_img, alpha=0.03), cv2.COLORMAP_JET)
                    dh, dw = depth_vis.shape[:2]
                    small = cv2.resize(depth_vis, (dw // 4, dh // 4))
                    display[10:10+small.shape[0], -small.shape[1]-10:-10] = small

                # HUD
                h, w = display.shape[:2]
                cv2.rectangle(display, (0, 0), (w, 30), (40, 40, 40), -1)
                cv2.putText(display, f"FPS:{fps} | YOLO:{len(yolo_dets)} | BLUE:{len(blue_dets)}",
                           (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if self.paused:
                    cv2.putText(display, "PAUSED", (w//2-50, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                if self.status_msg:
                    cv2.putText(display, self.status_msg, (w//2-100, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                if self.pixel_info:
                    # Show at top of target panel area
                    cv2.putText(display, self.pixel_info, (10, h-90), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

                cv2.imshow('MASLAB Vision', display)

                # Key handling
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                elif key == ord(' '):
                    self.paused = not self.paused
                elif key == ord('s'):
                    cv2.imwrite(f'snap_{self.snap_count:04d}.png', display)
                    print(f"Saved: snap_{self.snap_count:04d}.png")
                    self.snap_count += 1
                elif key == ord('d'):
                    self.show_depth = not self.show_depth
                elif key == ord('m'):
                    self._move_to_target(target_det)
                elif key == ord('g'):
                    print("Grabbing...")
                    self.claw.grab()
                    self.status_msg = "Grabbed!"
                elif key == ord('o'):
                    print("Opening claw...")
                    self.claw.open()
                    self.status_msg = "Opened!"

        except KeyboardInterrupt:
            pass
        finally:
            if self._motor:
                self._motor.stop()
            self.camera.stop()
            cv2.destroyAllWindows()


def test_on_image(image_path, model_path=None):
    """Test detection on a single image."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"Cannot read: {image_path}")
        return
    yolo = YOLODetector(model_path=model_path)
    hsv = BlueBoundaryDetector()
    yolo_dets = yolo.detect(img)
    blue_dets = hsv.detect(img)
    print(f"\nYOLO: {len(yolo_dets)} | Blue: {len(blue_dets)}")
    for d in yolo_dets:
        print(f"  {d.class_name}: {d.confidence:.0%}")
    cv2.imshow('Test', hsv.draw(yolo.draw(img)))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MASLAB Live Detection')
    parser.add_argument('--test', '-t', help='Test on image')
    parser.add_argument('--model', '-m', help='Model weights path')
    args = parser.parse_args()
    if args.test:
        test_on_image(args.test, model_path=args.model)
    else:
        LiveDetector(model_path=args.model).run()
