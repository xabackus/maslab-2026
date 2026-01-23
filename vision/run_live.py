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

from config import FRAME_WIDTH, FRAME_HEIGHT, CAMERA_HEIGHT_CM, ANGLE
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector


def get_horizontal_distance(depth_raw_cm, ANGLE):
    """
    Convert raw depth (slant distance) to horizontal distance using trigonometry.

        Camera
           |\ANGLE
           | \  depth_raw (hypotenuse)
    height |  \
           |   \
           |____\ Object
         horizontal

    We know cos(ANGLE) to be 0.5. 
    """
    
    if depth_raw_cm <= CAMERA_HEIGHT_CM:
        return 0.0  # Invalid: depth can't be less than camera height
    return (0.5*depth_raw_cm)


class LiveDetector:
    """Combined YOLO + HSV live detection."""

    def __init__(self, model_path=None):
        self.camera = RealSenseCamera()
        self.yolo = YOLODetector(model_path=model_path)
        self.hsv = BlueBoundaryDetector()
        self.paused = False
        self.show_depth = True
        self.snap_count = 0
        self.pixel_info = ""

    def _on_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.camera.color_image is None:
            return
        h, w = self.camera.color_image.shape[:2]
        ix = max(0, min(int(x * w / FRAME_WIDTH), w - 1))
        iy = max(0, min(int(y * h / FRAME_HEIGHT), h - 1))
        bgr = self.camera.color_image[iy, ix]
        hsv = cv2.cvtColor(self.camera.color_image[iy:iy+1, ix:ix+1], cv2.COLOR_BGR2HSV)[0, 0]

        # Get raw depth and calculate horizontal distance
        depth_raw_m = self.camera.get_depth(ix, iy)
        depth_raw_cm = depth_raw_m * 100
        horizontal_cm = get_horizontal_distance(depth_raw_cm)

        self.pixel_info = f"({ix},{iy}) RGB:{bgr[2]},{bgr[1]},{bgr[0]} HSV:{hsv[0]},{hsv[1]},{hsv[2]} Raw:{depth_raw_cm:.1f}cm Horiz:{horizontal_cm:.1f}cm"
        print(self.pixel_info)

    def run(self):
        """Main detection loop."""
        self.camera.start()
        cv2.namedWindow('MASLAB Vision')
        cv2.setMouseCallback('MASLAB Vision', self._on_click)
        print(f"\nCamera height: {CAMERA_HEIGHT_CM}cm")
        print(f"\nCamera Angle: {ANGLE} degreese") 
        print("Keys: q=quit, s=save, SPACE=pause, d=depth, CLICK=info\n")

        fps, fps_count, fps_time = 0, 0, time.time()
        color_img, depth_img, yolo_dets, blue_dets = None, None, [], []

        try:
            while True:
                if not self.paused:
                    color_img, depth_img = self.camera.get_frames()
                    if color_img is None:
                        continue
                    yolo_dets = self.yolo.detect(color_img, depth_func=self.camera.get_depth_at_box)
                    blue_dets = self.hsv.detect(color_img, depth_func=self.camera.get_depth)
                    fps_count += 1
                    if time.time() - fps_time >= 1.0:
                        fps, fps_count, fps_time = fps_count, 0, time.time()

                # Draw detections
                display = self.hsv.draw(self.yolo.draw(color_img.copy()))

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
                if self.pixel_info:
                    cv2.putText(display, self.pixel_info, (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

                cv2.imshow('MASLAB Vision', display)

                # Key handling
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27): break
                elif key == ord(' '): self.paused = not self.paused
                elif key == ord('s'):
                    cv2.imwrite(f'snap_{self.snap_count:04d}.png', display)
                    print(f"Saved: snap_{self.snap_count:04d}.png")
                    self.snap_count += 1
                elif key == ord('d'): self.show_depth = not self.show_depth

        except KeyboardInterrupt:
            pass
        finally:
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
