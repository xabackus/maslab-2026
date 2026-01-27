"""
Live Detection [YOLO (7 classes) + HSV (blue boundary) with RealSense depth]

Usage: python3 run_live.py [--test image] [--model weights.pt]
Keys: q=quit, s=save, SPACE=pause, d=depth, m=move, g=grab, o=open, CLICK=info
"""
import cv2
import time
import argparse
from config import FRAME_WIDTH, FRAME_HEIGHT, CAMERA_HEIGHT_CM, CLAW_REACH_INCHES
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from utils import get_horizontal_distance, is_ready_to_measure


class LiveDetector:
    """Combined YOLO and HSV live detection with motor/claw integration."""

    def __init__(self, model_path=None):
        self.camera = RealSenseCamera()
        self.yolo = YOLODetector(model_path=model_path)
        self.hsv = BlueBoundaryDetector()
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
        horiz_cm = get_horizontal_distance(depth_raw_cm)
        self.pixel_info = f"({ix},{iy}) RGB:{bgr[2]},{bgr[1]},{bgr[0]} HSV:{hsv[0]},{hsv[1]},{hsv[2]} Raw:{depth_raw_cm:.1f}cm Horiz:{horiz_cm:.1f}cm"
        print(self.pixel_info)

    def _draw_target_info(self, display, target):
        if target is None:
            return display
        x, y, w, h = target.bbox
        ready, reason = is_ready_to_measure(target)
        color = (0, 255, 0) if ready else (0, 165, 255)
        cv2.rectangle(display, (x-2, y-2), (x+w+2, y+h+2), color, 3)
        bmx, bmy = x + w//2, y + h
        cv2.circle(display, (bmx, bmy), 6, (255, 0, 255), -1)
        cv2.circle(display, (bmx, bmy), 6, (255, 255, 255), 2)
        depth_center_cm = target.depth_m * 100
        # Use detection depth if available, otherwise get depth at center pixel
        if hasattr(target, 'depth_m') and target.depth_m > 0:
            depth_m = target.depth_m
        else:
            depth_m = self.camera.get_depth(bmx, bmy)
        depth_cm = depth_m * 100
        horiz_cm = get_horizontal_distance(depth_cm)
        horiz_in = horiz_cm / 2.54
        dh, dw = display.shape[:2]
        cv2.rectangle(display, (0, dh - 85), (dw, dh), (30, 30, 30), -1)
        cv2.putText(display, f"TARGET: {target.class_name} {target.confidence:.0%} | h={h}px", (10, dh-65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(display, f"Center:{depth_center_cm:.1f}cm | Depth:{depth_cm:.1f}cm | Horiz:{horiz_cm:.1f}cm ({horiz_in:.1f}in)", (10, dh-45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
        cv2.putText(display, f"Status: {reason}", (10, dh-25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if ready and horiz_in > CLAW_REACH_INCHES:
            cv2.putText(display, f"Press 'm' to move {horiz_in - CLAW_REACH_INCHES:.1f}in", (10, dh-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        return display

    def _move_to_target(self, target):
        if target is None:
            self.status_msg = "No target!"; return
        ready, reason = is_ready_to_measure(target)
        if not ready:
            self.status_msg = f"Not ready: {reason}"; return
        # Use detection depth if available, otherwise get depth at center pixel
        if hasattr(target, 'depth_m') and target.depth_m > 0:
            depth_m = target.depth_m
        else:
            x, y, w, h = target.bbox
            px, py = x + w // 2, y + h // 2
            depth_m = self.camera.get_depth(px, py)
        if depth_m <= 0:
            self.status_msg = "Invalid depth!"; return
        horiz_in = get_horizontal_distance(depth_m * 100) / 2.54
        move_dist = horiz_in - CLAW_REACH_INCHES
        if move_dist <= 0:
            self.status_msg = "Already in reach!"; return
        self.status_msg = f"Moving {move_dist:.1f}in..."
        print(f"\nMoving {move_dist:.1f} inches to target...")
        actual = self.motor.move(move_dist)
        self.status_msg = f"Moved {actual:.1f}in"

    def run(self):
        self.camera.start()
        cv2.namedWindow('MASLAB Vision')
        cv2.setMouseCallback('MASLAB Vision', self._on_click)
        print(f"\nCamera height: {CAMERA_HEIGHT_CM}cm")
        print("Keys: q=quit, s=save, SPACE=pause, d=depth, m=move, g=grab, o=open\n")
        fps, fps_count, fps_time = 0, 0, time.time()
        color_img, depth_img, yolo_dets, blue_dets, target = None, None, [], [], None
        try:
            while True:
                if not self.paused:
                    color_img, depth_img = self.camera.get_frames()
                    if color_img is None: continue
                    yolo_dets = self.yolo.detect(color_img, depth_func=self.camera.get_depth_at_box)
                    blue_dets = self.hsv.detect(color_img, depth_func=self.camera.get_depth)
                    cans = [d for d in yolo_dets if d.is_can and d.depth_m > 0]
                    target = min(cans, key=lambda d: d.depth_m) if cans else None
                    fps_count += 1
                    if time.time() - fps_time >= 1.0:
                        fps, fps_count, fps_time = fps_count, 0, time.time()
                display = self.hsv.draw(self.yolo.draw(color_img.copy()))
                display = self._draw_target_info(display, target)
                if self.show_depth and depth_img is not None and depth_img.max() > 0:
                    dv = cv2.applyColorMap(cv2.convertScaleAbs(depth_img, alpha=0.03), cv2.COLORMAP_JET)
                    small = cv2.resize(dv, (dv.shape[1]//4, dv.shape[0]//4))
                    display[10:10+small.shape[0], -small.shape[1]-10:-10] = small
                h, w = display.shape[:2]
                cv2.rectangle(display, (0, 0), (w, 30), (40, 40, 40), -1)
                cv2.putText(display, f"FPS:{fps} | YOLO:{len(yolo_dets)} | BLUE:{len(blue_dets)}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                if self.paused:
                    cv2.putText(display, "PAUSED", (w//2-50, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
                if self.status_msg:
                    cv2.putText(display, self.status_msg, (w//2-100, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                if self.pixel_info:
                    cv2.putText(display, self.pixel_info, (10, h-90), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
                cv2.imshow('MASLAB Vision', display)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord('q'), 27): break
                elif k == ord(' '): self.paused = not self.paused
                elif k == ord('s'):
                    cv2.imwrite(f'snap_{self.snap_count:04d}.png', display)
                    print(f"Saved: snap_{self.snap_count:04d}.png"); self.snap_count += 1
                elif k == ord('d'): self.show_depth = not self.show_depth
                elif k == ord('m'): self._move_to_target(target)
                elif k == ord('g'): self.claw.grab(); self.status_msg = "Grabbed!"
                elif k == ord('o'): self.claw.open(); self.status_msg = "Opened!"
        except KeyboardInterrupt: pass
        finally:
            if self._motor: self._motor.stop()
            self.camera.stop(); cv2.destroyAllWindows()


def test_on_image(path, model_path=None):
    img = cv2.imread(path)
    if img is None: print(f"Cannot read: {path}"); return
    yolo, hsv = YOLODetector(model_path=model_path), BlueBoundaryDetector()
    yd, bd = yolo.detect(img), hsv.detect(img)
    print(f"\nYOLO:{len(yd)} | Blue:{len(bd)}")
    for d in yd: print(f"  {d.class_name}: {d.confidence:.0%}")
    cv2.imshow('Test', hsv.draw(yolo.draw(img)))
    cv2.waitKey(0); cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--test', '-t', help='Test on image')
    p.add_argument('--model', '-m', help='Model weights')
    a = p.parse_args()
    if a.test: test_on_image(a.test, a.model)
    else: LiveDetector(a.model).run()
