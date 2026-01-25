"""Test Runner. Keys: 1-9,0 for tests, q=quit, ESC=abort, s=save"""
import cv2
import time
from config import (FRAME_WIDTH, FRAME_HEIGHT, MIN_CONFIDENCE,
                    MIN_CAN_HEIGHT_PX, MAX_CAN_HEIGHT_PX, CENTER_TOLERANCE_PX,
                    BLUE_SAFETY_DISTANCE_M, CLAW_REACH_INCHES)
from depth import RealSenseCamera
from yolo import YOLODetector
from hsv import BlueBoundaryDetector
from motor import Motor
from claw import Claw
from utils import (get_horizontal_distance, is_fully_visible, is_ready_to_measure,
                   get_bottom_midpoint_depth, get_best_can, blue_blocks_path)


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

    def frame(self):
        img, _ = self.cam.get_frames()
        if img is None: return None, [], []
        return img, self.yolo.detect(img, self.cam.get_depth_at_box), self.hsv.detect(img, self.cam.get_depth)

    def blue_safe(self, blues):
        if not blues: return True, 999
        nearest = min((b.depth_m for b in blues if b.depth_m > 0), default=999)
        return nearest > BLUE_SAFETY_DISTANCE_M, nearest

    def log(self, msg):
        print(f"  {msg}")
        self.status = msg

    def t1(self):
        print("\n=== [1] Claw Open ===")
        self.claw.open(); self.log("Opened")

    def t2(self):
        print("\n=== [2] Claw Close ===")
        self.claw.close(); self.log("Closed")

    def t3(self):
        print("\n=== [3] Motor Fwd 6in ===")
        self.log(f"Moved {self.motor.move(6):.1f}in")

    def t4(self):
        print("\n=== [4] Motor Turn 90 ===")
        self.log(f"Turned {self.motor.turn(90):.1f}deg")

    def t5(self):
        print("\n=== [5] Approach Can ===")
        self.abort = False
        _, dets, blues = self.frame()
        t = get_best_can(dets)
        if not t: self.log("No can"); return False
        if blue_blocks_path(blues, t): self.log("Blue blocks path"); return False
        if t.bbox[3] > MAX_CAN_HEIGHT_PX:
            self.log("Too close, backing up"); self.motor.move(-6)
        self.log(f"Target: {t.class_name} {t.depth_m*100:.0f}cm")
        for _ in range(20):
            if self.abort: return False
            _, dets, _ = self.frame()
            t = get_best_can(dets)
            if not t: self.log("Lost target"); return False
            ready, reason = is_ready_to_measure(t)
            if ready: self.log("READY"); return True
            off = t.center[0] - FRAME_WIDTH // 2
            if abs(off) > CENTER_TOLERANCE_PX:
                self.motor.turn(max(-15, min(15, -off * 0.1))); time.sleep(0.2)
            elif t.bbox[3] < MIN_CAN_HEIGHT_PX:
                self.motor.move(4); time.sleep(0.2)
        return False

    def t6(self):
        print("\n=== [6] Blue Avoidance ===")
        _, _, blues = self.frame()
        safe, dist = self.blue_safe(blues)
        if safe: self.log(f"Safe, blue at {dist*100:.0f}cm")
        else:
            self.log(f"Blue at {dist*100:.0f}cm! Avoiding")
            self.motor.move(-6); self.motor.turn(90)

    def t7(self):
        print("\n=== [7] Grab Sequence ===")
        _, dets, _ = self.frame()
        t = get_best_can(dets)
        if not t: self.log("No can"); return False
        ready, reason = is_ready_to_measure(t)
        if not ready: self.log(f"Not ready: {reason}"); return False
        d = get_bottom_midpoint_depth(t, self.cam)
        if d <= 0: self.log("Bad depth"); return False
        h_in = get_horizontal_distance(d * 100) / 2.54
        self.log(f"Dist: {h_in:.1f}in")
        move = h_in - CLAW_REACH_INCHES
        if move > 1: self.motor.move(move); time.sleep(0.3)
        time.sleep(0.5); self.claw.open(); time.sleep(0.5); self.claw.close(); time.sleep(0.5)
        self.can_color = t.class_name.replace('_can', '')
        self.log(f"Grabbed {self.can_color}!")
        return True

    def t8(self):
        print("\n=== [8] Search Mode ===")
        self.abort = False
        for i in range(10):
            if self.abort: return False
            self.log(f"Search {i+1}/10")
            _, dets, blues = self.frame()
            t = get_best_can(dets)
            if t and t.confidence >= MIN_CONFIDENCE:
                self.log(f"Found {t.class_name}"); return True
            safe, _ = self.blue_safe(blues)
            if not safe: self.motor.move(-6); self.motor.turn(90); continue
            self.motor.move(6); time.sleep(0.2)
            self.motor.turn(30); time.sleep(0.2)
            _, dets, _ = self.frame()
            if get_best_can(dets): return True
            self.motor.turn(-60); time.sleep(0.2)
            _, dets, _ = self.frame()
            if get_best_can(dets): return True
            self.motor.turn(30)
        self.log("Not found"); return False

    def t9(self):
        print("\n=== [9] Find Zone ===")
        self.abort = False
        color = self.can_color or 'green'
        self.log(f"Looking for {color}_zone")
        for _ in range(12):
            if self.abort: return False
            _, dets, _ = self.frame()
            zones = [d for d in dets if d.is_zone and color in d.class_name and d.depth_m > 0]
            if zones:
                self.log(f"Found {zones[0].class_name}"); return True
            self.motor.turn(30); time.sleep(0.3)
        self.log("Zone not found"); return False

    def t0(self):
        print("\n" + "="*40 + "\n=== [0] FULL CYCLE ===\n" + "="*40)
        self.abort = False; self.can_color = None
        if not self.t8(): return False
        if self.abort: return False
        if not self.t5(): return False
        if self.abort: return False
        if not self.t7(): return False
        if self.abort: return False
        if not self.t9(): return False
        if self.abort: return False
        _, dets, _ = self.frame()
        zones = [d for d in dets if d.is_zone and self.can_color in d.class_name and d.depth_m > 0]
        if zones:
            h_in = get_horizontal_distance(zones[0].depth_m * 100) / 2.54
            if h_in > 6: self.motor.move(h_in - 6); time.sleep(0.3)
        self.claw.open(); time.sleep(0.5); self.motor.move(-6)
        self.log("COMPLETE!"); return True

    def run(self):
        self.cam.start()
        cv2.namedWindow('Tests')
        fps, fc, ft = 0, 0, time.time()
        try:
            while True:
                img, dets, blues = self.frame()
                if img is None: continue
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
                cv2.rectangle(disp, (480,35), (635,200), (30,30,30), -1)
                for i, txt in enumerate(["[1]Open [2]Close","[3]Fwd [4]Turn","[5]Approach","[6]Blue [7]Grab","[8]Search [9]Zone","[0] FULL CYCLE"]):
                    cv2.putText(disp, txt, (485, 52+i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
                cv2.imshow('Tests', disp)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'): break
                elif k == 27: self.abort = True
                elif k == ord('1'): self.t1()
                elif k == ord('2'): self.t2()
                elif k == ord('3'): self.t3()
                elif k == ord('4'): self.t4()
                elif k == ord('5'): self.t5()
                elif k == ord('6'): self.t6()
                elif k == ord('7'): self.t7()
                elif k == ord('8'): self.t8()
                elif k == ord('9'): self.t9()
                elif k == ord('0'): self.t0()
                elif k == ord('s'): cv2.imwrite(f'snap_{int(time.time())}.png', disp)
        finally:
            self.motor.stop(); self.cam.stop(); cv2.destroyAllWindows()

if __name__ == "__main__":
    TestRunner().run()
