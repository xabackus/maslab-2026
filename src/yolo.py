"""
YOLO Detector 
"""

import cv2
from dataclasses import dataclass
from typing import List, Tuple, Optional
from pathlib import Path
from config import YOLO_CLASSES, COLORS, MODEL_PATH


@dataclass
class Detection:
    """Single YOLO detection."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    center: Tuple[int, int]
    depth_m: float = 0.0

    @property
    def color(self): return COLORS.get(self.class_name, (128, 128, 128))
    @property
    def is_can(self): return 'can' in self.class_name
    @property
    def is_zone(self): return 'zone' in self.class_name


class YOLODetector:
    """YOLO detector: red/green/yellow cans, red/green/yellow zones, robot."""

    def __init__(self, model_path=None, conf_thresh=0.5):
        self.model = None
        self.conf_thresh = conf_thresh
        self._detections: List[Detection] = []
        self._load_model(model_path or MODEL_PATH)

    def _load_model(self, model_path):
        try:
            from ultralytics import YOLO
            model_path = Path(model_path)
            if not model_path.exists():
                print(f"[YOLO] Model not found: {model_path}")
                return
            self.model = YOLO(str(model_path))
            print(f"[YOLO] Loaded: {model_path} ({len(YOLO_CLASSES)} classes)")
        except ImportError:
            print("[YOLO] Run: pip install ultralytics")
        except Exception as e:
            print(f"[YOLO] Error: {e}")

    @property
    def available(self): return self.model is not None

    def detect(self, bgr_img, depth_func=None) -> List[Detection]:
        """Run YOLO detection. depth_func(x,y,w,h) -> meters."""
        self._detections = []
        if not self.available:
            return self._detections

        for r in self.model(bgr_img, verbose=False, conf=self.conf_thresh):
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                w, h = x2 - x1, y2 - y1
                class_id = int(box.cls[0])
                self._detections.append(Detection(
                    class_id=class_id,
                    class_name=YOLO_CLASSES.get(class_id, f'class_{class_id}'),
                    confidence=float(box.conf[0]),
                    bbox=(x1, y1, w, h),
                    center=(x1 + w//2, y1 + h//2),
                    depth_m=depth_func(x1, y1, w, h) if depth_func else 0.0,
                ))
        return self._detections

    def draw(self, img, detections: List[Detection] = None):
        """Draw detections on image."""
        out = img.copy()
        for det in (detections or self._detections):
            x, y, w, h = det.bbox
            cv2.rectangle(out, (x, y), (x+w, y+h), det.color, 2)
            label = f"{det.class_name} {det.confidence:.0%}" + (f" {det.depth_m*100:.0f}cm" if det.depth_m > 0 else "")
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x, y-lh-5), (x+lw+2, y), det.color, -1)
            cv2.putText(out, label, (x+1, y-3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        return out

    def get_cans(self, color: str = None) -> List[Detection]:
        cans = [d for d in self._detections if d.is_can]
        return [d for d in cans if color in d.class_name] if color else cans

    def get_zones(self, color: str = None) -> List[Detection]:
        zones = [d for d in self._detections if d.is_zone]
        return [d for d in zones if color in d.class_name] if color else zones

    def get_robots(self) -> List[Detection]:
        return [d for d in self._detections if d.class_name == 'robot']

    def get_nearest(self, detections: List[Detection] = None) -> Optional[Detection]:
        valid = [d for d in (detections or self._detections) if d.depth_m > 0]
        return min(valid, key=lambda d: d.depth_m) if valid else None

    @property
    def detections(self): return self._detections
