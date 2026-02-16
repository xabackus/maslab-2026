"""
HSV Blue Boundary Detector.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
from config import HSV_BLUE, COLORS


@dataclass
class BlueBoundary:
    """Detected blue boundary segment."""
    contour: np.ndarray
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    center: Tuple[int, int]
    area: int
    depth_m: float = 0.0

    @property
    def color(self): return COLORS['blue_boundary']


class BlueBoundaryDetector:
    """Detect blue boundary tape via HSV."""

    def __init__(self, min_area=300, min_elongation=3.0):
        self.min_area = min_area
        self.min_elongation = min_elongation
        self._detections: List[BlueBoundary] = []
        self._mask = None

    def detect(self, bgr_img, depth_func=None) -> List[BlueBoundary]:
        """Detect blue boundary segments. depth_func(x,y) -> meters."""
        self._detections = []
        hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        self._mask = cv2.inRange(hsv, HSV_BLUE['lower'], HSV_BLUE['upper'])

        # Morphological cleanup
        kernel = np.ones((3, 3), np.uint8)
        self._mask = cv2.morphologyEx(self._mask, cv2.MORPH_OPEN, kernel)
        self._mask = cv2.morphologyEx(self._mask, cv2.MORPH_CLOSE, kernel)

        for cnt in cv2.findContours(self._mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)

            # Filter: must be elongated (tape-like) or large
            rect_w, rect_h = cv2.minAreaRect(cnt)[1]
            if rect_w > 0 and rect_h > 0:
                if max(rect_w, rect_h) / min(rect_w, rect_h) < self.min_elongation and area < 2000:
                    continue

            M = cv2.moments(cnt)
            cx, cy = (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])) if M["m00"] > 0 else (x+w//2, y+h//2)

            self._detections.append(BlueBoundary(
                contour=cnt, bbox=(x, y, w, h), center=(cx, cy),
                area=area, depth_m=depth_func(cx, cy) if depth_func else 0.0,
            ))
        return self._detections

    def get_nearest_boundary_point(self, from_x, from_y) -> Optional[Tuple[int, int, float]]:
        """Find nearest blue pixel. Returns (x, y, pixel_distance) or None."""
        if self._mask is None or not np.any(self._mask):
            return None
        points = np.column_stack(np.where(self._mask > 0))  # (y, x) format
        if len(points) == 0:
            return None
        distances = np.sqrt((points[:, 1] - from_x)**2 + (points[:, 0] - from_y)**2)
        idx = np.argmin(distances)
        return (int(points[idx, 1]), int(points[idx, 0]), float(distances[idx]))

    def draw(self, img, detections: List[BlueBoundary] = None):
        """Draw detections on image."""
        out = img.copy()
        for det in (detections or self._detections):
            cv2.drawContours(out, [det.contour], -1, det.color, 2)
            label = f"BLUE {det.depth_m*100:.0f}cm" if det.depth_m > 0 else "BLUE"
            cv2.putText(out, label, (det.bbox[0], det.bbox[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, det.color, 2)
        return out

    @property
    def detections(self): return self._detections
    @property
    def mask(self): return self._mask
