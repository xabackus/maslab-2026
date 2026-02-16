"""
RealSense D435i wrapper.
"""

import numpy as np
import pyrealsense2 as rs
from config import FRAME_WIDTH, FRAME_HEIGHT, FRAME_RATE, MIN_DEPTH_M, MAX_DEPTH_M


class RealSenseCamera:
    """Intel RealSense D435i with aligned depth."""

    def __init__(self, width=FRAME_WIDTH, height=FRAME_HEIGHT, fps=FRAME_RATE):
        self.width, self.height, self.fps = width, height, fps
        self._pipeline = self._align = self._depth_frame = None
        self._color_image = self._depth_image = None

    def start(self):
        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self._pipeline.start(config)
        self._align = rs.align(rs.stream.color)
        for _ in range(30): self._pipeline.wait_for_frames()  # auto-exposure settle
        print(f"RealSense: {self.width}x{self.height}@{self.fps}fps")

    def stop(self):
        if self._pipeline:
            self._pipeline.stop()
            self._pipeline = None

    def get_frames(self):
        frames = self._align.process(self._pipeline.wait_for_frames())
        self._depth_frame = frames.get_depth_frame()
        self._color_image = np.asanyarray(frames.get_color_frame().get_data())
        self._depth_image = np.asanyarray(self._depth_frame.get_data())
        return self._color_image, self._depth_image

    def get_depth(self, x, y):
        """Depth at pixel (meters). Returns 0 if invalid."""
        if self._depth_frame is None: return 0.0
        d = self._depth_frame.get_distance(max(0, min(int(x), self.width-1)), max(0, min(int(y), self.height-1)))
        return d if MIN_DEPTH_M <= d <= MAX_DEPTH_M else 0.0

    def get_depth_at_box(self, x, y, w, h):
        """Median depth in box center (robust to noise)."""
        if self._depth_frame is None: return 0.0
        cx, cy, size = x + w//2, y + h//2, min(w, h)//3
        depths = []
        for py in range(max(0, cy-size), min(self.height, cy+size), 2):
            for px in range(max(0, cx-size), min(self.width, cx+size), 2):
                d = self._depth_frame.get_distance(px, py)
                if MIN_DEPTH_M <= d <= MAX_DEPTH_M: depths.append(d)
        return float(np.median(depths)) if depths else 0.0

    @property
    def color_image(self): return self._color_image
    @property
    def depth_image(self): return self._depth_image
    def __enter__(self): self.start(); return self
    def __exit__(self, *args): self.stop()
