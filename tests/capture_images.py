"""Capture images from RealSense. SPACE=save, 1-8=folder, q=quit"""
import pyrealsense2 as rs
import numpy as np
import cv2
import os
from datetime import datetime


# LIDAR TESTING DATA

BASE_DIR = os.path.join(os.path.dirname(__file__), 'images')
FOLDERS = {'1':'cans/red', '2':'cans/green', '3':'cans/gold',
           '4':'zones/red', '5':'zones/green', '6':'zones/gold',
           '7':'blue_line', '8':'scenes'}

def save(img, folder):
    path = os.path.join(BASE_DIR, folder)
    os.makedirs(path, exist_ok=True)
    name = f"img_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(os.path.join(path, name), img)
    return name


pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

folder = 'scenes'
print("SPACE=save, 1-8=folder, q=quit")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        color = np.asanyarray(color_frame.get_data())
        display = color.copy()

        cv2.putText(display, f"-> {folder}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('Capture', display)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'): break
        elif k == ord(' '): print(f"Saved: {save(color, folder)}")
        elif chr(k) in FOLDERS: folder = FOLDERS[chr(k)]; print(f"Folder: {folder}")
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
