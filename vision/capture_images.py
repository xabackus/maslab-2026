"""Capture images from RealSense. SPACE=save, 1-8=folder, q=quit"""

import cv2, os, sys
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from realsense import RealSenseCamera

# LIDAR Image Data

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

  
folder = 'scenes' # Default 
with RealSenseCamera() as cam:
    print("SPACE=save, 1-8=folder, q=quit")
    while True:
        color, _ = cam.get_frames()

        cv2.putText(color, f"-> {folder}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('Capture', color)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'): break
        elif k == ord(' '): print(f"Saved: {save(color, folder)}")

        elif chr(k) in FOLDERS: folder = FOLDERS[chr(k)]; print(f"Folder: {folder}")
cv2.destroyAllWindows()
