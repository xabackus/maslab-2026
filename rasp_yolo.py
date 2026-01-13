
"""YOLO detection for Raspberry Pi with Pi Camera"""

import cv2
from ultralytics import YOLO

cam = cv2.VideoCapture(0)
print("Using USB camera")

model = YOLO('yolov8n.pt')
print("Press 'q' to quit")

while True:

    ret, frame = cam.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    cv2.imshow('YOLO', results[0].plot())
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.stop()
cv2.destroyAllWindows()
