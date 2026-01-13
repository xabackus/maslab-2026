
"""YOLO detection for Raspberry Pi with Pi Camera"""
import cv2
import time
from ultralytics import YOLO

cam = cv2.VideoCapture(0)
print("Using USB camera")

model = YOLO('yolov8n.pt')
print("Press 'q' to quit")

prev_time = time.time()

while True:

    ret, frame = cam.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    # Draw FPS on frame
    annotated_frame = results[0].plot()
    cv2.putText(annotated_frame, f'FPS: {fps:.1f}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('YOLO', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
