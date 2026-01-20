"""
Training Data Collection Script
Captures images from RealSense for training a can detection model.

Usage:
    python collect_training_data.py

Controls:
    SPACE - Save current frame
    r - Start/stop recording (auto-save every 0.5s)
    1/2/3 - Set label for next saves (red/green/yellow) - optional metadata
    q - Quit

Tips for good training data:
    - Capture 150-300 images total
    - Vary distance (0.2m to 2m)
    - Vary angle (straight on, angled, from above)
    - Include 1, 2, 3+ cans in frame
    - Include "hard negatives" (no cans, or similar colored objects)
    - Move around the competition environment
    - Vary lighting if possible
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import os
from datetime import datetime

# Configuration
OUTPUT_DIR = "training_images"
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
AUTO_SAVE_INTERVAL = 0.5  # seconds between auto-saves when recording

def main():
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Count existing images to continue numbering
    existing = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.jpg')]
    image_count = len(existing)
    print(f"Found {image_count} existing images in {OUTPUT_DIR}/")
    
    # Initialize RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.bgr8, 30)
    pipeline.start(config)
    
    print("\n=== Training Data Collection ===")
    print("Controls:")
    print("  SPACE - Save current frame")
    print("  r     - Toggle auto-recording")
    print("  1/2/3 - Label hint: red/green/yellow (optional)")
    print("  0     - Label hint: no cans (negative sample)")
    print("  q     - Quit")
    print("================================\n")
    
    recording = False
    last_save_time = 0
    current_label = "mixed"  # Default label hint
    
    try:
        while True:
            # Get frame
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            
            frame = np.asanyarray(color_frame.get_data())
            display = frame.copy()
            
            # Draw status
            status = f"Images: {image_count} | Label: {current_label}"
            if recording:
                status += " | [RECORDING]"
                # Flashing red circle
                if int(datetime.now().timestamp() * 2) % 2:
                    cv2.circle(display, (620, 20), 10, (0, 0, 255), -1)
            
            cv2.putText(display, status, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw crosshair for centering
            cv2.line(display, (320, 0), (320, 480), (100, 100, 100), 1)
            cv2.line(display, (0, 240), (640, 240), (100, 100, 100), 1)
            
            # Auto-save if recording
            current_time = datetime.now().timestamp()
            if recording and (current_time - last_save_time) >= AUTO_SAVE_INTERVAL:
                filename = save_image(frame, image_count, current_label)
                image_count += 1
                last_save_time = current_time
                print(f"Auto-saved: {filename}")
            
            cv2.imshow('Collect Training Data', display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                filename = save_image(frame, image_count, current_label)
                image_count += 1
                print(f"Saved: {filename}")
            elif key == ord('r'):
                recording = not recording
                last_save_time = current_time
                print(f"Recording: {'ON' if recording else 'OFF'}")
            elif key == ord('1'):
                current_label = "red"
                print("Label set: red")
            elif key == ord('2'):
                current_label = "green"
                print("Label set: green")
            elif key == ord('3'):
                current_label = "yellow"
                print("Label set: yellow")
            elif key == ord('0'):
                current_label = "negative"
                print("Label set: negative (no cans)")
            elif key == ord('m'):
                current_label = "mixed"
                print("Label set: mixed")
    
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print(f"\nDone! Collected {image_count} images in {OUTPUT_DIR}/")
        print(f"\nNext step: Upload {OUTPUT_DIR}/ to Roboflow for labeling")


def save_image(frame, count, label):
    """Save image with metadata in filename."""
    timestamp = datetime.now().strftime("%H%M%S")
    filename = f"img_{count:04d}_{label}_{timestamp}.jpg"
    filepath = os.path.join(OUTPUT_DIR, filename)
    cv2.imwrite(filepath, frame)
    return filename


if __name__ == "__main__":
    main()
