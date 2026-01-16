"""
RealSense D435i Viewer
Press 'q' to quit, 's' to save a snapshot
"""

import pyrealsense2 as rs
import numpy as np
import cv2

# Create pipeline
pipeline = rs.pipeline()
config = rs.config()

# Enable streams (lower res for better performance over remote desktop)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

# Start
print("Starting camera...")
pipeline.start(config)
print("Press 'q' to quit, 's' to save snapshot")

snapshot_count = 0

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        
        if not color_frame or not depth_frame:
            continue
        
        # Convert to numpy
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        
        # Colorize depth for display
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03), 
            cv2.COLORMAP_JET
        )
        
        # Stack side by side
        combined = np.hstack((color_image, depth_colormap))
        
        # Show
        cv2.imshow('RealSense (Color | Depth) - Press q to quit', combined)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f'snapshot_{snapshot_count}_color.png', color_image)
            cv2.imwrite(f'snapshot_{snapshot_count}_depth.png', depth_colormap)
            print(f"Saved snapshot_{snapshot_count}")
            snapshot_count += 1

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Done!")
