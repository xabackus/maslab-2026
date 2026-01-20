"""
HSV Color Calibration Tool
Use trackbars to find the right HSV ranges for your colored cans.
Press 's' to save current values, 'q' to quit.
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import json

# Default HSV ranges (you'll tune these)
colors = {
    'red': {'low': [0, 100, 100], 'high': [10, 255, 255]},      # Red wraps around, need two ranges
    'red2': {'low': [170, 100, 100], 'high': [180, 255, 255]},  # Upper red range
    'green': {'low': [35, 100, 100], 'high': [85, 255, 255]},
    'yellow': {'low': [20, 100, 100], 'high': [35, 255, 255]},
}

current_color = 'red'

def nothing(x):
    pass

def main():
    global current_color
    
    # Initialize RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    
    # Create window with trackbars
    cv2.namedWindow('Calibration')
    cv2.namedWindow('Mask')
    
    # HSV trackbars
    cv2.createTrackbar('H Low', 'Calibration', 0, 180, nothing)
    cv2.createTrackbar('H High', 'Calibration', 180, 180, nothing)
    cv2.createTrackbar('S Low', 'Calibration', 100, 255, nothing)
    cv2.createTrackbar('S High', 'Calibration', 255, 255, nothing)
    cv2.createTrackbar('V Low', 'Calibration', 100, 255, nothing)
    cv2.createTrackbar('V High', 'Calibration', 255, 255, nothing)
    
    # Set initial values
    def set_trackbars(color_name):
        c = colors[color_name]
        cv2.setTrackbarPos('H Low', 'Calibration', c['low'][0])
        cv2.setTrackbarPos('H High', 'Calibration', c['high'][0])
        cv2.setTrackbarPos('S Low', 'Calibration', c['low'][1])
        cv2.setTrackbarPos('S High', 'Calibration', c['high'][1])
        cv2.setTrackbarPos('V Low', 'Calibration', c['low'][2])
        cv2.setTrackbarPos('V High', 'Calibration', c['high'][2])
    
    set_trackbars(current_color)
    
    print("HSV Color Calibration")
    print("=" * 40)
    print("Keys:")
    print("  r - Calibrate RED")
    print("  g - Calibrate GREEN")
    print("  y - Calibrate YELLOW")
    print("  s - Save all values to file")
    print("  q - Quit")
    print()
    print(f"Currently calibrating: {current_color.upper()}")
    
    try:
        while True:
            # Get frame
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            
            # Convert to numpy and HSV
            image = np.asanyarray(color_frame.get_data())
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # Get trackbar values
            h_low = cv2.getTrackbarPos('H Low', 'Calibration')
            h_high = cv2.getTrackbarPos('H High', 'Calibration')
            s_low = cv2.getTrackbarPos('S Low', 'Calibration')
            s_high = cv2.getTrackbarPos('S High', 'Calibration')
            v_low = cv2.getTrackbarPos('V Low', 'Calibration')
            v_high = cv2.getTrackbarPos('V High', 'Calibration')
            
            # Create mask
            lower = np.array([h_low, s_low, v_low])
            upper = np.array([h_high, s_high, v_high])
            mask = cv2.inRange(hsv, lower, upper)
            
            # For red, combine both ranges
            if current_color == 'red':
                lower2 = np.array([170, s_low, v_low])
                upper2 = np.array([180, s_high, v_high])
                mask2 = cv2.inRange(hsv, lower2, upper2)
                mask = cv2.bitwise_or(mask, mask2)
            
            # Apply mask to image
            result = cv2.bitwise_and(image, image, mask=mask)
            
            # Find contours and draw them
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            display = image.copy()
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 500:  # Filter small noise
                    cv2.drawContours(display, [contour], -1, (0, 255, 0), 2)
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(display, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    cv2.putText(display, f"Area: {area:.0f}", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Add current color label
            cv2.putText(display, f"Calibrating: {current_color.upper()}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(display, f"H:{h_low}-{h_high} S:{s_low}-{s_high} V:{v_low}-{v_high}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Show windows
            cv2.imshow('Calibration', display)
            cv2.imshow('Mask', mask)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('r'):
                # Save current values before switching
                colors[current_color]['low'] = [h_low, s_low, v_low]
                colors[current_color]['high'] = [h_high, s_high, v_high]
                current_color = 'red'
                set_trackbars('red')
                print(f"Switched to: RED")
            elif key == ord('g'):
                colors[current_color]['low'] = [h_low, s_low, v_low]
                colors[current_color]['high'] = [h_high, s_high, v_high]
                current_color = 'green'
                set_trackbars('green')
                print(f"Switched to: GREEN")
            elif key == ord('y'):
                colors[current_color]['low'] = [h_low, s_low, v_low]
                colors[current_color]['high'] = [h_high, s_high, v_high]
                current_color = 'yellow'
                set_trackbars('yellow')
                print(f"Switched to: YELLOW")
            elif key == ord('s'):
                # Save current values
                colors[current_color]['low'] = [h_low, s_low, v_low]
                colors[current_color]['high'] = [h_high, s_high, v_high]
                
                # Write to file
                with open('color_calibration.json', 'w') as f:
                    json.dump(colors, f, indent=2)
                print("\nSaved to color_calibration.json:")
                print(json.dumps(colors, indent=2))
                
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
