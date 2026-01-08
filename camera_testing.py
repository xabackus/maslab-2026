import cv2
import numpy as np

def main(): 
    # cap = cv2.VideoCapture(0) 
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION) # testing on the mac to choose the right camera 
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Camera opened successfully!")
    print("Click on the 'Frame' window and press 'q' to quit")
    
    first_frame = True
    
    while True: 
        ret, frame = cap.read() 

        if not ret: 
            print("Failed to read frame, breaking")
            break 

        
        # Convert BGR frame to HSV color space
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Quick check: Print center pixel HSV value (only first time)
        if first_frame:
            height, width = frame.shape[:2]
            center_y, center_x = height // 2, width // 2
            print(f"HSV conversion working! Center pixel HSV: {hsv_frame[center_y, center_x]}")
            first_frame = False
        
        # Display the frame
        cv2.imshow("Frame", frame)  

        # q to turn off the frame 
        key = cv2.waitKey(1)
        if key == ord('q'):
            print("'q' pressed, exiting")
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Camera released, windows closed") 



if __name__ == "__main__":
    main() 
