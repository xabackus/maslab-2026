"""
Gyro Calibration - Find the correct scaling factor
===================================================
Rotate the robot exactly 360 degrees by hand and see what the gyro measures.
"""

import time
from bmi270.BMI270 import BMI270

print("Initializing BMI270...")
imu = BMI270(i2c_addr=0x68)
imu.load_config_file()
imu.enable_gyr()
imu.set_gyr_range(1000)
imu.set_gyr_odr(200)

# Calibrate bias
print("Calibrating bias (hold still)...")
time.sleep(0.2)
total = 0
for _ in range(100):
    gyro = imu.get_gyr_data()
    total += gyro[2]
    time.sleep(0.005)
bias = total / 100
print(f"Bias: {bias:.3f}")

print()
print("=" * 50)
print("ROTATE THE ROBOT EXACTLY 360 DEGREES BY HAND")
print("Press ENTER to start, then rotate, then press ENTER when done")
print("=" * 50)

input("\nPress ENTER to start measuring...")

angle = 0.0
last_time = time.monotonic()

print("Rotating... press ENTER when you've completed 360 degrees")
print()

# Non-blocking input check
import sys
import select

while True:
    # Check for Enter key (non-blocking)
    if select.select([sys.stdin], [], [], 0)[0]:
        sys.stdin.readline()
        break
    
    gyro = imu.get_gyr_data()
    gz = gyro[2] - bias
    
    now = time.monotonic()
    dt = now - last_time
    last_time = now
    
    angle += gz * dt
    
    print(f"\rIntegrated angle: {angle:8.1f}°  (raw gz: {gz:7.2f})", end="", flush=True)
    time.sleep(0.005)

print()
print()
print("=" * 50)
print(f"You rotated 360° by hand")
print(f"Gyro measured: {angle:.1f}°")
print()
if abs(angle) > 10:
    scale_factor = 360.0 / abs(angle)
    print(f"SCALE FACTOR NEEDED: {scale_factor:.2f}")
    print()
    print(f"Multiply gyro readings by {scale_factor:.2f} to get correct angle")
else:
    print("Angle too small - try rotating more or check gyro")
print("=" * 50)
