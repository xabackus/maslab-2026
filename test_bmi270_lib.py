"""
Test BMI270 using the bmi270 library (handles config loading properly)
"""

import time

# The bmi270 library uses smbus2, which needs the I2C bus number
# On Raspberry Pi 5, I2C1 is bus 1
from bmi270 import BMI270

print("Initializing BMI270 with proper config loading...")
print("(This library loads the required 8KB config file)")
print()

# Initialize - bus 1 is I2C1, address 0x68 is default
imu = BMI270(bus=1, address=0x68)

print("BMI270 initialized successfully!\n")

print("=" * 50)
print("ROTATE YOUR ROBOT BY HAND")
print("Watch which axis shows large values!")
print("Press Ctrl+C to stop")
print("=" * 50)
print()
print(f"{'GX':>10} {'GY':>10} {'GZ':>10}  (deg/s)")
print("-" * 35)

try:
    while True:
        # Read gyroscope data
        gx, gy, gz = imu.read_gyro()
        
        # Highlight the largest value
        vals = [abs(gx), abs(gy), abs(gz)]
        max_idx = vals.index(max(vals))
        
        gx_str = f"{gx:>10.1f}"
        gy_str = f"{gy:>10.1f}"
        gz_str = f"{gz:>10.1f}"
        
        # Add marker to largest
        if max(vals) > 5:
            if max_idx == 0:
                gx_str = f"{gx:>8.1f} <-"
            elif max_idx == 1:
                gy_str = f"{gy:>8.1f} <-"
            else:
                gz_str = f"{gz:>8.1f} <-"
        
        print(f"{gx_str} {gy_str} {gz_str}")
        time.sleep(0.1)
        
except KeyboardInterrupt:
    print("\n\nDone!")
    print("\nWhich axis showed the biggest change when you rotated?")
    print("Tell me: GX, GY, or GZ")
