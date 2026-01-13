"""
Test BMI270 using the bmi270 library (handles config loading properly)
"""

import time
from bmi270.BMI270 import BMI270

print("Initializing BMI270 with proper config loading...")

# Initialize with I2C address
imu = BMI270(i2c_addr=0x68)

# Load the config file (required for BMI270 to work!)
print("Loading config file...")
imu.load_config_file()

# Enable gyroscope
print("Enabling gyroscope...")
imu.enable_gyr()

# Set gyro range and output data rate
imu.set_gyr_range(1000)  # +/- 1000 deg/s
imu.set_gyr_odr(200)     # 200 Hz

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
        # Read gyroscope data - returns numpy array [gx, gy, gz]
        gyro = imu.get_gyr_data()
        gx, gy, gz = gyro[0], gyro[1], gyro[2]
        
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
