"""
Debug gyro scaling using the bmi270 library
"""
import time
from bmi270.BMI270 import BMI270

print("Initializing BMI270...")
imu = BMI270(i2c_addr=0x68)
imu.load_config_file()
imu.enable_gyr()
imu.set_gyr_range('GYR_RANGE_2000')
imu.set_gyr_odr('GYR_ODR_200')

# Also check raw data function
print("\nTesting both get_gyr_data and get_raw_gyr_data...")
print()

# Calibrate
print("Calibrating (hold still for 1 sec)...")
time.sleep(0.3)
bias_scaled = 0
bias_raw = 0
for _ in range(100):
    scaled = imu.get_gyr_data()
    raw = imu.get_raw_gyr_data()
    bias_scaled += scaled[2]
    bias_raw += raw[2]
    time.sleep(0.005)
bias_scaled /= 100
bias_raw /= 100
print(f"Scaled bias: {bias_scaled:.4f}")
print(f"Raw bias: {bias_raw:.1f}")

print()
print("=" * 60)
print("SPIN THE ROBOT BY HAND - watch the numbers")
print("Ctrl+C to stop")
print("=" * 60)
print()
print(f"{'Scaled GZ':>12} {'Raw GZ':>12} {'Angle (scaled)':>15} {'Angle (raw/16.4)':>18}")
print("-" * 60)

angle_scaled = 0
angle_raw = 0
last_t = time.monotonic()

# Raw sensitivity for 2000 deg/s range is 16.384 LSB per deg/s
RAW_SENSITIVITY = 16.384

try:
    while True:
        scaled = imu.get_gyr_data()
        raw = imu.get_raw_gyr_data()
        
        gz_scaled = scaled[2] - bias_scaled
        gz_raw = (raw[2] - bias_raw) / RAW_SENSITIVITY
        
        now = time.monotonic()
        dt = now - last_t
        last_t = now
        
        angle_scaled += gz_scaled * dt
        angle_raw += gz_raw * dt
        
        print(f"{gz_scaled:>12.3f} {raw[2]:>12.0f} {angle_scaled:>15.1f} {angle_raw:>18.1f}")
        time.sleep(0.05)
        
except KeyboardInterrupt:
    print()
    print()
    print("=" * 60)
    print(f"Angle from scaled data: {angle_scaled:.1f} deg")
    print(f"Angle from raw data:    {angle_raw:.1f} deg")
    if abs(angle_raw) > 10:
        ratio = angle_raw / angle_scaled if abs(angle_scaled) > 0.1 else 0
        print(f"Ratio (raw/scaled):     {ratio:.2f}")
    print("=" * 60)
