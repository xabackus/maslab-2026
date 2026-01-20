"""
Gyro Axis Finder
================
Rotate your robot by hand and see which axis responds.
"""

import time
import board
import busio

# Initialize I2C
i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)
while not i2c.try_lock():
    pass
i2c.unlock()

ADDRESS = 0x68
SENSITIVITY = 32.768  # for ±1000°/s range

def write_reg(reg, val):
    i2c.writeto(ADDRESS, bytes([reg, val]))

def read_reg(reg):
    result = bytearray(1)
    i2c.writeto_then_readfrom(ADDRESS, bytes([reg]), result)
    return result[0]

def read_bytes(reg, n):
    result = bytearray(n)
    i2c.writeto_then_readfrom(ADDRESS, bytes([reg]), result)
    return result

# Initialize BMI270
print("Initializing BMI270...")
chip_id = read_reg(0x00)
print(f"Chip ID: 0x{chip_id:02X} (should be 0x24)")

write_reg(0x7E, 0xB6)  # Soft reset
time.sleep(0.05)
write_reg(0x7C, 0x00)  # Disable power save
time.sleep(0.001)
write_reg(0x59, 0x00)  # Prepare config
time.sleep(0.001)
write_reg(0x59, 0x01)  # Start init
time.sleep(0.15)
write_reg(0x42, 0x29)  # Gyro: 200Hz
write_reg(0x43, 0x01)  # Gyro: +/-1000 deg/s
write_reg(0x7D, 0x02)  # Enable gyro
time.sleep(0.05)

print("BMI270 initialized!\n")

print("=" * 50)
print("ROTATE YOUR ROBOT BY HAND (like it is turning)")
print("Watch which axis shows large values!")
print("Press Ctrl+C to stop")
print("=" * 50)
print()
print(f"{'GX':>10} {'GY':>10} {'GZ':>10}  (deg/s)")
print("-" * 35)

try:
    while True:
        # Read all 6 gyro bytes starting at 0x12
        data = read_bytes(0x12, 6)
        
        gx_raw = int.from_bytes(data[0:2], 'little', signed=True)
        gy_raw = int.from_bytes(data[2:4], 'little', signed=True)
        gz_raw = int.from_bytes(data[4:6], 'little', signed=True)
        
        gx = gx_raw / SENSITIVITY
        gy = gy_raw / SENSITIVITY
        gz = gz_raw / SENSITIVITY
        
        # Highlight the largest value
        vals = [abs(gx), abs(gy), abs(gz)]
        max_idx = vals.index(max(vals))
        
        gx_str = f"{gx:>10.1f}"
        gy_str = f"{gy:>10.1f}"
        gz_str = f"{gz:>10.1f}"
        
        # Add marker to largest
        if max(vals) > 5:  # Only highlight if significant rotation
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
    print("  - If GX: Your yaw axis is X")
    print("  - If GY: Your yaw axis is Y") 
    print("  - If GZ: Your yaw axis is Z (current default)")
