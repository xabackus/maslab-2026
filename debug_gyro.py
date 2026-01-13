"""
Debug gyro - read raw registers and figure out the scaling
"""
import time
from smbus2 import SMBus

bus = SMBus(1)
ADDR = 0x68

def read_reg(reg):
    return bus.read_byte_data(ADDR, reg)

def write_reg(reg, val):
    bus.write_byte_data(ADDR, reg, val)

def read_bytes(reg, n):
    return bus.read_i2c_block_data(ADDR, reg, n)

print("Chip ID:", hex(read_reg(0x00)))

# Soft reset
write_reg(0x7E, 0xB6)
time.sleep(0.05)

# Disable power save
write_reg(0x7C, 0x00)
time.sleep(0.001)

# Load config
write_reg(0x59, 0x00)
time.sleep(0.001)
write_reg(0x59, 0x01)
time.sleep(0.15)

# Check init status
status = read_reg(0x21)
print(f"Init status: {status} (should be 1)")

# Configure gyro: ODR=200Hz (0x09), BWP=normal (0x20) 
write_reg(0x42, 0x29)

# Gyro range: 0x00=2000, 0x01=1000, 0x02=500, 0x03=250, 0x04=125
write_reg(0x43, 0x00)  # 2000 deg/s range
SENSITIVITY = 16.384   # LSB per deg/s at 2000 range

# Enable gyro (bit 1 of PWR_CTRL)
write_reg(0x7D, 0x02)
time.sleep(0.05)

print(f"Gyro range register: {read_reg(0x43)}")
print(f"Using sensitivity: {SENSITIVITY} LSB per deg/s")
print()

# Calibrate
print("Calibrating (hold still)...")
bias = 0
for _ in range(100):
    data = read_bytes(0x12, 6)
    gz_raw = int.from_bytes(bytes(data[4:6]), 'little', signed=True)
    bias += gz_raw / SENSITIVITY
    time.sleep(0.005)
bias /= 100
print(f"Bias: {bias:.3f} deg/s")

print()
print("=" * 50)
print("SPIN THE ROBOT - watch the values")
print("Ctrl+C to stop")
print("=" * 50)
print()

angle = 0
last_t = time.monotonic()

try:
    while True:
        data = read_bytes(0x12, 6)
        gx_raw = int.from_bytes(bytes(data[0:2]), 'little', signed=True)
        gy_raw = int.from_bytes(bytes(data[2:4]), 'little', signed=True)
        gz_raw = int.from_bytes(bytes(data[4:6]), 'little', signed=True)
        
        gz = gz_raw / SENSITIVITY - bias
        
        now = time.monotonic()
        dt = now - last_t
        last_t = now
        
        angle += gz * dt
        
        print(f"raw_gz={gz_raw:6d}  gz={gz:8.2f} deg/s  angle={angle:8.1f} deg")
        time.sleep(0.05)
except KeyboardInterrupt:
    print("\nDone")

bus.close()
