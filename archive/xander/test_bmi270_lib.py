"""
Test BMI270 - with retry on init failure
"""
import time
from smbus2 import SMBus

# First, do a manual reset
print("Resetting BMI270...")
bus = SMBus(1)
bus.write_byte_data(0x68, 0x7E, 0xB6)  # Soft reset
time.sleep(0.1)
bus.write_byte_data(0x68, 0x7C, 0x00)  # Disable power save
time.sleep(0.01)
bus.close()

print("Loading library...")
from bmi270.BMI270 import BMI270

imu = BMI270(i2c_addr=0x68)
imu.load_config_file()

# Check init status
status_byte = imu.read_register(0x21)
print(f"Init status: {status_byte} (should be 1)")

if status_byte != 1:
    print("INIT FAILED - trying again...")
    bus = SMBus(1)
    bus.write_byte_data(0x68, 0x7E, 0xB6)
    time.sleep(0.1)
    bus.write_byte_data(0x68, 0x7C, 0x00)
    time.sleep(0.01)
    bus.close()
    
    imu = BMI270(i2c_addr=0x68)
    imu.load_config_file()
    status_byte = imu.read_register(0x21)
    print(f"Init status after retry: {status_byte}")

imu.enable_gyr()
# Skip the range/odr calls that cause errors - use defaults

print()
print("SPIN THE ROBOT - watch GZ")
print("Ctrl+C to stop")
print()

try:
    while True:
        gyro = imu.get_gyr_data()
        print(f"GX={gyro[0]:8.2f}  GY={gyro[1]:8.2f}  GZ={gyro[2]:8.2f}")
        time.sleep(0.1)
except KeyboardInterrupt:
    print("\nDone")
