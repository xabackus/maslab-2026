"""
Find which I2C bus the BMI270 is on
"""

import os

# List available I2C buses
print("Available I2C buses:")
for f in sorted(os.listdir("/dev")):
    if f.startswith("i2c-"):
        print(f"  /dev/{f}")

print()

# Try to find BMI270 on each bus
from smbus2 import SMBus

BMI270_CHIP_ID = 0x24
ADDRESS = 0x68

for bus_num in range(10):
    try:
        with SMBus(bus_num) as bus:
            try:
                chip_id = bus.read_byte_data(ADDRESS, 0x00)
                if chip_id == BMI270_CHIP_ID:
                    print(f">>> BMI270 FOUND on bus {bus_num} at address 0x{ADDRESS:02X} <<<")
                else:
                    print(f"Bus {bus_num}: Device at 0x{ADDRESS:02X} but chip ID is 0x{chip_id:02X} (not BMI270)")
            except:
                pass  # No device at this address
    except FileNotFoundError:
        pass  # Bus doesn't exist
    except Exception as e:
        print(f"Bus {bus_num}: Error - {e}")

print()
print("Use the bus number shown above in the bmi270 library:")
print("  imu = BMI270(bus=<NUMBER>)")
