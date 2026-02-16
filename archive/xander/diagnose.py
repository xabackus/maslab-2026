"""
Motor & IMU Diagnostic Script
=============================
Run this to figure out why motors aren't spinning.
"""

import time
from raven import Raven

print("=" * 50)
print("  Motor & IMU Diagnostic")
print("=" * 50)
print()

# Initialize Raven
print("Initializing Raven...")
raven = Raven()
print("Raven initialized!\n")

# =============================================================================
# TEST 1: Check battery
# =============================================================================
print("-" * 50)
print("TEST 1: Battery Check")
print("-" * 50)
print()
print("Motors ONLY work on battery power, not USB-C!")
print("Is your robot powered by the battery? (y/n): ", end="")
battery = input().strip().lower()
if battery != 'y':
    print("\n*** Connect the battery and try again! ***")
    print("Motors cannot run on USB-C power alone.")
    exit()
print()

# =============================================================================
# TEST 2: Test each motor channel
# =============================================================================
print("-" * 50)
print("TEST 2: Motor Channel Test")
print("-" * 50)
print()
print("We'll test each motor channel one at a time.")
print("Watch your robot and note which motors spin.\n")

channels = [
    (Raven.MotorChannel.CH1, "CH1"),
    (Raven.MotorChannel.CH2, "CH2"),
    (Raven.MotorChannel.CH3, "CH3"),
    (Raven.MotorChannel.CH4, "CH4"),
    (Raven.MotorChannel.CH5, "CH5"),
]

for channel, name in channels:
    print(f"Testing {name}...", end=" ", flush=True)
    
    # Setup motor
    raven.set_motor_mode(channel, Raven.MotorMode.DIRECT)
    raven.set_motor_torque_factor(channel, 100)
    
    # Spin forward
    raven.set_motor_speed_factor(channel, 30, reverse=False)
    time.sleep(0.5)
    
    # Stop
    raven.set_motor_speed_factor(channel, 0, reverse=False)
    time.sleep(0.3)
    
    print("Did a motor spin? (y/n): ", end="")
    response = input().strip().lower()
    
    if response == 'y':
        print(f"  --> {name} is WORKING\n")
    else:
        print(f"  --> {name} not responding\n")

print()

# =============================================================================
# TEST 3: Identify left and right motors
# =============================================================================
print("-" * 50)
print("TEST 3: Identify Left/Right Motors")
print("-" * 50)
print()
print("Which channel is your LEFT motor? (1-5, or 'skip'): ", end="")
left_input = input().strip()

print("Which channel is your RIGHT motor? (1-5, or 'skip'): ", end="")
right_input = input().strip()

if left_input.isdigit() and right_input.isdigit():
    left_ch = channels[int(left_input) - 1][0]
    right_ch = channels[int(right_input) - 1][0]
    
    print(f"\nTesting turn with LEFT=CH{left_input}, RIGHT=CH{right_input}...")
    print("Robot should spin in place for 2 seconds.\n")
    
    # Setup both motors
    for ch in [left_ch, right_ch]:
        raven.set_motor_mode(ch, Raven.MotorMode.DIRECT)
        raven.set_motor_torque_factor(ch, 100)
    
    # Spin in opposite directions (turning in place)
    raven.set_motor_speed_factor(left_ch, 30, reverse=False)
    raven.set_motor_speed_factor(right_ch, 30, reverse=True)
    
    time.sleep(2)
    
    # Stop
    raven.set_motor_speed_factor(left_ch, 0, reverse=False)
    raven.set_motor_speed_factor(right_ch, 0, reverse=False)
    
    print("Did the robot turn? (y/n): ", end="")
    if input().strip().lower() == 'y':
        print("\n*** SUCCESS! ***")
        print(f"\nUpdate simple_turn.py with:")
        print(f"  LEFT_MOTOR = Raven.MotorChannel.CH{left_input}")
        print(f"  RIGHT_MOTOR = Raven.MotorChannel.CH{right_input}")
    else:
        print("\nHmm, still not working. Check motor wiring.")

print()

# =============================================================================
# TEST 4: IMU Test
# =============================================================================
print("-" * 50)
print("TEST 4: IMU (BMI270) Test")
print("-" * 50)
print()

try:
    import board
    import busio
    
    print("Initializing I2C...")
    i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)
    while not i2c.try_lock():
        pass
    
    # Scan for devices
    devices = i2c.scan()
    i2c.unlock()
    
    print(f"I2C devices found: {[hex(d) for d in devices]}")
    
    if 0x68 in devices:
        print("BMI270 found at 0x68 ✓")
    elif 0x69 in devices:
        print("BMI270 found at 0x69 (alternate address)")
        print("Update BMI270_ADDRESS = 0x69 in the turn script")
    else:
        print("BMI270 NOT FOUND!")
        print("Check that the IMU is connected to the I2C1 port")
        
except Exception as e:
    print(f"IMU test failed: {e}")

print()
print("=" * 50)
print("  Diagnostic Complete")
print("=" * 50)
