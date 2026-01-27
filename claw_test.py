#!/usr/bin/env python3
"""
Test claw pattern to see what's different.
"""
import time
from raven import Raven


SERVO_CHANNEL = Raven.ServoChannel.CH4
OPEN_POSITION = -90
CLOSE_POSITION = 90

_raven = None

def _init():
    global _raven
    if _raven is not None:
        return
    _raven = Raven()
    open_claw()  # Start open
    print("Claw ready!")

def set_position(degrees):
    """Set claw to specific position (-90 to 90)."""
    _init()
    degrees = max(-90, min(90, degrees))
    print(f"Setting position to {degrees}...")
    _raven.set_servo_position(SERVO_CHANNEL, degrees)
    time.sleep(0.5)  # Add delay to see if it helps

def open_claw():
    """Fully open the claw."""
    _init()
    print(f"OPEN: Setting to {OPEN_POSITION}")
    _raven.set_servo_position(SERVO_CHANNEL, OPEN_POSITION)
    time.sleep(0.5)

def close_claw():
    """Fully close the claw."""
    _init()
    print(f"CLOSE: Setting to {CLOSE_POSITION}")
    _raven.set_servo_position(SERVO_CHANNEL, CLOSE_POSITION)
    time.sleep(0.5)

if __name__ == "__main__":
    print("=" * 60)
    print("TESTING XANDER'S EXACT PATTERN")
    print("=" * 60)
    print("\nThis uses xander's exact code structure.")
    print("Watch the servo carefully.\n")
    
    print("1. Initializing...")
    _init()
    
    print("\n2. Testing OPEN (-90)...")
    open_claw()
    response = input("   Did servo move? (y/n): ").strip().lower()
    if response == 'y':
        print("   ✓ OPEN works!")
    else:
        print("   ✗ OPEN didn't work")
    
    print("\n3. Testing CLOSE (90)...")
    close_claw()
    response = input("   Did servo move? (y/n): ").strip().lower()
    if response == 'y':
        print("   ✓ CLOSE works!")
    else:
        print("   ✗ CLOSE didn't work")
    
    print("\n4. Testing different positions...")
    test_positions = [-90, -45, 0, 45, 90]
    for pos in test_positions:
        print(f"   Testing {pos}...", end=" ", flush=True)
        set_position(pos)
        response = input("Move? (y/n/q): ").strip().lower()
        if response == 'q':
            break
        elif response == 'y':
            print(f"      ✓ Position {pos} works!")
    
    print("\n" + "=" * 60)
    print("If nothing worked, try:")
    print("  1. Check servo power (red wire)")
    print("  2. Check servo ground (black/brown wire)")
    print("  3. Check signal wire connection")
    print("  4. Try a different servo")
    print("  5. Check if servo needs external power supply")
    print("=" * 60)

