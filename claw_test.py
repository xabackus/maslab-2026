#!/usr/bin/env python3
"""
Find exact claw open/close positions by testing small increments.
Moves servo in small steps to find minimum positions where claw actually opens/closes.
"""
import time
from raven import Raven

SERVO_CHANNEL = Raven.ServoChannel.CH4
STEP_SIZE = 5  # Test every 5 degrees
DELAY = 0.3    # Wait time between positions

def test_range(start, end, step, direction_name):
    """Test positions from start to end, return first position that works."""
    print(f"\n=== Testing {direction_name} positions from {start} to {end} ===")
    print("Initializing Raven...")
    try:
        raven = Raven()
        print(f"✓ Raven initialized successfully")
        print(f"✓ Servo channel: {SERVO_CHANNEL}")
    except Exception as e:
        print(f"✗ ERROR initializing Raven: {e}")
        return None
    
    print("Watch the claw and press ENTER when it's fully open/closed")
    print("Press 's' to skip this position, 'q' to quit\n")
    
    positions = range(start, end + step, step) if start < end else range(start, end - step, -step)
    
    for pos in positions:
        print(f"Setting to {pos} degrees...", end=" ", flush=True)
        try:
            raven.set_servo_position(SERVO_CHANNEL, pos)
            print(f"[Command sent]", end=" ")
        except Exception as e:
            print(f"[ERROR: {e}]", end=" ")
        time.sleep(DELAY)
        
        response = input("Did it work? (Enter=yes, s=skip, q=quit): ").strip().lower()
        
        if response == 'q':
            return None
        elif response == 's':
            continue
        elif response == '' or response == 'y':
            print(f"✓ Found {direction_name} position: {pos}")
            return pos
    
    return None

def find_minimum_positions():
    """Find minimum open and close positions."""
    print("=" * 60)
    print("CLAW POSITION FINDER")
    print("=" * 60)
    print("\nThis script will help you find the exact positions where:")
    print("  - Claw is FULLY OPEN (not over-extended)")
    print("  - Claw is FULLY CLOSED (grips cans tightly)")
    print("\nWe'll test positions in small increments.")
    
    # Test negative range (typically open)
    open_pos = test_range(-90, -30, STEP_SIZE, "OPEN")
    if open_pos is None:
        print("Open position test cancelled")
        return
    
    # Test positive range (typically close)
    close_pos = test_range(30, 90, STEP_SIZE, "CLOSE")
    if close_pos is None:
        print("Close position test cancelled")
        return
    
    print("\n" + "=" * 60)
    print("RESULTS:")
    print("=" * 60)
    print(f"OPEN_POSITION = {open_pos}")
    print(f"CLOSE_POSITION = {close_pos}")
    print("\nAdd these to vision/log.txt:")
    print(f"CLAW_OPEN_POSITION = {open_pos}")
    print(f"CLAW_CLOSE_POSITION = {close_pos}")
    print("=" * 60)

def test_specific_positions():
    """Test specific positions quickly."""
    print("\n=== Quick Test: Common Positions ===")
    print("Initializing Raven...")
    try:
        raven = Raven()
        print(f"✓ Raven initialized, channel: {SERVO_CHANNEL}")
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return
    
    positions = [-90, -80, -70, -60, -50, -40, -30, 0, 30, 40, 50, 60, 70, 80, 90]
    print("Testing positions: -90 to 90")
    print("Watch the claw and note which positions work\n")
    
    for pos in positions:
        print(f"Position {pos:3d}: ", end="", flush=True)
        try:
            raven.set_servo_position(SERVO_CHANNEL, pos)
            print("[sent] ", end="", flush=True)
        except Exception as e:
            print(f"[ERROR: {e}] ", end="", flush=True)
        time.sleep(DELAY)
        response = input("Press Enter to continue, 'm' to mark this position: ").strip().lower()
        if response == 'm':
            print(f"  → Marked position {pos}")

def fine_tune_position(base_pos, direction):
    """Fine-tune around a base position in 1-degree steps."""
    print(f"\n=== Fine-tuning {direction} position around {base_pos} ===")
    print("Initializing Raven...")
    try:
        raven = Raven()
        print(f"✓ Raven initialized, channel: {SERVO_CHANNEL}")
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return base_pos
    
    print("Testing ±10 degrees in 1-degree steps")
    print("Press ENTER when position is perfect\n")
    
    # Test range around base position
    for offset in range(-10, 11, 1):
        pos = base_pos + offset
        print(f"Position {pos:3d}: ", end="", flush=True)
        try:
            raven.set_servo_position(SERVO_CHANNEL, pos)
            print("[sent] ", end="", flush=True)
        except Exception as e:
            print(f"[ERROR: {e}] ", end="", flush=True)
        time.sleep(0.2)
        response = input("(Enter=continue, 'p'=perfect, 'q'=quit): ").strip().lower()
        if response == 'p':
            print(f"✓ Perfect {direction} position: {pos}")
            return pos
        elif response == 'q':
            return base_pos
    
    return base_pos

def hardware_test():
    """Simple hardware test - verify servo responds."""
    print("\n=== HARDWARE TEST ===")
    print("Testing if servo responds to commands...")
    
    try:
        print("1. Creating Raven object...")
        raven = Raven()
        print("   ✓ Raven created")
        
        print(f"2. Servo channel: {SERVO_CHANNEL}")
        print(f"   Channel type: {type(SERVO_CHANNEL)}")
        
        print("3. Testing position 0 (middle)...")
        raven.set_servo_position(SERVO_CHANNEL, 0)
        print("   ✓ Command sent")
        time.sleep(0.5)
        
        print("4. Testing position -45...")
        raven.set_servo_position(SERVO_CHANNEL, -45)
        print("   ✓ Command sent")
        time.sleep(0.5)
        
        print("5. Testing position 45...")
        raven.set_servo_position(SERVO_CHANNEL, 45)
        print("   ✓ Command sent")
        time.sleep(0.5)
        
        print("\nDid the servo move? If not:")
        print("  - Check servo wiring (power, ground, signal)")
        print("  - Check servo channel (try CH1, CH2, CH3, CH4)")
        print("  - Check if servo is powered")
        print("  - Try xander's claw.py to verify hardware works")
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("\nChoose test mode:")
    print("  0. Hardware test (verify servo responds)")
    print("  1. Find minimum positions (step through range)")
    print("  2. Quick test (common positions)")
    print("  3. Fine-tune existing position")
    print("  4. Test open/close cycle")
    
    choice = input("\nChoice (0-4): ").strip()
    
    if choice == '0':
        hardware_test()
    elif choice == '1':
        find_minimum_positions()
    elif choice == '2':
        test_specific_positions()
    elif choice == '3':
        base = int(input("Base position to fine-tune: "))
        direction = input("Direction (open/close): ").strip().lower()
        result = fine_tune_position(base, direction)
        print(f"\nFinal position: {result}")
    elif choice == '4':
        print("Initializing Raven...")
        try:
            raven = Raven()
            print(f"✓ Raven initialized, channel: {SERVO_CHANNEL}")
        except Exception as e:
            print(f"✗ ERROR: {e}")
            print("Cannot continue without Raven initialization")
        else:
            open_pos = int(input("Open position: ") or "-80")
            close_pos = int(input("Close position: ") or "80")
            print(f"\nTesting open/close cycle: {open_pos} ↔ {close_pos}")
            for i in range(5):
                print(f"\nCycle {i+1}/5:")
                print(f"  Opening to {open_pos}...", end=" ", flush=True)
                try:
                    raven.set_servo_position(SERVO_CHANNEL, open_pos)
                    print("[sent]")
                except Exception as e:
                    print(f"[ERROR: {e}]")
                time.sleep(0.5)
                input("  Press Enter to close...")
                print(f"  Closing to {close_pos}...", end=" ", flush=True)
                try:
                    raven.set_servo_position(SERVO_CHANNEL, close_pos)
                    print("[sent]")
                except Exception as e:
                    print(f"[ERROR: {e}]")
                time.sleep(0.5)
                input("  Press Enter for next cycle...")
            print("\nDone!")
    else:
        print("Invalid choice")

