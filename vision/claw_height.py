"""
Elevator + Claw Test Script

Controls:
    [F] - Move elevator FORWARD (up)
    [B] - Move elevator BACKWARD (down)
    [D] - STOP elevator movement (while moving)

    [O] - Open claw
    [C] - Close claw

    [H] - Set HOME (current position = bottom)
    [1] - CALIBRATE (go bottom first, then up to top)

    [Q] - Quit
"""

import time
import board
import sys
import select
import tty
import termios
from adafruit_motor import stepper
from adafruit_motorkit import MotorKit
from raven import Raven
from claw import Claw

# --- CONFIGURATION ---
POWER_SUPPLY_PORT = Raven.MotorChannel.CH5
USE_STEPPER_2 = False
STEP_DELAY = 0.002

# --- CALIBRATION ---
TOTAL_TRAVEL_CM = 7.6          # Measured full travel distance
STEPS_PER_CM = None            # SET THIS AFTER CALIBRATION (e.g., 250)

# --- SAFETY ---
MIN_MARGIN_CM = 0.5            # Stop this far from bottom

# --- KEYBOARD INPUT HELPER ---
def get_key_non_blocking():
    """Checks if a key is pressed without stopping the code."""
    if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
        return sys.stdin.read(1)
    return None

def main():
    # 1. SETUP HARDWARE
    print("Initializing...")
    try:
        raven_board = Raven()
        kit = MotorKit(i2c=board.I2C())
        claw = Claw()

        # Power ON
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DIRECT)
        raven_board.set_motor_torque_factor(POWER_SUPPLY_PORT, 100)
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 100)
        time.sleep(1.0)

        active_stepper = kit.stepper2 if USE_STEPPER_2 else kit.stepper1

    except Exception as e:
        print(f"Error: {e}")
        return

    # 2. SETUP TERMINAL
    old_settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())

    # 3. POSITION TRACKING
    calibrated = STEPS_PER_CM is not None
    min_steps = int(MIN_MARGIN_CM * STEPS_PER_CM) if calibrated else 0
    max_steps = int(TOTAL_TRAVEL_CM * STEPS_PER_CM) if calibrated else 0
    # Start at MAX position - user can go down to find bottom, then press 'h'
    current_position = max_steps

    print("\n--- ELEVATOR + CLAW TEST ---")
    print("ELEVATOR: 'f'=up, 'b'=down, 'd'=STOP")
    print("          'h'=set HOME, '1'=CALIBRATE")
    print("PRESETS:  '2'=down 2cm, '3'=down 3cm, '7'=down 7cm (full)")
    print("CLAW:     'o'=open, 'c'=close")
    print("          'q'=quit")

    if calibrated:
        print(f"\nCALIBRATED: {STEPS_PER_CM} steps/cm")
        print(f"SAFETY: Stops {MIN_MARGIN_CM}cm from bottom ({min_steps} steps)")
        print(f"Position: {current_position} (assumed at top)")
        print(f">>> Go down to bottom, then press 'h' to set HOME")
    else:
        print(f"\n*** NOT CALIBRATED ***")
        print(f"1. Move to BOTTOM manually")
        print(f"2. Press '1' to start calibration")
        print(f"3. Press 'f' to go to TOP")
        print(f"4. Press 'd' - will show STEPS_PER_CM")

    try:
        while True:
            char = sys.stdin.read(1)

            if char == 'q':
                break

            # --- CLAW ---
            elif char == 'o':
                print("\n>>> OPENING CLAW...")
                claw.open()
                print(">>> CLAW OPEN")

            elif char == 'c':
                print("\n>>> CLOSING CLAW...")
                claw.close()
                print(">>> CLAW CLOSED")

            # --- HOME ---
            elif char == 'h':
                current_position = min_steps if calibrated else 0
                print(f"\n>>> HOME SET (position = {current_position} steps)")

            # --- CALIBRATE ---
            elif char == '1':
                print("\n" + "="*40)
                print("CALIBRATION: Make sure at BOTTOM!")
                print(f"Press 'f' to go to TOP ({TOTAL_TRAVEL_CM}cm)")
                print("Press 'd' when at top")
                print("="*40)
                current_position = 0

            # --- PRESET DISTANCES (down by X cm) ---
            preset_cm = None
            if char == '2':
                preset_cm = 2
            elif char == '3':
                preset_cm = 3
            elif char == '7':
                preset_cm = 7

            if preset_cm and calibrated:
                target_steps = int(preset_cm * STEPS_PER_CM)
                print(f"\n>>> MOVING DOWN {preset_cm}cm ({target_steps} steps)...")

                steps_taken = 0
                hit_limit = False

                while steps_taken < target_steps:
                    # Safety check
                    if current_position <= min_steps:
                        print(f"\n>>> SAFETY LIMIT! Stopped at {MIN_MARGIN_CM}cm from bottom")
                        hit_limit = True
                        break

                    active_stepper.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
                    time.sleep(STEP_DELAY)
                    steps_taken += 1
                    current_position -= 1

                active_stepper.release()
                actual_cm = steps_taken / STEPS_PER_CM
                print(f">>> Done: {steps_taken} steps ({actual_cm:.2f}cm)")
                print(f"Position: {current_position} steps")
                if hit_limit:
                    print("(Hit safety limit)")

            elif preset_cm and not calibrated:
                print("\n>>> Need to calibrate first! Press '1'")

            # --- ELEVATOR ---
            direction = None
            if char == 'f':
                direction = stepper.FORWARD
                print("\n>>> MOVING UP... Press 'd' to STOP!")
            elif char == 'b':
                direction = stepper.BACKWARD
                print("\n>>> MOVING DOWN... Press 'd' to STOP!")

            if direction:
                start_time = time.time()
                steps_taken = 0
                hit_limit = False

                while True:
                    # SAFETY CHECK (only if calibrated and going down)
                    if calibrated and direction == stepper.BACKWARD:
                        if current_position <= min_steps:
                            print(f"\n>>> SAFETY LIMIT! ({MIN_MARGIN_CM}cm from bottom)")
                            hit_limit = True
                            break

                    active_stepper.onestep(direction=direction, style=stepper.DOUBLE)
                    time.sleep(STEP_DELAY)
                    steps_taken += 1

                    # Track position
                    if direction == stepper.FORWARD:
                        current_position += 1
                    else:
                        current_position -= 1

                    # Check for 'd' key
                    key = get_key_non_blocking()
                    if key == 'd':
                        break

                # Stop
                end_time = time.time()
                duration = end_time - start_time
                active_stepper.release()

                print(f"\n>>> STOPPED{'  (LIMIT)' if hit_limit else ''}")
                print(f"Time:     {duration:.4f}s")
                print(f"Steps:    {steps_taken}")
                print(f"Position: {current_position} steps")

                # Show calibration result if went up a lot
                if not calibrated and direction == stepper.FORWARD and steps_taken > 100:
                    calc = steps_taken / TOTAL_TRAVEL_CM
                    calc_min = int(MIN_MARGIN_CM * calc)
                    print(f"\n*** CALIBRATION RESULT ***")
                    print(f"{TOTAL_TRAVEL_CM}cm = {steps_taken} steps")
                    print(f"STEPS_PER_CM = {calc:.1f}")
                    print(f"MIN_STEPS (0.5cm) = {calc_min}")
                    print(f"\n>>> Update line 35: STEPS_PER_CM = {calc:.1f}")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        print("\nShutting down...")
        if 'kit' in locals():
            kit.stepper1.release()
            kit.stepper2.release()
        if 'raven_board' in locals():
            raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 0)
            raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DISABLE)

if __name__ == "__main__":
    main()
