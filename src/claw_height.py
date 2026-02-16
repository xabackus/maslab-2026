"""
Elevator + Claw Test Script (STABILIZED)
Added "Voltage Hold" delays so motors don't jerk when stopping.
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

# SPEED SETTINGS
STEP_DELAY = 0.004      # Moving Speed (Lower = Faster)
HOLD_DELAY = 0.5        # TIME TO HOLD VOLTAGE after moving (Stabilizes weight)
CLAW_DELAY = 0.5        # Time to wait for Claw to finish moving

# --- CALIBRATION ---
TOTAL_TRAVEL_CM = 7.6          
STEPS_PER_CM = 143.7           

# --- SAFETY ---
MIN_MARGIN_CM = 0.5            

# --- KEYBOARD INPUT HELPER ---
def get_key_non_blocking():
    if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
        return sys.stdin.read(1)
    return None

def main():
    print("Initializing...")
    try:
        raven_board = Raven()
        kit = MotorKit(i2c=board.I2C())
        claw = Claw()

        # 1. SETUP POWER
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DIRECT)
        raven_board.set_motor_torque_factor(POWER_SUPPLY_PORT, 100)
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 100)
        
        print("Stabilizing voltage...")
        time.sleep(1.0) # Wait for power to settle

        active_stepper = kit.stepper2 if USE_STEPPER_2 else kit.stepper1

    except Exception as e:
        print(f"Error: {e}")
        return

    old_settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())

    # POSITION TRACKING
    calibrated = STEPS_PER_CM is not None
    min_steps = int(MIN_MARGIN_CM * STEPS_PER_CM) if calibrated else 0
    max_steps = int(TOTAL_TRAVEL_CM * STEPS_PER_CM) if calibrated else 0
    current_position = max_steps  # Start at top

    print("\n--- ELEVATOR + CLAW TEST (STABILIZED) ---")
    print("MANUAL:   'f'=up, 'b'=down, 'd'=STOP")
    print("DOWN:     '2'=2cm, '3'=3cm, '7'=7cm")
    print("UP:       '8'=2cm, '9'=3cm, '0'=7cm")
    print("          'h'=set HOME, '1'=CALIBRATE")
    print("CLAW:     'o'=open, 'c'=close")
    print("          'q'=quit")

    try:
        while True:
            char = sys.stdin.read(1)

            if char == 'q':
                break

            # --- CLAW (With Delay) ---
            elif char == 'o':
                print("\n>>> OPENING CLAW...")
                claw.open()
                time.sleep(CLAW_DELAY) # Wait for servo to finish
                print(">>> CLAW OPEN")

            elif char == 'c':
                print("\n>>> CLOSING CLAW...")
                claw.close()
                time.sleep(CLAW_DELAY) # Wait for servo to finish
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

            # --- PRESET DISTANCES ---
            preset_cm = None
            preset_dir = None

            # DOWN presets
            if char == '2':   preset_cm, preset_dir = 2, stepper.BACKWARD
            elif char == '3': preset_cm, preset_dir = 3, stepper.BACKWARD
            elif char == '7': preset_cm, preset_dir = 7, stepper.BACKWARD
            # UP presets
            elif char == '8': preset_cm, preset_dir = 2, stepper.FORWARD
            elif char == '9': preset_cm, preset_dir = 3, stepper.FORWARD
            elif char == '0': preset_cm, preset_dir = 7, stepper.FORWARD

            if preset_cm and calibrated:
                dir_name = "UP" if preset_dir == stepper.FORWARD else "DOWN"
                target_steps = int(preset_cm * STEPS_PER_CM)
                print(f"\n>>> MOVING {dir_name} {preset_cm}cm ({target_steps} steps)...")

                steps_taken = 0
                hit_limit = False

                while steps_taken < target_steps:
                    if preset_dir == stepper.BACKWARD and current_position <= min_steps:
                        print(f"\n>>> SAFETY LIMIT! ({MIN_MARGIN_CM}cm from bottom)")
                        hit_limit = True
                        break

                    active_stepper.onestep(direction=preset_dir, style=stepper.DOUBLE)
                    time.sleep(STEP_DELAY)
                    steps_taken += 1

                    if preset_dir == stepper.FORWARD: current_position += 1
                    else: current_position -= 1

                # --- VOLTAGE HOLD FIX ---
                # Hold position for a moment so it doesn't slip
                time.sleep(HOLD_DELAY) 
                active_stepper.release()
                
                print(f">>> Done.")

            elif preset_cm and not calibrated:
                print("\n>>> Need to calibrate first! Press '1'")

            # --- MANUAL ELEVATOR ---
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
                    if calibrated and direction == stepper.BACKWARD:
                        if current_position <= min_steps:
                            print(f"\n>>> SAFETY LIMIT!")
                            hit_limit = True
                            break

                    active_stepper.onestep(direction=direction, style=stepper.DOUBLE)
                    time.sleep(STEP_DELAY)
                    steps_taken += 1

                    if direction == stepper.FORWARD: current_position += 1
                    else: current_position -= 1

                    key = get_key_non_blocking()
                    if key == 'd':
                        break

                # --- VOLTAGE HOLD FIX ---
                # Hold position briefly before cutting power
                time.sleep(HOLD_DELAY)
                active_stepper.release()

                print(f"\n>>> STOPPED. Steps: {steps_taken}")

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
