"""
Elevator + Claw Test Script

Controls:
    [F] - Move elevator FORWARD (up)
    [B] - Move elevator BACKWARD (down)
    [D] - STOP elevator movement (while moving)

    [O] - Open claw
    [C] - Close claw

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

# SPEED
STEP_DELAY = 0.002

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

    # 2. SETUP TERMINAL (To read keys instantly without Enter)
    old_settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())

    print("\n--- ELEVATOR + CLAW TEST ---")
    print("ELEVATOR: 'f'=forward(up), 'b'=backward(down), 'd'=STOP")
    print("CLAW:     'o'=open, 'c'=close")
    print("          'q'=quit")

    try:
        while True:
            # Wait for start command
            char = sys.stdin.read(1)

            if char == 'q':
                break

            # --- CLAW CONTROLS ---
            elif char == 'o':
                print("\n>>> OPENING CLAW...")
                claw.open()
                print(">>> CLAW OPEN")

            elif char == 'c':
                print("\n>>> CLOSING CLAW...")
                claw.close()
                print(">>> CLAW CLOSED")

            # --- ELEVATOR CONTROLS ---
            direction = None
            if char == 'f':
                direction = stepper.FORWARD
                print("\n>>> MOVING FORWARD... Press 'd' to STOP!")
            elif char == 'b':
                direction = stepper.BACKWARD
                print("\n>>> MOVING BACKWARD... Press 'd' to STOP!")

            if direction:
                # --- START TIMER ---
                start_time = time.time()
                steps_taken = 0

                # Move until 'd' is pressed
                while True:
                    active_stepper.onestep(direction=direction, style=stepper.DOUBLE)
                    time.sleep(STEP_DELAY)
                    steps_taken += 1

                    # Check for 'd' key
                    key = get_key_non_blocking()
                    if key == 'd':
                        break # STOP LOOP

                # --- STOP TIMER ---
                end_time = time.time()
                duration = end_time - start_time

                # Stop Motor
                active_stepper.release()

                print(f"\n>>> STOPPED.")
                print(f"Time:  {duration:.4f} seconds")
                print(f"Steps: {steps_taken}")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        # Restore terminal and shutdown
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
