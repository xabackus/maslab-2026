import time
import board
import sys
from adafruit_motor import stepper
from adafruit_motorkit import MotorKit
from raven import Raven

# --- CONFIGURATION ---
POWER_SUPPLY_PORT = Raven.MotorChannel.CH5 
USE_STEPPER_2 = False  

# --- CALIBRATION CONSTANTS (Tuning) ---
# CHANGE THIS if the distance is slightly off.
# Standard T8 Lead Screw moves 0.8 cm (8mm) per full turn.
CM_PER_REVOLUTION = 0.8  
STEPS_PER_REVOLUTION = 200

# --- HEIGHT SETTINGS ---
START_HEIGHT_CM = 5.3
CAN_HEIGHT_CM = 12.3
# This calculates the difference (12.3 - 5.3 = 7.0 cm)
TARGET_LIFT_DISTANCE = CAN_HEIGHT_CM - START_HEIGHT_CM  

STEP_DELAY = 0.005  # Speed

def cm_to_steps(dist_cm):
    """Converts centimeters to motor steps based on calibration."""
    if dist_cm == 0: return 0
    # Formula: (Distance / DistancePerTurn) * StepsPerTurn
    revs = dist_cm / CM_PER_REVOLUTION
    steps = int(revs * STEPS_PER_REVOLUTION)
    return steps

def main():
    print("Initializing System...")
    try:
        raven_board = Raven()
        kit = MotorKit(i2c=board.I2C())
    except Exception as e:
        print(f"Error: {e}")
        return

    # 1. Turn on Main Power
    print("Raven 12V Power: ON")
    raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DIRECT)
    raven_board.set_motor_torque_factor(POWER_SUPPLY_PORT, 100)
    raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 80)
    time.sleep(1.0)

    active_stepper = kit.stepper2 if USE_STEPPER_2 else kit.stepper1

    # CALCULATE EXACT STEPS ONCE
    steps_needed = cm_to_steps(TARGET_LIFT_DISTANCE)

    print("\n--- READY ---")
    print(f"Target Height Increase: {TARGET_LIFT_DISTANCE} cm")
    print(f"Calculated Steps:       {steps_needed} steps")
    print("Commands: [u] Lift Can Height  [d] Lower Can Height  [q] Quit")

    try:
        while True:
            cmd = input("\nCommand (u/d/q): ").lower().strip()

            if cmd == 'q':
                break

            elif cmd == 'u':
                print(f"Lifting {TARGET_LIFT_DISTANCE} cm ({steps_needed} steps)...")
                for i in range(steps_needed):
                    active_stepper.onestep(direction=stepper.FORWARD, style=stepper.DOUBLE)
                    time.sleep(STEP_DELAY)
                
                active_stepper.release()
                print(">> DONE & RELEASED")

            elif cmd == 'd':
                print(f"Lowering {TARGET_LIFT_DISTANCE} cm ({steps_needed} steps)...")
                for i in range(steps_needed):
                    active_stepper.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
                    time.sleep(STEP_DELAY)
                
                active_stepper.release()
                print(">> DONE & RELEASED")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        print("Shutting down...")
        active_stepper.release()
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 0)
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DISABLE)

if __name__ == "__main__":
    main()
