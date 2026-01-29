import time
import board
import sys
from adafruit_motor import stepper
from adafruit_motorkit import MotorKit
from raven import Raven

# --- CONFIGURATION (MATCHING YOUR SNIPPET) ---
POWER_SUPPLY_PORT = Raven.MotorChannel.CH5 
USE_STEPPER_2 = False  # Set False for M1/M2

# --- YOUR SPECIFIC CONSTANTS ---
STEP_DELAY = 0.003125 # Slow speed (as requested)

# --- HEIGHT CALCULATION ---
# Target: Stack of two cans (12.3 - 5.3 = 7.0 cm)
CM_PER_REVOLUTION = 0.8     # T8 Lead screw standard
STEPS_PER_REVOLUTION = 200
TARGET_DISTANCE_CM = 7.0    

def cm_to_steps(dist_cm):
    revs = dist_cm / CM_PER_REVOLUTION
    return int(revs * STEPS_PER_REVOLUTION)

def main():
    print("Initializing Raven (Power Supply)...")
    try:
        raven_board = Raven()
    except Exception as e:
        print(f"Error connecting to Raven: {e}")
        return

    print("Initializing Adafruit HAT (Stepper Controller)...")
    try:
        kit = MotorKit(i2c=board.I2C())
    except Exception as e:
        print("Error finding Adafruit HAT.")
        return

    try:
        # 1. TURN ON POWER (Your Settings)
        print("Step 1: Raven activating 12V Power on CH5...")
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DIRECT)
        raven_board.set_motor_torque_factor(POWER_SUPPLY_PORT, 100)
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 100, reverse=False)
        time.sleep(1.0) 

        # 2. SELECT STEPPER
        active_stepper = kit.stepper2 if USE_STEPPER_2 else kit.stepper1

        # 3. CALCULATE STEPS (7cm)
        steps_needed = cm_to_steps(TARGET_DISTANCE_CM)

        print("\n--- READY ---")
        print(f"Distance: {TARGET_DISTANCE_CM} cm ({steps_needed} steps)")
        print(f"Speed:    {STEP_DELAY} sec/step (Note: This will take ~90 seconds)")
        print("Commands: [f] Forward (Single Coil)  [b] Backward (Double Coil)  [q] Quit")

        while True:
            cmd = input("\nCommand (f/b/q): ").lower().strip()

            if cmd == 'q':
                break

            elif cmd == 'f':
                print(f"Moving Forward {steps_needed} steps (SINGLE coil style)...")
                for i in range(steps_needed):
                    # YOUR REQUEST: Forward uses SINGLE style
                    active_stepper.onestep(direction=stepper.FORWARD, style=stepper.SINGLE)
                    time.sleep(STEP_DELAY)
                
                active_stepper.release()
                print(">> Done.")

            elif cmd == 'b':
                print(f"Moving Backward {steps_needed} steps (DOUBLE coil style)...")
                for i in range(steps_needed):
                    # YOUR REQUEST: Backward uses DOUBLE style
                    active_stepper.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
                    time.sleep(STEP_DELAY)
                
                active_stepper.release()
                print(">> Done.")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        print("SHUTDOWN: Cutting power...")
        if 'kit' in locals():
            kit.stepper1.release()
            kit.stepper2.release()
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 0)
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DISABLE)

if __name__ == "__main__":
    main()
