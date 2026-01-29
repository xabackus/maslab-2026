import time
import board
from adafruit_motor import stepper
from adafruit_motorkit import MotorKit
from raven import Raven

# --- CONFIGURATION ---
POWER_SUPPLY_PORT = Raven.MotorChannel.CH5 
USE_STEPPER_2 = True 

# CONTROL SPEED HERE
# 0.01 = Fast
# 0.05 = Slow
# 0.10 = Very Slow
STEP_DELAY = 0.05  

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
        print("Error finding Adafruit HAT. Is I2C enabled? (sudo raspi-config)")
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 0)
        return

    try:
        # 2. TURN ON THE POWER (Raven M5 -> 12V)
        print("Step 1: Raven activating 12V Power on CH5...")
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DIRECT)
        raven_board.set_motor_torque_factor(POWER_SUPPLY_PORT, 100)
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 100, reverse=False)
        
        time.sleep(1.0) 

        # 3. SELECT THE STEPPER (Logic fixed to use config variable)
        if USE_STEPPER_2:
            print("Selected: Stepper 2")
            active_stepper = kit.stepper2
        else:
            print("Selected: Stepper 1")
            active_stepper = kit.stepper1

        # 4. MOVE THE MOTOR
        print(f"Step 2: Moving Forward (500 steps) at {STEP_DELAY}s delay...")
        for i in range(500):
            active_stepper.onestep(direction=stepper.FORWARD, style=stepper.SINGLE)
            # CHANGED: Using the variable defined at the top
            time.sleep(STEP_DELAY) 

        print(f"Step 3: Moving Backward (500 steps) at {STEP_DELAY}s delay...")
        for i in range(500):
            active_stepper.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
            # CHANGED: Using the variable defined at the top
            time.sleep(STEP_DELAY)

        print("Step 4: Holding position for 5 seconds...")
        time.sleep(5)

    except KeyboardInterrupt:
        print("\nEmergency Stop requested!")

    except Exception as e:
        print(f"\nAn error occurred: {e}")

    finally:
        # --- SAFETY SHUTDOWN ---
        print("SHUTDOWN: Cutting power to Adafruit HAT...")
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 0)
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DISABLE)
        
        if 'kit' in locals():
            kit.stepper1.release()
            kit.stepper2.release()
        
        print("Safe to exit.")

if __name__ == "__main__":
    main()
