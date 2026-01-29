import time
import board
from adafruit_motor import stepper
from adafruit_motorkit import MotorKit
from raven import Raven

# --- CONFIGURATION ---
POWER_SUPPLY_PORT = Raven.MotorChannel.CH5 

# CHANGED: Set to False to use Stepper 1 (M1/M2 ports)
USE_STEPPER_2 = False 

# SPEED CONTROL (0.05 = Slow)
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
        print("Error finding Adafruit HAT. Is I2C enabled?")
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 0)
        return

    try:
        # 2. TURN ON POWER
        print("Step 1: Raven activating 12V Power on CH5...")
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DIRECT)
        raven_board.set_motor_torque_factor(POWER_SUPPLY_PORT, 100)
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 100, reverse=False)
        
        # Wait for power to stabilize
        time.sleep(1.0) 

        # 3. SELECT STEPPER
        if USE_STEPPER_2:
            print("Selected: Stepper 2 (M3/M4)")
            active_stepper = kit.stepper2
        else:
            print("Selected: Stepper 1 (M1/M2)")
            active_stepper = kit.stepper1

        # 4. MOVE MOTOR
        print(f"Step 2: Moving Forward...")
        for i in range(500):
            active_stepper.onestep(direction=stepper.FORWARD, style=stepper.SINGLE)
            time.sleep(STEP_DELAY) 

        print(f"Step 3: Moving Backward...")
        for i in range(500):
            active_stepper.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
            time.sleep(STEP_DELAY)

        print("Movement done. Stopping immediately.")

    except KeyboardInterrupt:
        print("\nEmergency Stop requested!")

    except Exception as e:
        print(f"\nAn error occurred: {e}")

    finally:
        # --- SAFETY SHUTDOWN ---
        print("SHUTDOWN: Cutting power and releasing motors...")
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 0)
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DISABLE)
        
        if 'kit' in locals():
            kit.stepper1.release()
            kit.stepper2.release()
        
        print("Safe to exit.")

if __name__ == "__main__":
    main()
