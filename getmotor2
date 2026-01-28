import time
import board
from adafruit_motor import stepper
from adafruit_motorkit import MotorKit
from raven import Raven

# --- CONFIGURATION ---
# Which Raven Port is providing the 12V Power?
POWER_SUPPLY_PORT = Raven.MotorChannel.CH5 

# Which Adafruit Port is the Stepper plugged into?
# If wired to M1/M2 blocks -> use kit.stepper1
# If wired to M3/M4 blocks -> use kit.stepper2
USE_STEPPER_2 = True 

def main():
    # 1. Initialize the Hardware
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
        # We must shut down Raven if HAT fails, otherwise M5 stays live!
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 0)
        return

    try:
        # 2. TURN ON THE POWER (Raven M5 -> 12V)
        print("Step 1: Raven activating 12V Power on CH5...")
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DIRECT)
        raven_board.set_motor_torque_factor(POWER_SUPPLY_PORT, 100)
        # Power ON (100% Speed = Constant 12V)
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 100, reverse=False)
        
        # Give the HAT a moment to wake up after receiving power
        time.sleep(1.0) 

        # 3. SELECT THE STEPPER
        active_stepper = kit.stepper1

        # 4. MOVE THE MOTOR
        print("Step 2: Moving Stepper Forward (500 steps)...")
        for i in range(500):
            active_stepper.onestep(direction=stepper.FORWARD, style=stepper.SINGLE)
            time.sleep(0.01) # Speed control (smaller = faster)

        print("Step 3: Moving Stepper Backward (500 steps, Double Torque)...")
        for i in range(500):
            active_stepper.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
            time.sleep(0.01)

        print("Step 4: Holding position for 5 seconds...")
        time.sleep(5)

    except KeyboardInterrupt:
        print("\nEmergency Stop requested!")

    except Exception as e:
        print(f"\nAn error occurred: {e}")

    finally:
        # --- SAFETY SHUTDOWN (CRITICAL) ---
        # This block runs no matter what (even if code crashes).
        # We must cut power to M5 so the HAT doesn't drain the battery.
        print("SHUTDOWN: Cutting power to Adafruit HAT...")
        raven_board.set_motor_speed_factor(POWER_SUPPLY_PORT, 0)
        raven_board.set_motor_mode(POWER_SUPPLY_PORT, Raven.MotorMode.DISABLE)
        
        # Release the stepper (stop energizing coils)
        if 'kit' in locals():
            kit.stepper1.release()
            kit.stepper2.release()
        
        print("Safe to exit.")

if __name__ == "__main__":
    main()
