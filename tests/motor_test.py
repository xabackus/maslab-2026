import time

import board
from adafruit_motor import stepper
from adafruit_motorkit import MotorKit
from raven import Raven

# 1. Initialize the board
# WARNING: Ensure only one script using Raven runs at a time.
raven_board = Raven()

print("Raven board initialized. Starting motor test...")

# Select the motor channel (CH1, CH2, CH3, CH4, or CH5)
MOTOR_CH = Raven.MotorChannel.CH5

try:
    # --- MODE 1: DIRECT CONTROL (Simplest) ---
    # Good for testing if the motor spins. 
    # Speed is 0-100%, Torque is 0-100%
    
    print("Setting motor to DIRECT mode...")
    raven_board.set_motor_mode(MOTOR_CH, Raven.MotorMode.DIRECT)
    
    # Allow full torque
    raven_board.set_motor_torque_factor(MOTOR_CH, 100)
    
    # Run forward at 30% speed
    print("Running forward at 100% speed...")
    raven_board.set_motor_speed_factor(MOTOR_CH, 100, reverse=False)
    
    

    # Below initialises the variable kit to be our I2C Connected Adafruit Motor HAT
    kit = MotorKit(i2c=board.I2C())

    # If you uncomment below it will start by de-energising the Stepper Motor,
    # Worth noting the final state the stepper motor is in is what will continue.
    # Energised Stepper Motors get HOT over time along with the electronic silicon drivers

    # kit.stepper1.release()

    # The below loop will run 500 times. Each loop it will move one step, clockwise, then pause for 0.01 seconds
    # This will almost look like a smooth rotation.

    for i in range(500):

        kit.stepper2.onestep()
        time.sleep(0.01)

    # The below loop will run 500 times. Each loop it will move two step, anti-Clockwise, then pause for 0.01 seconds
    # This will almost look like a smooth rotation.

    for i in range(500):

        kit.stepper2.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
        time.sleep(0.01)  

   
    
    
    
    
    
    
    time.sleep(30) # Run for 30 seconds
    
#     # Run backward at 30% speed
#     print("Running backward at 30% speed...")
#     raven_board.set_motor_speed_factor(MOTOR_CH,100, reverse=True)
#     time.sleep(2)
    
    # Stop
    raven_board.set_motor_speed_factor(MOTOR_CH, 0)
    print("Motor stopped.")


    # --- MODE 2: POSITION CONTROL (Requires Encoder) ---
    # Uncomment below to test PID position control
    """
    print("Switching to POSITION mode...")
    raven_board.set_motor_encoder(MOTOR_CH, 0)  # Reset encoder to 0
    raven_board.set_motor_max_current(MOTOR_CH, 5) # Set safety limit (max 6.4A)
    
    raven_board.set_motor_mode(MOTOR_CH, Raven.MotorMode.POSITION)
    
    # Tuned PID values (Start with P, then add I and D)
    raven_board.set_motor_pid(MOTOR_CH, p_gain=100, i_gain=0, d_gain=0)
    
    # Move to 4400 encoder counts (approx 10 wheel revs)
    target_pos = 4400
    print(f"Moving to target position: {target_pos}")
    raven_board.set_motor_target(MOTOR_CH, target_pos)
    
    time.sleep(3) # Give it time to reach the target
    """

except KeyboardInterrupt:
    print("Stopping immediately...")

finally:
    # Always turn off motors before exiting
    raven_board.set_motor_speed_factor(MOTOR_CH, 0)
    raven_board.set_motor_mode(MOTOR_CH, Raven.MotorMode.DISABLE)
    print("Done.")
