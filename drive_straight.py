import time
from raven import Raven

# --- CONFIGURATION ---
COUNTS_PER_REV = 3200      # Standard MASLAB 50:1 Motor
ROTATIONS = 10             # Number of wheel rotations to travel
TARGET_TICKS = COUNTS_PER_REV * ROTATIONS

# Initialize Board
raven = Raven()
print("Raven initialized. Preparing to drive 10 rotations...")

try:
    # 1. Reset Encoders to 0 so we start fresh
    raven.set_motor_encoder(Raven.MotorChannel.CH1, 0)
    raven.set_motor_encoder(Raven.MotorChannel.CH2, 0)

    # 2. Set Current Limits (Safety)
    raven.set_motor_max_current(Raven.MotorChannel.CH1, 5)
    raven.set_motor_max_current(Raven.MotorChannel.CH2, 5)

    # 3. Enable Position Mode
    raven.set_motor_mode(Raven.MotorChannel.CH1, Raven.MotorMode.POSITION)
    raven.set_motor_mode(Raven.MotorChannel.CH2, Raven.MotorMode.POSITION)

    # 4. Set PID Values
    # Start with P=100. If it wobbles, lower it. If it's sluggish, raise it.
    raven.set_motor_pid(Raven.MotorChannel.CH1, p_gain=100, i_gain=0, d_gain=0)
    raven.set_motor_pid(Raven.MotorChannel.CH2, p_gain=100, i_gain=0, d_gain=0)

    print(f"Moving Motors... Target: +/- {TARGET_TICKS}")

    # 5. Set Targets
    # Motor 1 goes Positive (Standard)
    raven.set_motor_target(Raven.MotorChannel.CH1, TARGET_TICKS)
    
    # Motor 2 goes Negative (Backwards, as requested)
    raven.set_motor_target(Raven.MotorChannel.CH2, -TARGET_TICKS)

    # 6. Monitor Loop
    # We loop for a few seconds to let the motor reach the target.
    # In Position mode, the motor will HOLD the position once it gets there.
    for i in range(10):
        enc1 = raven.get_motor_encoder(Raven.MotorChannel.CH1)
        enc2 = raven.get_motor_encoder(Raven.MotorChannel.CH2)
        print(f"Status: M1={enc1} / M2={enc2}")
        
        # Check if we are close enough to stop early (within 50 ticks)
        if abs(enc1 - TARGET_TICKS) < 50 and abs(enc2 - (-TARGET_TICKS)) < 50:
            print("Target reached!")
            break
            
        time.sleep(0.5)

    print("Movement complete. Holding position for 2 seconds...")
    time.sleep(2)

except KeyboardInterrupt:
    print("Emergency Stop requested!")

finally:
    # 7. Safety Shutdown
    print("Disabling motors...")
    raven.set_motor_mode(Raven.MotorChannel.CH1, Raven.MotorMode.DISABLE)
    raven.set_motor_mode(Raven.MotorChannel.CH2, Raven.MotorMode.DISABLE)
