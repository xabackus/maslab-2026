import time
from raven import Raven

# --- CONFIGURATION ---
COUNTS_PER_REV = 3200
FWD_REV = 3
SPIN_REV = 1  # 1 full rotation of the motors for the spin

# Calculate Ticks
FWD_TICKS = COUNTS_PER_REV * FWD_REV
SPIN_TICKS = COUNTS_PER_REV * SPIN_REV

raven = Raven()

def wait_for_target(m1_target, m2_target, threshold=50, timeout=5):
    """Helper function to wait until motors reach their targets"""
    start_time = time.time()
    while time.time() - start_time < timeout:
        e1 = raven.get_motor_encoder(Raven.MotorChannel.CH1)
        e2 = raven.get_motor_encoder(Raven.MotorChannel.CH2)
        if abs(e1 - m1_target) < threshold and abs(e2 - m2_target) < threshold:
            break
        time.sleep(0.1)

try:
    # 1. Setup
    raven.set_motor_max_current(Raven.MotorChannel.CH1, 5)
    raven.set_motor_max_current(Raven.MotorChannel.CH2, 5)
    raven.set_motor_pid(Raven.MotorChannel.CH1, 100, 0, 0)
    raven.set_motor_pid(Raven.MotorChannel.CH2, 100, 0, 0)
    raven.set_motor_mode(Raven.MotorChannel.CH1, Raven.MotorMode.POSITION)
    raven.set_motor_mode(Raven.MotorChannel.CH2, Raven.MotorMode.POSITION)

    # 2. DRIVE FORWARD (3 Revs)
    print("Driving forward 3 revolutions...")
    raven.set_motor_encoder(Raven.MotorChannel.CH1, 0)
    raven.set_motor_encoder(Raven.MotorChannel.CH2, 0)
    
    raven.set_motor_target(Raven.MotorChannel.CH1, FWD_TICKS)
    raven.set_motor_target(Raven.MotorChannel.CH2, -FWD_TICKS)
    wait_for_target(FWD_TICKS, -FWD_TICKS)
    
    time.sleep(0.5) # Short pause for stability

    # 3. SPIN CLOCKWISE (1 Rev)
    print("Spinning clockwise 1 revolution...")
    # Reset encoders to 0 for the spin phase
    raven.set_motor_encoder(Raven.MotorChannel.CH1, 0)
    raven.set_motor_encoder(Raven.MotorChannel.CH2, 0)
    
    # Both motors positive = Clockwise spin
    raven.set_motor_target(Raven.MotorChannel.CH1, SPIN_TICKS)
    raven.set_motor_target(Raven.MotorChannel.CH2, SPIN_TICKS)
    wait_for_target(SPIN_TICKS, SPIN_TICKS)

except KeyboardInterrupt:
    print("\nStop!")

finally:
    raven.set_motor_mode(Raven.MotorChannel.CH1, Raven.MotorMode.DISABLE)
    raven.set_motor_mode(Raven.MotorChannel.CH2, Raven.MotorMode.DISABLE)
    print("Done.")
