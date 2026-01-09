import time
from raven import Raven

# --- CONFIGURATION ---
# 1. PHYSICAL DIMENSIONS
TRACK_WIDTH = 9.0        # Inches (Distance between wheels)
WHEEL_DIAMETER = 3.875   # Inches (Wheel height)
COUNTS_PER_REV = 3200    # Standard MASLAB Motor

# 2. CALIBRATION
# Start at 1.0. 
# If it turns > 360, lower to 0.95. 
# If it turns < 360, raise to 1.05.
CALIBRATION_FACTOR = 1.0 

# 3. SPEED / POWER CONTROL
# 1.0 Amp is low power (nice and slow). 
# If the robot is too heavy to move, increase this to 1.5 or 2.0.
MAX_AMPS = 1.0  
# Low P-Gain makes it approach the target softly instead of snapping.
SOFT_P_GAIN = 40 

# --- CALCULATIONS ---
# Math: (Robot Circumference / Wheel Circumference) * Ticks per Rev
TICKS_360 = int((TRACK_WIDTH / WHEEL_DIAMETER) * COUNTS_PER_REV * CALIBRATION_FACTOR)

raven = Raven()

def wait_for_completion(target_ticks, timeout=10):
    """Waits until motors are within 20 ticks of the target."""
    start = time.time()
    while time.time() - start < timeout:
        e1 = raven.get_motor_encoder(Raven.MotorChannel.CH1)
        e2 = raven.get_motor_encoder(Raven.MotorChannel.CH2)
        
        # Check if both motors are close to the target
        if abs(e1 - target_ticks) < 20 and abs(e2 - target_ticks) < 20:
            return True
        time.sleep(0.1)
    return False

try:
    print(f"--- Starting Slow 360 Spin ---")
    print(f"Target Ticks: {TICKS_360}")
    print(f"Current Limit: {MAX_AMPS} Amps")

    # 1. Setup Motors
    for ch in [Raven.MotorChannel.CH1, Raven.MotorChannel.CH2]:
        raven.set_motor_encoder(ch, 0)
        
        # LIMIT AMPERAGE: This restricts the "muscle" the motor can use
        raven.set_motor_max_current(ch, MAX_AMPS)
        
        # SOFT TUNING: Low P means it won't accelerate aggressively
        raven.set_motor_pid(ch, p_gain=SOFT_P_GAIN, i_gain=0, d_gain=0)
        
        raven.set_motor_mode(ch, Raven.MotorMode.POSITION)

    # 2. Execute Spin
    # Both Positive = Clockwise Spin (Left Fwd, Right Back)
    raven.set_motor_target(Raven.MotorChannel.CH1, TICKS_360)
    raven.set_motor_target(Raven.MotorChannel.CH2, TICKS_360)

    # 3. Wait for finish
    if wait_for_completion(TICKS_360):
        print("Target Reached!")
    else:
        print("Timed out (might be too heavy for low current).")

    # 4. Hold position briefly to ensure it doesn't drift
    time.sleep(1.0)

except KeyboardInterrupt:
    print("\nEmergency Stop!")

finally:
    # 5. Disable Motors (Release the brake)
    print("Disabling Motors.")
    raven.set_motor_mode(Raven.MotorChannel.CH1, Raven.MotorMode.DISABLE)
    raven.set_motor_mode(Raven.MotorChannel.CH2, Raven.MotorMode.DISABLE)
