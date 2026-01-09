import time
from raven import Raven

# --- CALIBRATION SETTINGS ---
# Based on your observation (3200 ticks > 180°), 
# your 360° target is likely between 6000 and 6300 ticks.
# Start at 0.85 and increase/decrease until the robot hits the mark.
CALIBRATION_FACTOR = 0.85 

# Physical Specs
COUNTS_PER_REV = 3200
WHEEL_DIAMETER = 3.875 
TRACK_WIDTH = 9.0

# Calculation
TICKS_360 = int((TRACK_WIDTH / WHEEL_DIAMETER) * COUNTS_PER_REV * CALIBRATION_FACTOR)

raven = Raven()

def wait_for_target(target, timeout=5):
    start_time = time.time()
    while time.time() - start_time < timeout:
        e1 = raven.get_motor_encoder(Raven.MotorChannel.CH1)
        e2 = raven.get_motor_encoder(Raven.MotorChannel.CH2)
        
        # We check both motors against the same positive target for a CW spin
        if abs(e1 - target) < 30 and abs(e2 - target) < 30:
            return True
        time.sleep(0.05)
    return False

try:
    print(f"Targeting 360 spin using {TICKS_360} ticks...")
    
    # Setup Motors
    for ch in [Raven.MotorChannel.CH1, Raven.MotorChannel.CH2]:
        raven.set_motor_max_current(ch, 5)
        raven.set_motor_pid(ch, p_gain=70, i_gain=0.1, d_gain=0) # Lower P for smoother stop
        raven.set_motor_mode(ch, Raven.MotorMode.POSITION)
        raven.set_motor_encoder(ch, 0)

    # Execute Spin
    # Both Positive = Clockwise spin based on your description
    raven.set_motor_target(Raven.MotorChannel.CH1, TICKS_360)
    raven.set_motor_target(Raven.MotorChannel.CH2, TICKS_360)
    
    wait_for_target(TICKS_360)
    
    print("Spin complete. Holding position for 2 seconds...")
    time.sleep(2.0)

except KeyboardInterrupt:
    print("\nManual Stop")

finally:
    raven.set_motor_mode(Raven.MotorChannel.CH1, Raven.MotorMode.DISABLE)
    raven.set_motor_mode(Raven.MotorChannel.CH2, Raven.MotorMode.DISABLE)
    print("Motors Disabled.")
