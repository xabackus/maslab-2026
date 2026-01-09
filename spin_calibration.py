import time
from raven import Raven

# --- CONFIGURATION ---
# 1. NEW CALIBRATED TARGET
# We derived this from your test: 7432 ticks gave 440 degrees.
# Therefore, 360 degrees requires roughly 6080 ticks.
TARGET_TICKS = 6080 

# 2. SPEED LIMIT
# 400 ticks/sec is approx 12% of max speed. Very slow and controlled.
TURN_SPEED = 400 

raven = Raven()

try:
    print(f"--- Starting Slow Velocity Spin ---")
    print(f"Target: {TARGET_TICKS} ticks")
    print(f"Speed:  {TURN_SPEED} ticks/sec")

    # 1. Setup Motors in VELOCITY Mode
    # This mode forces the motor to spin at exactly the speed we tell it.
    for ch in [Raven.MotorChannel.CH1, Raven.MotorChannel.CH2]:
        raven.set_motor_encoder(ch, 0)
        raven.set_motor_max_current(ch, 3.0) # Give it enough amps to maintain speed
        raven.set_motor_pid(ch, p_gain=20, i_gain=0.1, d_gain=0)
        raven.set_motor_mode(ch, Raven.MotorMode.VELOCITY)

    # 2. Start Moving
    # Positive speed on both = Clockwise spin
    raven.set_motor_target(Raven.MotorChannel.CH1, TURN_SPEED)
    raven.set_motor_target(Raven.MotorChannel.CH2, TURN_SPEED)

    # 3. Monitor Loop (The Software Stop)
    while True:
        e1 = raven.get_motor_encoder(Raven.MotorChannel.CH1)
        e2 = raven.get_motor_encoder(Raven.MotorChannel.CH2)
        
        # Take the average progress of both wheels
        current_progress = (abs(e1) + abs(e2)) / 2
        
        # Check if we crossed the finish line
        if current_progress >= TARGET_TICKS:
            print(f"Target Reached! (M1:{e1} | M2:{e2})")
            break
            
        time.sleep(0.02) # Fast check rate (50Hz)

    # 4. ACTIVE BRAKE
    # Instead of disabling (coasting), we command 0 velocity to slam the brakes.
    print("Braking...")
    raven.set_motor_target(Raven.MotorChannel.CH1, 0)
    raven.set_motor_target(Raven.MotorChannel.CH2, 0)
    time.sleep(0.5) # Hold the brake for half a second

except KeyboardInterrupt:
    print("\nEmergency Stop!")

finally:
    # 5. Disable for safety
    print("Motors Disabled.")
    raven.set_motor_mode(Raven.MotorChannel.CH1, Raven.MotorMode.DISABLE)
    raven.set_motor_mode(Raven.MotorChannel.CH2, Raven.MotorMode.DISABLE)
