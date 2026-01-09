import time
from raven import Raven

# --- CALIBRATION ---
# Based on your math: (9 / 3.875) * 3200 = ~7432
# If it's overshooting, keep lowering this factor.
CALIBRATION_FACTOR = 0.80 
TICKS_360 = int(7432 * CALIBRATION_FACTOR)

raven = Raven()

try:
    print(f"Executing Slow 360 Spin... Target: {TICKS_360} ticks")
    
    for ch in [Raven.MotorChannel.CH1, Raven.MotorChannel.CH2]:
        # 1. LOWER CURRENT: Reducing this to 1.5A or 2.0A limits the "punch" 
        # the motor has, making it much easier to stop.
        raven.set_motor_max_current(ch, 1.5) 
        
        # 2. LOWER P-GAIN: A high P-gain causes the robot to slam into the 
        # target. We'll drop this to 30-40 for a gentler approach.
        raven.set_motor_pid(ch, p_gain=35, i_gain=0.1, d_gain=5)
        
        raven.set_motor_mode(ch, Raven.MotorMode.POSITION)
        raven.set_motor_encoder(ch, 0)

    # 3. SET TARGETS
    raven.set_motor_target(Raven.MotorChannel.CH1, TICKS_360)
    raven.set_motor_target(Raven.MotorChannel.CH2, TICKS_360)
    
    # Monitor and Print
    start_time = time.time()
    while time.time() - start_time < 6:
        e1 = raven.get_motor_encoder(Raven.MotorChannel.CH1)
        e2 = raven.get_motor_encoder(Raven.MotorChannel.CH2)
        print(f"Encoders: M1={e1}, M2={e2}")
        
        if abs(e1 - TICKS_360) < 20 and abs(e2 - TICKS_360) < 20:
            print("Target reached precisely!")
            break
        time.sleep(0.1)

    print("Holding for 2 seconds...")
    time.sleep(2)

except KeyboardInterrupt:
    print("\nStop!")

finally:
    raven.set_motor_mode(Raven.MotorChannel.CH1, Raven.MotorMode.DISABLE)
    raven.set_motor_mode(Raven.MotorChannel.CH2, Raven.MotorMode.DISABLE)
