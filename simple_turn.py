import time
from smbus2 import SMBus
from raven import Raven
from bmi270.BMI270 import BMI270

LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1
MAX_SPEED = 40
MIN_SPEED = 15
INVERT_RIGHT_MOTOR = True

print("=== INIT START ===")

# Initialize IMU FIRST, before Raven
print("Resetting BMI270...")
bus = SMBus(1)
bus.write_byte_data(0x68, 0x7E, 0xB6)
time.sleep(0.1)
bus.write_byte_data(0x68, 0x7C, 0x00)
time.sleep(0.01)
bus.close()

print("Loading BMI270...")
imu = BMI270(i2c_addr=0x68)
imu.load_config_file()
imu.enable_gyr()

# Test gyro immediately
print("Testing gyro before Raven init:")
for i in range(5):
    g = imu.get_gyr_data()
    print(f"  GZ = {g[2]:.2f}")
    time.sleep(0.1)

print("Initializing Raven...")
raven = Raven()
for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
    raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
    raven.set_motor_torque_factor(motor, 100)
    raven.set_motor_speed_factor(motor, 0)

# Test gyro AFTER Raven init
print("Testing gyro after Raven init:")
for i in range(5):
    g = imu.get_gyr_data()
    print(f"  GZ = {g[2]:.2f}")
    time.sleep(0.1)

print("Calibrating...")
total = 0
for _ in range(100):
    total += imu.get_gyr_data()[2]
    time.sleep(0.005)
bias = total / 100
print(f"Bias: {bias:.4f}")

print("=== INIT DONE ===")
print()

def set_motors(speed, clockwise):
    speed = max(0, min(100, abs(speed)))
    if speed == 0:
        raven.set_motor_speed_factor(LEFT_MOTOR, 0)
        raven.set_motor_speed_factor(RIGHT_MOTOR, 0)
    elif clockwise:
        raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=False)
        raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=False if INVERT_RIGHT_MOTOR else True)
    else:
        raven.set_motor_speed_factor(LEFT_MOTOR, speed, reverse=True)
        raven.set_motor_speed_factor(RIGHT_MOTOR, speed, reverse=True if INVERT_RIGHT_MOTOR else False)

# TURN
target = 360
angle = 0.0
last_time = time.monotonic()

print(f"Turning {target} deg. WATCH GZ VALUES:")
set_motors(MIN_SPEED, True)

try:
    while angle < target:
        gz = imu.get_gyr_data()[2] - bias
        
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        
        angle += abs(gz) * dt
        
        print(f"GZ={gz:7.2f}  angle={angle:6.1f}  target={target}")
        time.sleep(0.05)
except KeyboardInterrupt:
    pass

set_motors(0, True)
print(f"Final angle: {angle:.1f}")
