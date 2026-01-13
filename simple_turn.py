import time
from smbus2 import SMBus
from raven import Raven
from bmi270.BMI270 import BMI270

LEFT_MOTOR = Raven.MotorChannel.CH2
RIGHT_MOTOR = Raven.MotorChannel.CH1
MAX_SPEED = 40
MIN_SPEED = 15
INVERT_RIGHT_MOTOR = True

# Reset BMI270
bus = SMBus(1)
bus.write_byte_data(0x68, 0x7E, 0xB6)
time.sleep(0.1)
bus.write_byte_data(0x68, 0x7C, 0x00)
time.sleep(0.01)
bus.close()

imu = BMI270(i2c_addr=0x68)
imu.load_config_file()
imu.enable_gyr()

# BMI270 default range is 2000 deg/s, sensitivity = 16.384 LSB per deg/s
GYRO_SENSITIVITY = 16.384

# Calibrate using RAW data
print("Calibrating...")
total = 0
for _ in range(100):
    raw = imu.get_raw_gyr_data()
    total += raw[2]
    time.sleep(0.005)
bias = total / 100
print(f"Raw bias: {bias:.1f}")

# Init Raven
raven = Raven()
for motor in [LEFT_MOTOR, RIGHT_MOTOR]:
    raven.set_motor_mode(motor, Raven.MotorMode.DIRECT)
    raven.set_motor_torque_factor(motor, 100)
    raven.set_motor_speed_factor(motor, 0)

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

print(f"Turning {target} deg...")
set_motors(MIN_SPEED, True)

try:
    while angle < target:
        raw = imu.get_raw_gyr_data()
        gz_raw = raw[2] - bias
        gz_dps = gz_raw / GYRO_SENSITIVITY  # Convert to degrees per second
        
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        
        angle += abs(gz_dps) * dt
        
        print(f"raw={gz_raw:8.0f}  gz={gz_dps:7.1f} deg/s  angle={angle:6.1f}")
        time.sleep(0.02)
except KeyboardInterrupt:
    pass

set_motors(0, True)
print(f"Done! Final angle: {angle:.1f}")
