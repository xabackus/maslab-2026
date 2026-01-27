import time
from adafruit_motorkit import MotorKit
from adafruit_motor import stepper

# Initialize the HAT (It detects the board automatically via I2C)
kit = MotorKit()

print("Moving Coil A/B (Port 1)...")

# Move 200 steps forward (Single coil steps)
for i in range(200):
    kit.stepper1.onestep(direction=stepper.FORWARD, style=stepper.SINGLE)
    time.sleep(0.01) # Speed control (smaller number = faster)

time.sleep(1)

# Move 200 steps backward (Double coil steps for more torque)
for i in range(200):
    kit.stepper1.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
    time.sleep(0.01)

# Release the motor (saves power, motor spins free)
kit.stepper1.release()
