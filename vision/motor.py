"""Motor control"""

import time
import math
import board
import busio
from raven import Raven
from adafruit_bno08x.i2c import BNO08X_I2C
from adafruit_bno08x import BNO_REPORT_ROTATION_VECTOR
from adafruit_motor import stepper
from adafruit_motorkit import MotorKit
from config import (WHEEL_DIAMETER_INCHES, ENCODER_COUNTS_PER_REV,
                    TURN_MAX_SPEED, TURN_MIN_SPEED, MOVE_MAX_SPEED, MOVE_MIN_SPEED, HEADING_KP,
                    LIFT_STEPS, LIFT_STEP_DELAY, LIFT_DISTANCE_CM,
                    LEAD_SCREW_CM_PER_REV, STEPPER_STEPS_PER_REV)

COUNTS_PER_INCH = ENCODER_COUNTS_PER_REV / (math.pi * WHEEL_DIAMETER_INCHES)

class Motor:
    def __init__(self):
        self._raven = None
        self._imu = None
        self._L = Raven.MotorChannel.CH2
        self._R = Raven.MotorChannel.CH1
        self._lift_power = Raven.MotorChannel.CH5  # 12V power supply to Adafruit HAT
        self._stepper_kit = None  # Adafruit MotorKit for stepper control
        self._lift_up = False  # Track lift state

    def _init(self):
        if self._raven:
            # Ensure motors are stopped even if already initialized
            try:
                self._raven.set_motor_speed_factor(self._L, 0)
                self._raven.set_motor_speed_factor(self._R, 0)
            except:
                pass  # If this fails, we'll reinitialize
            return
        print("[MOTOR DEBUG] Initializing Raven and IMU...")
        i2c = busio.I2C(board.SCL, board.SDA, frequency=800000)
        self._imu = BNO08X_I2C(i2c)
        self._imu.enable_feature(BNO_REPORT_ROTATION_VECTOR)
        time.sleep(0.1)
        self._raven = Raven()
        print("[MOTOR DEBUG] Raven initialized, configuring motors...")
        for m in [self._L, self._R]:
            self._raven.set_motor_mode(m, Raven.MotorMode.DIRECT)
            self._raven.set_motor_torque_factor(m, 100)
            self._raven.set_motor_speed_factor(m, 0)
        # Configure CH5 as 12V power supply for Adafruit HAT (not a motor!)
        self._raven.set_motor_mode(self._lift_power, Raven.MotorMode.DIRECT)
        self._raven.set_motor_torque_factor(self._lift_power, 100)
        self._raven.set_motor_speed_factor(self._lift_power, 0)  # Power OFF initially
        print("[MOTOR DEBUG] Motor initialization complete")

    def _init_stepper(self):
        """Initialize stepper motor via Adafruit HAT. Must call _init() first."""
        if self._stepper_kit is not None:
            return  # Already initialized

        self._init()

        # Turn ON 12V power to Adafruit HAT via CH5 (matches working code exactly)
        print("[LIFT] Powering Adafruit HAT via CH5...")
        self._raven.set_motor_mode(self._lift_power, Raven.MotorMode.DIRECT)
        self._raven.set_motor_torque_factor(self._lift_power, 100)
        self._raven.set_motor_speed_factor(self._lift_power, 100, reverse=False)

        # CRITICAL: Give HAT time to wake up after receiving power
        print("[LIFT] Waiting 1s for HAT to wake up...")
        time.sleep(1.0)

        # Initialize Adafruit MotorKit
        print("[LIFT] Initializing Adafruit MotorKit...")
        try:
            self._stepper_kit = MotorKit(i2c=board.I2C())
            print("[LIFT] Stepper ready (using stepper1 = M1/M2)")
        except Exception as e:
            print(f"[LIFT] Error initializing MotorKit: {e}")
            self._raven.set_motor_speed_factor(self._lift_power, 0)
            raise

    def lift_up(self):
        """
        Lift claw up using stepper motor. Returns True if successful.

        Uses DOUBLE stepping for more torque.
        Releases stepper after movement to prevent overheating.

        Calculated from lead screw: {LIFT_DISTANCE_CM}cm = {LIFT_STEPS} steps
        """
        if self._lift_up:
            print("[LIFT] Already up")
            return True

        try:
            self._init_stepper()
            est_time = LIFT_STEPS * LIFT_STEP_DELAY
            print(f"[LIFT] Lifting {LIFT_DISTANCE_CM:.1f}cm ({LIFT_STEPS} steps, ~{est_time:.1f}s)...")

            for i in range(LIFT_STEPS):
                self._stepper_kit.stepper1.onestep(direction=stepper.FORWARD, style=stepper.DOUBLE)
                time.sleep(LIFT_STEP_DELAY)

            # Release stepper to prevent overheating (coils off)
            self._stepper_kit.stepper1.release()
            print("[LIFT] Released (coils off)")

            self._lift_up = True
            print("[LIFT] Lift complete")
            return True

        except Exception as e:
            print(f"[LIFT] Error: {e}")
            return False

    def lift_down(self):
        """
        Lower claw using stepper motor. Returns True if successful.

        Uses DOUBLE stepping for more torque (gravity assist but controlled).
        Releases stepper after movement to prevent overheating.
        """
        if not self._lift_up:
            print("[LIFT] Already down")
            return True

        try:
            self._init_stepper()
            est_time = LIFT_STEPS * LIFT_STEP_DELAY
            print(f"[LIFT] Lowering {LIFT_DISTANCE_CM:.1f}cm ({LIFT_STEPS} steps, ~{est_time:.1f}s)...")

            for i in range(LIFT_STEPS):
                self._stepper_kit.stepper1.onestep(direction=stepper.BACKWARD, style=stepper.DOUBLE)
                time.sleep(LIFT_STEP_DELAY)

            # Release stepper to prevent overheating (coils off)
            self._stepper_kit.stepper1.release()
            print("[LIFT] Released (coils off)")

            self._lift_up = False
            print("[LIFT] Lower complete")
            return True

        except Exception as e:
            print(f"[LIFT] Error: {e}")
            return False

    def lift_cm(self, cm):
        """
        Lift claw by a specific distance in cm. Does NOT track full lift state.
        Use for small adjustments (e.g., 2cm lift after grabbing).

        Args:
            cm: Distance to lift in centimeters (positive = up, negative = down)

        Returns:
            True if successful
        """
        if cm == 0:
            return True

        try:
            self._init_stepper()

            # Calculate steps: (cm / cm_per_rev) * steps_per_rev
            steps = int(abs(cm) / LEAD_SCREW_CM_PER_REV * STEPPER_STEPS_PER_REV)
            direction = stepper.FORWARD if cm > 0 else stepper.BACKWARD
            dir_str = "UP" if cm > 0 else "DOWN"

            est_time = steps * LIFT_STEP_DELAY
            print(f"[LIFT] Moving {abs(cm):.1f}cm {dir_str} ({steps} steps, ~{est_time:.1f}s)...")

            for i in range(steps):
                self._stepper_kit.stepper1.onestep(direction=direction, style=stepper.DOUBLE)
                time.sleep(LIFT_STEP_DELAY)

            self._stepper_kit.stepper1.release()
            print(f"[LIFT] {dir_str} {abs(cm):.1f}cm complete")
            return True

        except Exception as e:
            print(f"[LIFT] Error: {e}")
            return False

    def lift_stop(self):
        """Release stepper and cut power to HAT (matches working code cleanup)."""
        # Release steppers first (stop energizing coils)
        if self._stepper_kit is not None:
            try:
                self._stepper_kit.stepper1.release()
                self._stepper_kit.stepper2.release()
                print("[LIFT] Steppers released")
            except Exception as e:
                print(f"[LIFT] Error releasing steppers: {e}")

        # Cut power to HAT
        if self._raven:
            self._raven.set_motor_speed_factor(self._lift_power, 0)
            self._raven.set_motor_mode(self._lift_power, Raven.MotorMode.DISABLE)
        print("[LIFT] Power cut to HAT")

    def _stop(self):
        self._raven.set_motor_speed_factor(self._L, 0)
        self._raven.set_motor_speed_factor(self._R, 0)

    def _heading(self):
        qi, qj, qk, qr = self._imu.quaternion
        n = math.sqrt(qr**2 + qi**2 + qj**2 + qk**2)
        qw, qx, qy, qz = qr/n, qi/n, qj/n, qk/n
        yaw = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy**2 + qz**2)) * 180/math.pi
        return (360 - yaw) if yaw > 0 else abs(yaw)

    def _rotation(self, start, cur):
        d = cur - start
        while d > 180: d -= 360
        while d < -180: d += 360
        return -d

    def stop(self):
        self._init()
        self._stop()

    def drive_forward_continuous(self, speed, steering_correction=0):
        """Drive forward continuously with encoder balancing and visual correction.

        Args:
            speed: Base forward speed (0-100)
            steering_correction: Visual steering correction (positive = turn right)
        """
        self._init()
        speed = max(0, min(100, abs(speed)))

        # Read encoder counts
        left_counts = abs(self._raven.get_motor_encoder(self._L))
        right_counts = abs(self._raven.get_motor_encoder(self._R))

        # Encoder balancing: keep both wheels turning the same amount
        # If left > right, slow left down (or speed up right)
        encoder_diff = left_counts - right_counts  # positive = left ahead
        encoder_correction = encoder_diff * 0.1  # Moderate gain for continuous driving
        encoder_correction = max(-15, min(15, encoder_correction))

        # Combine: encoder balancing + visual steering
        # Positive steering = turn right = slow right
        left_speed = speed - encoder_correction - steering_correction
        right_speed = speed + encoder_correction + steering_correction

        # Clamp speeds
        left_speed = max(0, min(100, left_speed))
        right_speed = max(0, min(100, right_speed))

        # Apply motor speeds
        self._raven.set_motor_speed_factor(self._L, left_speed, reverse=True)
        self._raven.set_motor_speed_factor(self._R, right_speed, reverse=False)

        return left_speed, right_speed, encoder_diff

    def turn(self, deg):
        """Turn by degrees. Positive=CCW, negative=CW. Returns actual."""
        if deg == 0: return 0.0
        self._init()
        if self._raven is None:
            raise RuntimeError("Motor initialization failed - Raven is None")

        time.sleep(0.1)  # Brief stabilization

        self._raven.set_motor_encoder(self._L, 0)
        self._raven.set_motor_encoder(self._R, 0)
        cw = deg < 0
        target = abs(deg)

        # Get initial heading
        last_h = self._heading()
        cum = 0.0

        # Start motors
        if cw:
            self._raven.set_motor_speed_factor(self._L, TURN_MAX_SPEED, reverse=True)
            self._raven.set_motor_speed_factor(self._R, TURN_MAX_SPEED, reverse=True)
        else:
            self._raven.set_motor_speed_factor(self._L, TURN_MAX_SPEED, reverse=False)
            self._raven.set_motor_speed_factor(self._R, TURN_MAX_SPEED, reverse=False)

        time.sleep(0.1)  # Brief motor start

        start_time = time.time()
        max_time = 10.0

        # Main turn loop - stay at high speed until close to target
        while abs(cum) < target - 5:
            elapsed = time.time() - start_time
            if elapsed > max_time:
                self._stop()
                raise RuntimeError(f"Turn timeout after {elapsed:.1f}s")

            cur = self._heading()
            cum += self._rotation(last_h, cur)
            last_h = cur

            # Only slow down in last 15 degrees
            err = target - abs(cum)
            if err < 15:
                spd = max(TURN_MIN_SPEED, min(TURN_MAX_SPEED, err * 2.5))
            else:
                spd = TURN_MAX_SPEED

            # Encoder balance correction
            lc, rc = abs(self._raven.get_motor_encoder(self._L)), abs(self._raven.get_motor_encoder(self._R))
            cor = max(-5, min(5, (lc - rc) * 0.01))
            ls, rs = max(0, min(100, spd - cor)), max(0, min(100, spd + cor))

            if cw:
                self._raven.set_motor_speed_factor(self._L, ls, reverse=True)
                self._raven.set_motor_speed_factor(self._R, rs, reverse=True)
            else:
                self._raven.set_motor_speed_factor(self._L, ls, reverse=False)
                self._raven.set_motor_speed_factor(self._R, rs, reverse=False)
            time.sleep(0.005)

        self._stop()
        time.sleep(0.1)
        cur = self._heading()
        cum += self._rotation(last_h, cur)
        last_h = cur

        # Fine correction phase - quick pulses to hit exact angle
        CORR_SPEED, TOL, MAX_ATT = 12, 1.5, 4
        for _ in range(MAX_ATT):
            cur = self._heading()
            cum += self._rotation(last_h, cur)
            last_h = cur
            err = target - abs(cum)
            if abs(err) <= TOL:
                break
            # Pulse duration based on error size
            pulse_time = min(0.08, max(0.03, abs(err) * 0.01))
            corr_cw = cw if err > 0 else not cw
            if corr_cw:
                self._raven.set_motor_speed_factor(self._L, CORR_SPEED, reverse=True)
                self._raven.set_motor_speed_factor(self._R, CORR_SPEED, reverse=True)
            else:
                self._raven.set_motor_speed_factor(self._L, CORR_SPEED, reverse=False)
                self._raven.set_motor_speed_factor(self._R, CORR_SPEED, reverse=False)
            time.sleep(pulse_time)
            self._stop()
            time.sleep(0.08)

        cur = self._heading()
        cum += self._rotation(last_h, cur)
        return cum if not cw else -abs(cum)

    def move(self, inches):
        """Move by inches. Positive=forward, negative=backward. Returns actual.
        Uses encoder-balanced acceleration and IMU heading hold to drive straight."""
        if inches == 0: return 0.0
        self._init()
        if self._raven is None:
            raise RuntimeError("Motor initialization failed - Raven is None")

        fwd = inches > 0
        target = abs(inches) * COUNTS_PER_INCH

        # Reset encoders
        self._raven.set_motor_encoder(self._L, 0)
        self._raven.set_motor_encoder(self._R, 0)

        # Record starting heading for IMU-based correction
        start_heading = self._heading()

        max_time = 10.0
        start_time = time.time()
        loop_count = 0

        # Start at low speed - will ramp up with encoder balancing
        base_speed = MOVE_MIN_SPEED

        while True:
            loop_count += 1
            elapsed = time.time() - start_time

            if elapsed > max_time:
                self._stop()
                raise RuntimeError(f"Movement timeout")

            lc, rc = abs(self._raven.get_motor_encoder(self._L)), abs(self._raven.get_motor_encoder(self._R))
            avg = (lc + rc) / 2

            if avg >= target:
                break

            # Distance-based speed - ramp up quickly, GRADUAL slowdown to avoid tipping
            remaining_inches = (target - avg) / COUNTS_PER_INCH
            traveled_inches = avg / COUNTS_PER_INCH

            if traveled_inches < 3:
                # Ramp up over first 3 inches
                ramp = traveled_inches / 3.0
                base_speed = MOVE_MIN_SPEED + (MOVE_MAX_SPEED - MOVE_MIN_SPEED) * ramp
            elif remaining_inches > 12:
                # Cruise at max speed
                base_speed = MOVE_MAX_SPEED
            else:
                # Gradual slowdown over last 12 inches (not 6) to avoid tipping
                # Linear from MOVE_MAX_SPEED at 12" to MOVE_MIN_SPEED at 0"
                slow_ratio = remaining_inches / 12.0
                base_speed = MOVE_MIN_SPEED + (MOVE_MAX_SPEED - MOVE_MIN_SPEED) * slow_ratio

            # ENCODER BALANCING: keep both wheels turning the same amount
            # This is the key fix - aggressive correction based on encoder difference
            encoder_diff = lc - rc  # positive = left ahead, need to slow left
            encoder_cor = encoder_diff * 0.15  # Aggressive gain
            encoder_cor = max(-30, min(30, encoder_cor))

            # IMU HEADING correction: maintain starting heading
            current_heading = self._heading()
            heading_error = self._rotation(start_heading, current_heading)
            imu_cor = heading_error * 1.0
            imu_cor = max(-15, min(15, imu_cor))

            # Combined correction
            total_cor = encoder_cor + imu_cor

            # Apply correction: if left is ahead, slow left down
            ls = max(0, min(100, base_speed - total_cor))
            rs = max(0, min(100, base_speed + total_cor))

            if fwd:
                self._raven.set_motor_speed_factor(self._L, ls, reverse=True)
                self._raven.set_motor_speed_factor(self._R, rs, reverse=False)
            else:
                self._raven.set_motor_speed_factor(self._L, ls, reverse=False)
                self._raven.set_motor_speed_factor(self._R, rs, reverse=True)

            time.sleep(0.005)  # Fast loop for responsive correction

        self._stop()
        lc, rc = abs(self._raven.get_motor_encoder(self._L)), abs(self._raven.get_motor_encoder(self._R))
        final_heading = self._heading()
        heading_drift = self._rotation(start_heading, final_heading)
        actual = ((lc + rc) / 2) / COUNTS_PER_INCH
        print(f"[MOTOR] {actual:.1f}in | L:{lc} R:{rc} diff:{lc-rc:+d} | drift:{heading_drift:+.1f}°")
        return actual if fwd else -actual
