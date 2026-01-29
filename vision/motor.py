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
                    LIFT_STEPS, LIFT_STEP_DELAY, LIFT_DISTANCE_CM)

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
        """Drive forward continuously with encoder and visual correction.
        
        Combines encoder-based heading correction with visual steering correction.
        Continuously drives forward (doesn't stop until stop() is called).
        
        Args:
            speed: Base forward speed (0-100)
            steering_correction: Visual steering correction (positive = turn right)
        """
        self._init()
        speed = max(0, min(100, abs(speed)))
        
        # Read encoder counts
        left_counts = abs(self._raven.get_motor_encoder(self._L))
        right_counts = abs(self._raven.get_motor_encoder(self._R))
        
        # Encoder-based drift correction
        # If right > left, robot drifted CCW, speed up left (positive correction)
        # If left > right, robot drifted CW, speed up right (negative correction)
        encoder_diff = right_counts - left_counts
        encoder_correction = encoder_diff * HEADING_KP
        # When visual steering is active, use smaller encoder correction limit (±3)
        # to prevent excessive corrections that cause oscillation (matches Xander's approach)
        encoder_correction = max(-3, min(3, encoder_correction))  # Reduced limit for visual steering
        
        # Combine: visual steering + encoder correction
        # Positive steering = turn right = speed up left, slow right
        # Negative steering = turn left = slow left, speed up right
        left_speed = speed + encoder_correction - steering_correction
        right_speed = speed - encoder_correction + steering_correction
        
        # Clamp speeds
        left_speed = max(0, min(100, left_speed))
        right_speed = max(0, min(100, right_speed))
        
        # Apply motor speeds (forward = reverse=True for left, reverse=False for right)
        self._raven.set_motor_speed_factor(self._L, left_speed, reverse=True)
        self._raven.set_motor_speed_factor(self._R, right_speed, reverse=False)
        
        # Return actual speeds and encoder_diff for logging/analysis
        return left_speed, right_speed, encoder_diff

    def turn(self, deg):
        """Turn by degrees. Positive=CCW, negative=CW. Returns actual."""
        if deg == 0: return 0.0
        print(f"[MOTOR DEBUG] turn({deg:.1f}deg) - Initializing...")
        self._init()
        if self._raven is None:
            raise RuntimeError("Motor initialization failed - Raven is None")
        print(f"[MOTOR DEBUG] Raven initialized, setting up turn...")
        
        # Extended delay before starting turn - critical after servo operations
        print(f"[MOTOR DEBUG] Waiting for Raven board to stabilize...")
        time.sleep(0.3)
        
        self._raven.set_motor_encoder(self._L, 0)
        self._raven.set_motor_encoder(self._R, 0)
        cw = deg < 0
        target = abs(deg)
        print(f"[MOTOR DEBUG] Target: {target:.1f} degrees ({'CW' if cw else 'CCW'})")
        
        # Get initial heading
        last_h = self._heading()
        cum = 0.0
        
        # Start motors with initial speed BEFORE entering loop
        initial_speed = TURN_MIN_SPEED + 5
        print(f"[MOTOR DEBUG] Starting turn with initial speed: {initial_speed}")
        if cw:
            self._raven.set_motor_speed_factor(self._L, initial_speed, reverse=True)
            self._raven.set_motor_speed_factor(self._R, initial_speed, reverse=True)
        else:
            self._raven.set_motor_speed_factor(self._L, initial_speed, reverse=False)
            self._raven.set_motor_speed_factor(self._R, initial_speed, reverse=False)
        
        # Give motors time to start moving
        print(f"[MOTOR DEBUG] Waiting for motors to start turning...")
        time.sleep(0.4)
        
        loop_count = 0
        start_time = time.time()
        max_time = 15.0  # Safety timeout for turns

        while abs(cum) < target - 2:  # Stop closer to target for tighter precision
            loop_count += 1
            elapsed = time.time() - start_time
            
            # Safety timeout check
            if elapsed > max_time:
                print(f"[MOTOR DEBUG] Turn TIMEOUT after {elapsed:.1f}s")
                self._stop()
                raise RuntimeError(f"Turn timeout after {elapsed:.1f}s")
            
            # Debug output every 100 loops
            if loop_count % 100 == 0:
                print(f"[MOTOR DEBUG] Turn loop {loop_count}: cum={cum:.1f}/{target:.1f}deg, elapsed={elapsed:.1f}s")
            cur = self._heading()
            cum += self._rotation(last_h, cur)
            last_h = cur
            err = target - abs(cum)
            spd = max(TURN_MIN_SPEED, min(TURN_MAX_SPEED, err))
            lc, rc = abs(self._raven.get_motor_encoder(self._L)), abs(self._raven.get_motor_encoder(self._R))
            cor = max(-5, min(5, (lc - rc) * 0.01))
            ls, rs = max(0, min(100, spd - cor)), max(0, min(100, spd + cor))
            if cw:
                self._raven.set_motor_speed_factor(self._L, ls, reverse=True)
                self._raven.set_motor_speed_factor(self._R, rs, reverse=True)
            else:
                self._raven.set_motor_speed_factor(self._L, ls, reverse=False)
                self._raven.set_motor_speed_factor(self._R, rs, reverse=False)
            time.sleep(0.01)

        self._stop()
        time.sleep(0.3)
        cur = self._heading()
        cum += self._rotation(last_h, cur)
        last_h = cur

        # Fine correction phase - small pulses to hit exact angle
        CORR_SPEED, TOL, MAX_ATT = 8, 1.0, 5  # Tighter 1° tolerance, more attempts
        for _ in range(MAX_ATT):
            cur = self._heading()
            cum += self._rotation(last_h, cur)
            last_h = cur
            err = target - abs(cum)
            if abs(err) <= TOL: break
            corr_cw = cw if err > 0 else not cw
            if corr_cw:
                self._raven.set_motor_speed_factor(self._L, CORR_SPEED, reverse=True)
                self._raven.set_motor_speed_factor(self._R, CORR_SPEED, reverse=True)
            else:
                self._raven.set_motor_speed_factor(self._L, CORR_SPEED, reverse=False)
                self._raven.set_motor_speed_factor(self._R, CORR_SPEED, reverse=False)
            time.sleep(0.05)
            self._stop()
            time.sleep(0.2)

        cur = self._heading()
        cum += self._rotation(last_h, cur)
        return cum if not cw else -abs(cum)

    def move(self, inches):
        """Move by inches. Positive=forward, negative=backward. Returns actual.
        Uses both encoder matching AND IMU heading hold to drive straight."""
        if inches == 0: return 0.0
        print(f"[MOTOR] move({inches:.1f}in)")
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
        print(f"[MOTOR] Target: {abs(inches):.1f}in ({target:.0f} counts), start heading: {start_heading:.1f}°")

        time.sleep(0.3)

        # Start motors
        initial_speed = MOVE_MIN_SPEED + 5
        if fwd:
            self._raven.set_motor_speed_factor(self._L, initial_speed, reverse=True)
            self._raven.set_motor_speed_factor(self._R, initial_speed, reverse=False)
        else:
            self._raven.set_motor_speed_factor(self._L, initial_speed, reverse=False)
            self._raven.set_motor_speed_factor(self._R, initial_speed, reverse=True)

        time.sleep(0.4)

        # Check initial encoder reading
        lc_start = abs(self._raven.get_motor_encoder(self._L))
        rc_start = abs(self._raven.get_motor_encoder(self._R))

        max_time = 10.0
        start_time = time.time()
        loop_count = 0
        last_avg = 0
        stuck_count = 0

        # Heading correction gain (stronger than encoder-only)
        HEADING_CORRECTION_KP = 0.5  # degrees -> speed adjustment

        while True:
            loop_count += 1
            elapsed = time.time() - start_time

            if elapsed > max_time:
                print(f"[MOTOR] TIMEOUT after {elapsed:.1f}s")
                self._stop()
                raise RuntimeError(f"Movement timeout")

            lc, rc = abs(self._raven.get_motor_encoder(self._L)), abs(self._raven.get_motor_encoder(self._R))
            avg = (lc + rc) / 2

            # Stuck detection
            if abs(avg - last_avg) < 1 and elapsed > 0.8:
                stuck_count += 1
                if stuck_count > 30:
                    print(f"[MOTOR] STUCK - L:{lc}, R:{rc}")
                    restart_speed = min(50, MOVE_MAX_SPEED)
                    if fwd:
                        self._raven.set_motor_speed_factor(self._L, restart_speed, reverse=True)
                        self._raven.set_motor_speed_factor(self._R, restart_speed, reverse=False)
                    else:
                        self._raven.set_motor_speed_factor(self._L, restart_speed, reverse=False)
                        self._raven.set_motor_speed_factor(self._R, restart_speed, reverse=True)
                    time.sleep(0.3)
                    lc_check = abs(self._raven.get_motor_encoder(self._L))
                    rc_check = abs(self._raven.get_motor_encoder(self._R))
                    if lc_check == lc and rc_check == rc:
                        self._stop()
                        raise RuntimeError(f"Motors stuck")
                    stuck_count = 0
            else:
                stuck_count = 0

            last_avg = avg

            if avg >= target:
                break

            # Distance-based speed - drive fast until close to target
            err = (target - avg) / COUNTS_PER_INCH
            spd = max(MOVE_MIN_SPEED, min(MOVE_MAX_SPEED, err * 4.0))

            # ENCODER correction: if right went more, speed up left
            encoder_diff = rc - lc
            encoder_cor = encoder_diff * HEADING_KP
            encoder_cor = max(-5, min(5, encoder_cor))  # Limit encoder correction

            # IMU HEADING correction: maintain starting heading
            current_heading = self._heading()
            heading_error = self._rotation(start_heading, current_heading)  # + = drifted CCW
            imu_cor = heading_error * HEADING_CORRECTION_KP
            imu_cor = max(-10, min(10, imu_cor))  # Limit IMU correction

            # Combined correction (both methods reinforce each other)
            total_cor = encoder_cor + imu_cor
            ls = max(0, min(100, spd + total_cor))
            rs = max(0, min(100, spd - total_cor))

            # Log every 50 loops
            if loop_count % 50 == 0:
                print(f"[MOTOR] L:{lc} R:{rc} diff:{encoder_diff:+d} | heading:{current_heading:.1f}° err:{heading_error:+.1f}° | spd:{spd:.0f} L:{ls:.0f} R:{rs:.0f}")

            if fwd:
                self._raven.set_motor_speed_factor(self._L, ls, reverse=True)
                self._raven.set_motor_speed_factor(self._R, rs, reverse=False)
            else:
                self._raven.set_motor_speed_factor(self._L, ls, reverse=False)
                self._raven.set_motor_speed_factor(self._R, rs, reverse=True)
            time.sleep(0.01)

        self._stop()
        lc, rc = abs(self._raven.get_motor_encoder(self._L)), abs(self._raven.get_motor_encoder(self._R))
        final_heading = self._heading()
        heading_drift = self._rotation(start_heading, final_heading)
        actual = ((lc + rc) / 2) / COUNTS_PER_INCH
        print(f"[MOTOR] Done: {actual:.1f}in | L:{lc} R:{rc} diff:{rc-lc:+d} | heading drift:{heading_drift:+.1f}°")
        return actual if fwd else -actual
