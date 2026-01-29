"""
Loads constants from log.txt and configures the model.

All tunable constants are loaded from log.txt. Defaults here are fallbacks
if log.txt is missing a value. Keep defaults in sync with log.txt!
"""

import numpy as np
from pathlib import Path

LOG_FILE = Path(__file__).parent / 'log.txt'


def load_log():
    """Load constants from log.txt."""
    constants = {}
    if LOG_FILE.exists():
        with open(LOG_FILE, 'r') as f:
            for line in f:
                line = line.strip()
                if '=' in line and not line.startswith('#'):
                    key, val = line.split('=', 1)
                    key = key.strip()
                    val = val.split('#')[0].strip()
                    try:
                        constants[key] = float(val) if '.' in val else int(val)
                    except ValueError:
                        constants[key] = val
    return constants


_log = load_log()

# =============================================================================
# CAMERA CONFIGURATION
# =============================================================================
FRAME_WIDTH = _log.get('FRAME_WIDTH', 640)
FRAME_HEIGHT = _log.get('FRAME_HEIGHT', 480)
FRAME_RATE = _log.get('FRAME_RATE', 30)
CAMERA_HEIGHT_CM = _log.get('CAMERA_HEIGHT_CM', 51)
ANGLE = _log.get('angle_with_x', 58.5)  # Camera tilt angle from horizontal (degrees)

# =============================================================================
# DEPTH SENSOR LIMITS
# =============================================================================
MIN_DEPTH_M = _log.get('MIN_DEPTH_M', 0.2)
MAX_DEPTH_M = _log.get('MAX_DEPTH_M', 3.0)

# =============================================================================
# YOLO OBJECT CLASSES
# =============================================================================
YOLO_CLASSES = {
    0: 'red_zone',
    1: 'green_zone',
    2: 'yellow_zone',
    3: 'robot',
    4: 'red_can',
    5: 'green_can',
    6: 'yellow_can',
}

# Colors for drawing (BGR format)
COLORS = {
    'red_zone': (0, 0, 180),
    'green_zone': (0, 180, 0),
    'yellow_zone': (0, 180, 180),
    'robot': (255, 0, 255),
    'red_can': (0, 0, 255),
    'green_can': (0, 255, 0),
    'yellow_can': (0, 255, 255),
    'blue_boundary': (255, 100, 0),
}

# =============================================================================
# BLUE BOUNDARY HSV (only thing detected via HSV, not YOLO)
# =============================================================================
HSV_BLUE = {
    'lower': np.array([
        _log.get('BLUE_H_MIN', 90),
        _log.get('BLUE_S_MIN', 100),
        _log.get('BLUE_V_MIN', 100)
    ]),
    'upper': np.array([
        _log.get('BLUE_H_MAX', 120),
        _log.get('BLUE_S_MAX', 255),
        _log.get('BLUE_V_MAX', 255)
    ]),
}
BLUE_MIN_AREA = _log.get('BLUE_MIN_AREA', 300)
BLUE_MIN_ELONGATION = _log.get('BLUE_MIN_ELONGATION', 3.0)
BLUE_SAFETY_DISTANCE_M = _log.get('BLUE_SAFETY_DISTANCE_M', 0.3)
BLUE_CROSSING_MARGIN_INCHES = _log.get('BLUE_CROSSING_MARGIN_INCHES', 12.0)

# =============================================================================
# MODEL PATH
# =============================================================================
MODEL_PATH = Path(__file__).parent / 'best.pt'

# =============================================================================
# MOTOR CONFIGURATION
# =============================================================================
WHEEL_DIAMETER_INCHES = _log.get('WHEEL_DIAMETER_INCHES', 3.875)
ENCODER_COUNTS_PER_REV = _log.get('ENCODER_COUNTS_PER_REV', 3200)
TURN_MAX_SPEED = _log.get('TURN_MAX_SPEED', 40)
TURN_MIN_SPEED = _log.get('TURN_MIN_SPEED', 10)
MOVE_MAX_SPEED = _log.get('MOVE_MAX_SPEED', 80)
MOVE_MIN_SPEED = _log.get('MOVE_MIN_SPEED', 15)
HEADING_KP = _log.get('HEADING_KP', 0.02)

# =============================================================================
# CLAW CONFIGURATION
# =============================================================================
CLAW_OPEN_POSITION = _log.get('CLAW_OPEN_POSITION', -27)
CLAW_CLOSE_POSITION = _log.get('CLAW_CLOSE_POSITION', 80)
CLAW_REACH_INCHES = _log.get('CLAW_REACH_INCHES', 8)

# =============================================================================
# LIFT STEPPER CONFIGURATION (CH5 powers Adafruit HAT, stepper1 = M1/M2)
# =============================================================================
# Lead screw calibration (T8 lead screw)
LEAD_SCREW_CM_PER_REV = _log.get('LEAD_SCREW_CM_PER_REV', 0.8)  # T8 = 8mm = 0.8cm per turn
STEPPER_STEPS_PER_REV = _log.get('STEPPER_STEPS_PER_REV', 200)  # Standard stepper = 200 steps/rev

# Height settings (in cm)
LIFT_START_HEIGHT_CM = _log.get('LIFT_START_HEIGHT_CM', 5.3)    # Claw height when down
LIFT_CAN_HEIGHT_CM = _log.get('LIFT_CAN_HEIGHT_CM', 12.3)       # Claw height needed to clear can
LIFT_MARGIN_CM = _log.get('LIFT_MARGIN_CM', 1.0)                # Extra margin for safety

# Calculate lift distance and steps
LIFT_DISTANCE_CM = (LIFT_CAN_HEIGHT_CM - LIFT_START_HEIGHT_CM) + LIFT_MARGIN_CM  # 7.0 + 1.0 = 8.0cm

def cm_to_steps(dist_cm):
    """Convert cm to stepper steps based on lead screw calibration."""
    if dist_cm <= 0:
        return 0
    revolutions = dist_cm / LEAD_SCREW_CM_PER_REV
    return int(revolutions * STEPPER_STEPS_PER_REV)

# Calculate steps from physical parameters (or override from log.txt)
LIFT_STEPS_CALCULATED = cm_to_steps(LIFT_DISTANCE_CM)  # 8.0cm / 0.8 * 200 = 2000 steps
LIFT_STEPS = _log.get('LIFT_STEPS', LIFT_STEPS_CALCULATED)  # Allow override from log.txt

LIFT_STEP_DELAY = _log.get('LIFT_STEP_DELAY', 0.003)  # Fast! 0.003s = 6s for 2000 steps
CAN_HEIGHT_INCHES = _log.get('CAN_HEIGHT_INCHES', 4.5)

# =============================================================================
# APPROACH THRESHOLDS
# =============================================================================
BLIND_SPOT_DEPTH_CM = _log.get('BLIND_SPOT_DEPTH_CM', 35.0)  # Camera can't see closer
FAST_APPROACH_THRESHOLD_CM = _log.get('FAST_APPROACH_THRESHOLD_CM', 40.0)  # Fast when >40cm
SLOW_APPROACH_SPEED = _log.get('SLOW_APPROACH_SPEED', 20)  # Speed when close
FAST_APPROACH_SPEED = _log.get('FAST_APPROACH_SPEED', 60)  # Speed when far
BLIND_DRIVE_SPEED = _log.get('BLIND_DRIVE_SPEED', 15)  # Speed during blind drive

# =============================================================================
# BLIND DRIVE CONFIGURATION
# =============================================================================
LOST_CAN_BLIND_DRIVE_INCHES = _log.get('LOST_CAN_BLIND_DRIVE_INCHES', 7.48)  # Proven value

# =============================================================================
# SEARCH AND SURVEY
# =============================================================================
FAST_START_INCHES = _log.get('FAST_START_INCHES', 30)  # Initial forward burst
SEARCH_FORWARD_INCHES = _log.get('SEARCH_FORWARD_INCHES', 15.0)  # Move forward if no can
SEARCH_FORWARD_INCHES_SUBSEQUENT = _log.get('SEARCH_FORWARD_INCHES_SUBSEQUENT', 6.0)  # Smaller for run 2+
SURVEY_ANGLE_DEG = _log.get('SURVEY_ANGLE_DEG', 15)  # Survey turn angle
MAX_CANS_TO_COLLECT = _log.get('MAX_CANS_TO_COLLECT', 3)  # Max cans before deposit
SEARCH_TIMEOUT_SEC = _log.get('SEARCH_TIMEOUT_SEC', 30)  # Give up searching after this

# =============================================================================
# BACKUP DISTANCES
# =============================================================================
BACKUP_AFTER_GRAB_INCHES = _log.get('BACKUP_AFTER_GRAB_INCHES', 10.0)
BACKUP_AFTER_DEPOSIT_INCHES = _log.get('BACKUP_AFTER_DEPOSIT_INCHES', 6.0)
STACK_BACKUP_INCHES = _log.get('STACK_BACKUP_INCHES', 10.0)

# =============================================================================
# DETECTION THRESHOLDS
# =============================================================================
MIN_CONFIDENCE = _log.get('MIN_CONFIDENCE', 0.50)
BBOX_MARGIN = _log.get('BBOX_MARGIN', 10)
MIN_CAN_HEIGHT_PX = _log.get('MIN_CAN_HEIGHT_PX', 50)
MAX_CAN_HEIGHT_PX = _log.get('MAX_CAN_HEIGHT_PX', 300)
CENTER_TOLERANCE_PX = _log.get('CENTER_TOLERANCE_PX', 30)

# =============================================================================
# VISUAL SERVOING PARAMETERS
# =============================================================================
STEERING_KP = _log.get('STEERING_KP', 0.15)
MAX_STEERING = _log.get('MAX_STEERING', 10)
GRAB_DISTANCE_INCHES = _log.get('GRAB_DISTANCE_INCHES', 5.0)
DRIVE_SPEED = _log.get('DRIVE_SPEED', 20)
MIN_DRIVE_SPEED = _log.get('MIN_DRIVE_SPEED', 12)

# =============================================================================
# APPROACH PARAMETERS
# =============================================================================
CAMERA_TO_FRONT_OFFSET_INCHES = _log.get('CAMERA_TO_FRONT_OFFSET_INCHES', 1.3)
APPROACH_CLOSE_THRESHOLD_INCHES = _log.get('APPROACH_CLOSE_THRESHOLD_INCHES', 12.0)
APPROACH_MAX_LOOPS = _log.get('APPROACH_MAX_LOOPS', 200)
APPROACH_MAX_LOST_FRAMES = _log.get('APPROACH_MAX_LOST_FRAMES', 5)
APPROACH_MAX_CONSECUTIVE_CAN_LOSS = _log.get('APPROACH_MAX_CONSECUTIVE_CAN_LOSS', 3)
BLIND_FINISH_MAX_DISTANCE_INCHES = _log.get('BLIND_FINISH_MAX_DISTANCE_INCHES', 20.0)

# =============================================================================
# MAIN SEQUENCE DISTANCE THRESHOLDS (legacy - mostly unused)
# =============================================================================
APPROACH_CAN_DISTANCE_INCHES = _log.get('APPROACH_CAN_DISTANCE_INCHES', 8.0)
APPROACH_CAN_MOVE_INCHES = _log.get('APPROACH_CAN_MOVE_INCHES', 4.0)
GRAB_CAN_DISTANCE_INCHES = _log.get('GRAB_CAN_DISTANCE_INCHES', 2.0)
FIND_ZONE_DISTANCE_INCHES = _log.get('FIND_ZONE_DISTANCE_INCHES', 2.0)
APPROACH_ZONE_DISTANCE_INCHES = _log.get('APPROACH_ZONE_DISTANCE_INCHES', 2.0)
RELEASE_CAN_DISTANCE_INCHES = _log.get('RELEASE_CAN_DISTANCE_INCHES', 2.0)
INITIAL_RUN_DISTANCE_INCHES = _log.get('INITIAL_RUN_DISTANCE_INCHES', 78.74)
INITIAL_RUN_SPEED = MOVE_MAX_SPEED  # Use maximum speed for initial run

# =============================================================================
# TIMING DELAYS (seconds)
# =============================================================================
MOTOR_STOP_DELAY = _log.get('MOTOR_STOP_DELAY', 0.2)
CLAW_OPERATION_DELAY = _log.get('CLAW_OPERATION_DELAY', 0.5)
MOTOR_RECOVERY_DELAY = _log.get('MOTOR_RECOVERY_DELAY', 0.5)
FRAME_PROCESS_DELAY = _log.get('FRAME_PROCESS_DELAY', 0.1)
TURN_SETTLE_DELAY = _log.get('TURN_SETTLE_DELAY', 0.3)

# =============================================================================
# DISPLAY SETTINGS
# =============================================================================
DISPLAY_WINDOW_NAME = _log.get('DISPLAY_WINDOW_NAME', 'MASLAB Autonomous')
SHOW_DEPTH_OVERLAY = bool(_log.get('SHOW_DEPTH_OVERLAY', 1))
