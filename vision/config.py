"""
Loads constants from log.txt and configures the model.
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

# Camera
FRAME_WIDTH = _log.get('FRAME_WIDTH', 640)
FRAME_HEIGHT = _log.get('FRAME_HEIGHT', 480)
FRAME_RATE = _log.get('FRAME_RATE', 30)
CAMERA_HEIGHT_CM = _log.get('CAMERA_HEIGHT_CM', 51)
ANGLE = _log.get('angle_with_x', 30)

# Depth
MIN_DEPTH_M = _log.get('MIN_DEPTH_M', 0.2)
MAX_DEPTH_M = _log.get('MAX_DEPTH_M', 3.0)

# YOLO object classes 
YOLO_CLASSES = {
    0: 'red_zone',
    1: 'green_zone',
    2: 'yellow_zone',
    3: 'robot',
    4: 'red_can',
    5: 'green_can',
    6: 'yellow_can',
}

# Colors for drawing if necessary 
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

# HSV for blue boundary (only thing detected via HSV)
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

# Model path 
MODEL_PATH = Path(__file__).parent / 'best.pt'


# Motor configuration
WHEEL_DIAMETER_INCHES = _log.get('WHEEL_DIAMETER_INCHES', 3.875)
ENCODER_COUNTS_PER_REV = _log.get('ENCODER_COUNTS_PER_REV', 3200)
TURN_MAX_SPEED = _log.get('TURN_MAX_SPEED', 40)
TURN_MIN_SPEED = _log.get('TURN_MIN_SPEED', 10)
MOVE_MAX_SPEED = _log.get('MOVE_MAX_SPEED', 80)
MOVE_MIN_SPEED = _log.get('MOVE_MIN_SPEED', 15)
HEADING_KP = _log.get('HEADING_KP', 0.02)

# Claw configuration
CLAW_OPEN_POSITION = _log.get('CLAW_OPEN_POSITION', -27)
CLAW_CLOSE_POSITION = _log.get('CLAW_CLOSE_POSITION', 100)
CLAW_REACH_INCHES = _log.get('CLAW_REACH_INCHES', 12)

# Lift motor configuration (CH5 stepper for multi-can)
LIFT_SPEED = _log.get('LIFT_SPEED', 50)
LIFT_UP_DURATION = _log.get('LIFT_UP_DURATION', 1.5)
LIFT_DOWN_DURATION = _log.get('LIFT_DOWN_DURATION', 1.5)
CAN_HEIGHT_INCHES = _log.get('CAN_HEIGHT_INCHES', 4.5)

# Multi-can search strategy
FAST_START_INCHES = _log.get('FAST_START_INCHES', 30)
MAX_CANS_TO_COLLECT = _log.get('MAX_CANS_TO_COLLECT', 3)

# Detection thresholds 
MIN_CONFIDENCE = _log.get('MIN_CONFIDENCE', 0.50)
BBOX_MARGIN = _log.get('BBOX_MARGIN', 10)
MIN_CAN_HEIGHT_PX = _log.get('MIN_CAN_HEIGHT_PX', 50)
MAX_CAN_HEIGHT_PX = _log.get('MAX_CAN_HEIGHT_PX', 300)
CENTER_TOLERANCE_PX = _log.get('CENTER_TOLERANCE_PX', 100)

# Blue boundary safety
BLUE_SAFETY_DISTANCE_M = _log.get('BLUE_SAFETY_DISTANCE_M', 0.3)

SAFETY_DISTANCE_M = _log.get('BLUE_SAFETY_DISTANCE_M', 0.3)

# Visual servoing parameters
STEERING_KP = _log.get('STEERING_KP', 0.15)
MAX_STEERING = _log.get('MAX_STEERING', 10)
GRAB_DISTANCE_INCHES = _log.get('GRAB_DISTANCE_INCHES', 12)
DRIVE_SPEED = _log.get('DRIVE_SPEED', 20)
MIN_DRIVE_SPEED = _log.get('MIN_DRIVE_SPEED', 12)

# Approach parameters
CAMERA_TO_FRONT_OFFSET_INCHES = _log.get('CAMERA_TO_FRONT_OFFSET_INCHES', 1.3)
APPROACH_CLOSE_THRESHOLD_INCHES = _log.get('APPROACH_CLOSE_THRESHOLD_INCHES', 12.0)
APPROACH_MAX_LOOPS = _log.get('APPROACH_MAX_LOOPS', 200)
APPROACH_MAX_LOST_FRAMES = _log.get('APPROACH_MAX_LOST_FRAMES', 5)
APPROACH_MAX_CONSECUTIVE_CAN_LOSS = _log.get('APPROACH_MAX_CONSECUTIVE_CAN_LOSS', 3)
BLIND_FINISH_MAX_DISTANCE_INCHES = _log.get('BLIND_FINISH_MAX_DISTANCE_INCHES', 20.0)

# Main sequence distance thresholds (in inches)
APPROACH_CAN_DISTANCE_INCHES = _log.get('APPROACH_CAN_DISTANCE_INCHES', 8.0)
APPROACH_CAN_MOVE_INCHES = _log.get('APPROACH_CAN_MOVE_INCHES', 4.0)
GRAB_CAN_DISTANCE_INCHES = _log.get('GRAB_CAN_DISTANCE_INCHES', 2.0)
FIND_ZONE_DISTANCE_INCHES = _log.get('FIND_ZONE_DISTANCE_INCHES', 2.0)
APPROACH_ZONE_DISTANCE_INCHES = _log.get('APPROACH_ZONE_DISTANCE_INCHES', 2.0)
RELEASE_CAN_DISTANCE_INCHES = _log.get('RELEASE_CAN_DISTANCE_INCHES', 2.0)

# Initial movement
INITIAL_RUN_DISTANCE_INCHES = _log.get('INITIAL_RUN_DISTANCE_INCHES', 78.74)
INITIAL_RUN_SPEED = MOVE_MAX_SPEED  # Use maximum speed for initial run

# Timing delays (in seconds)
MOTOR_STOP_DELAY = _log.get('MOTOR_STOP_DELAY', 0.2)
CLAW_OPERATION_DELAY = _log.get('CLAW_OPERATION_DELAY', 0.5)
MOTOR_RECOVERY_DELAY = _log.get('MOTOR_RECOVERY_DELAY', 0.5)
FRAME_PROCESS_DELAY = _log.get('FRAME_PROCESS_DELAY', 0.1)
TURN_SETTLE_DELAY = _log.get('TURN_SETTLE_DELAY', 0.3)

# Frame display settings
DISPLAY_WINDOW_NAME = _log.get('DISPLAY_WINDOW_NAME', 'MASLAB Autonomous')
SHOW_DEPTH_OVERLAY = bool(_log.get('SHOW_DEPTH_OVERLAY', 1))
