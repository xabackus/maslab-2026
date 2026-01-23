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
