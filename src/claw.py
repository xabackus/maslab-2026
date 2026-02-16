"""Claw servo control"""
import time
from raven import Raven
from config import CLAW_OPEN_POSITION, CLAW_CLOSE_POSITION, CLAW_REACH_INCHES

class Claw:
    def __init__(self):
        self._raven = None
        self._ch = Raven.ServoChannel.CH4
        self._pos = CLAW_OPEN_POSITION
        print(f"[CLAW DEBUG] Initialized - OPEN={CLAW_OPEN_POSITION}, CLOSE={CLAW_CLOSE_POSITION}, CH={self._ch}")

    def _init(self):
        if self._raven is None:
            print("[CLAW DEBUG] Initializing Raven...")
            self._raven = Raven()
            time.sleep(0.1)  # Let Raven hardware initialize
            # Set initial position (open)
            self._pos = CLAW_OPEN_POSITION
            print(f"[CLAW DEBUG] Setting initial position to {self._pos} (OPEN)")
            self._raven.set_servo_position(self._ch, self._pos)
            time.sleep(0.3)  # Wait for servo to move to initial position
            print(f"[CLAW DEBUG] Raven initialized, servo set to {self._pos}")

    @property
    def position(self): return self._pos

    @property
    def reach_inches(self): return CLAW_REACH_INCHES

    def set_position(self, deg):
        self._init()
        self._pos = max(-90, min(90, deg))
        print(f"[CLAW DEBUG] set_position: Setting to {self._pos}")
        self._raven.set_servo_position(self._ch, self._pos)
        time.sleep(0.3)  # Wait for servo to complete movement

    def open(self):
        self._init()
        old_pos = self._pos
        self._pos = CLAW_OPEN_POSITION
        print(f"[CLAW DEBUG] OPEN: Moving from {old_pos} to {self._pos}")
        self._raven.set_servo_position(self._ch, self._pos)
        # Servo needs time to physically move - longer delay for larger movements
        move_time = 0.3 if abs(old_pos - self._pos) > 10 else 0.2
        time.sleep(move_time)
        print(f"[CLAW DEBUG] OPEN: Completed, waited {move_time}s")

    def close(self):
        self._init()
        old_pos = self._pos
        self._pos = CLAW_CLOSE_POSITION
        print(f"[CLAW DEBUG] CLOSE: Moving from {old_pos} to {self._pos}")
        print(f"[CLAW DEBUG] CLOSE: Raven initialized={self._raven is not None}")
        self._raven.set_servo_position(self._ch, self._pos)
        # Servo needs time to physically move - longer delay for larger movements
        move_time = 0.3 if abs(old_pos - self._pos) > 10 else 0.2
        time.sleep(move_time)
        # Extended recovery delay to let power supply stabilize after high current draw
        # Closing the claw draws significant current - need time for voltage to recover
        time.sleep(0.4)
        print(f"[CLAW DEBUG] CLOSE: Completed, waited {move_time}s, new pos={self.position}")

    def grab(self, delay=0.5):
        self.open()
        time.sleep(delay)
        self.close()
        # Extended delay after closing to ensure power supply recovery
        time.sleep(delay + 0.3)

    def release(self, delay=0.5):
        self.open()
        time.sleep(delay)
