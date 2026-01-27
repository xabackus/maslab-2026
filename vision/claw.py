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
            time.sleep(0.1)  # Let Raven initialize
            # Set initial position directly (don't call self.open() to avoid recursion)
            self._pos = CLAW_OPEN_POSITION
            print(f"[CLAW DEBUG] Setting initial position to {self._pos} (OPEN)")
            self._raven.set_servo_position(self._ch, self._pos)
            time.sleep(0.2)  # Wait for servo to move
            print(f"[CLAW DEBUG] Raven initialized, servo set to {self._pos}")

    @property
    def position(self): return self._pos

    @property
    def reach_inches(self): return CLAW_REACH_INCHES

    def set_position(self, deg):
        self._init()
        self._pos = max(-90, min(90, deg))
        self._raven.set_servo_position(self._ch, self._pos)
        time.sleep(0.2)  # Wait for servo to move

    def open(self):
        self._init()
        self._pos = CLAW_OPEN_POSITION
        print(f"[CLAW DEBUG] OPEN: Setting servo CH{self._ch} to position {self._pos} (config says OPEN={CLAW_OPEN_POSITION})")
        self._raven.set_servo_position(self._ch, self._pos)
        time.sleep(0.2)  # Wait for servo to move
        print(f"[CLAW DEBUG] OPEN: Command sent, waited 0.2s")

    def close(self):
        self._init()
        self._pos = CLAW_CLOSE_POSITION
        print(f"[CLAW DEBUG] CLOSE: Setting servo CH{self._ch} to position {self._pos} (config says CLOSE={CLAW_CLOSE_POSITION})")
        print(f"[CLAW DEBUG] CLOSE: Raven initialized={self._raven is not None}, current pos={self.position}")
        self._raven.set_servo_position(self._ch, self._pos)
        time.sleep(0.2)  # Wait for servo to move
        print(f"[CLAW DEBUG] CLOSE: Command sent, waited 0.2s, new pos={self.position}")

    def grab(self, delay=0.5):
        self.open()
        time.sleep(delay)
        self.close()
        time.sleep(delay)

    def release(self, delay=0.5):
        self.open()
        time.sleep(delay)
