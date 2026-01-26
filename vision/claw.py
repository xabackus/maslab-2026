"""Claw servo control"""
import time
from raven import Raven
from config import CLAW_OPEN_POSITION, CLAW_CLOSE_POSITION, CLAW_REACH_INCHES

class Claw:
    def _init(self):
        if self._raven is None:
            self._raven = Raven()
            time.sleep(0.1)  # Let Raven initialize
            # Set initial position directly (don't call self.open() to avoid recursion)
            self._pos = CLAW_OPEN_POSITION
            self._raven.set_servo_position(self._ch, self._pos)
            time.sleep(0.2)  # Wait for servo to move
        def _init(self):
            if self._raven is None:
                self._raven = Raven()
                self.open()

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
        self._raven.set_servo_position(self._ch, self._pos)
        time.sleep(0.2)  # Wait for servo to move
        
    def close(self):
        self._init()
        self._pos = CLAW_CLOSE_POSITION
        self._raven.set_servo_position(self._ch, self._pos)
        time.sleep(0.2)  # Wait for servo to move

    def grab(self, delay=0.5):
        self.open()
        time.sleep(delay)
        self.close()
        time.sleep(delay)

    def release(self, delay=0.5):
        self.open()
        time.sleep(delay)
