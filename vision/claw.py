"""Claw servo control"""
import time
from raven import Raven
from config import CLAW_OPEN_POSITION, CLAW_CLOSE_POSITION, CLAW_REACH_INCHES

class Claw:
    def __init__(self):
        self._raven = None
        self._ch = Raven.ServoChannel.CH4
        self._pos = CLAW_OPEN_POSITION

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

    def open(self):
        self._init()
        self._pos = CLAW_OPEN_POSITION
        self._raven.set_servo_position(self._ch, self._pos)

    def close(self):
        self._init()
        self._pos = CLAW_CLOSE_POSITION
        self._raven.set_servo_position(self._ch, self._pos)

    def grab(self, delay=0.5):
        self.open()
        time.sleep(delay)
        self.close()
        time.sleep(delay)

    def release(self, delay=0.5):
        self.open()
        time.sleep(delay)
