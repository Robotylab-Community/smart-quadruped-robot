"""
utils/fps.py
------------
Simple FPS counter. Call tick() once per frame, then read .fps.
"""

import time


class FPSCounter:
    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing  # closer to 1 = smoother number
        self.fps = 0.0
        self._last = None

    def tick(self):
        now = time.time()
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                current = 1.0 / dt
                if self.fps == 0.0:
                    self.fps = current
                else:
                    self.fps = self.smoothing * self.fps + (1 - self.smoothing) * current
        self._last = now
        return self.fps
