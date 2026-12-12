"""
utils/fps.py
------------
Simple FPS counter. Call tick() once per frame, then read .fps.

It smooths the time between frames (not 1/time). Smoothing 1/time gives a
wrong, too-high number when fast and slow frames alternate, which is exactly
what happens when detection runs only on every N-th frame.
"""

import time


class FPSCounter:
    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing  # closer to 1 = smoother number
        self.fps = 0.0              # smoothed, for the on-screen display
        self.frames = 0             # frames counted since the first tick
        self._avg_dt = None
        self._first = None
        self._last = None

    def tick(self):
        now = time.perf_counter()
        if self._last is None:
            self._first = now
        else:
            dt = now - self._last
            if dt > 0:
                if self._avg_dt is None:
                    self._avg_dt = dt
                else:
                    self._avg_dt = self.smoothing * self._avg_dt + (1 - self.smoothing) * dt
                self.fps = 1.0 / self._avg_dt
            self.frames += 1
        self._last = now
        return self.fps

    @property
    def average_fps(self):
        """Real average over the whole run: frames / elapsed time."""
        if not self.frames or self._last == self._first:
            return 0.0
        return self.frames / (self._last - self._first)
