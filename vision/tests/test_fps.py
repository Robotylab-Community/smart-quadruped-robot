import unittest
from unittest import mock

from utils.fps import FPSCounter


class FPSTest(unittest.TestCase):
    def run_ticks(self, frame_times):
        counter = FPSCounter()
        clock = [0.0]
        with mock.patch("utils.fps.time.perf_counter", side_effect=lambda: clock[0]):
            counter.tick()
            for dt in frame_times:
                clock[0] += dt
                counter.tick()
        return counter

    def test_steady_30_fps(self):
        counter = self.run_ticks([1 / 30.0] * 100)
        self.assertAlmostEqual(counter.fps, 30.0, places=3)
        self.assertAlmostEqual(counter.average_fps, 30.0, places=3)

    def test_alternating_fast_and_slow_frames(self):
        # One 1 ms frame, one 99 ms frame: 2 frames per 0.1 s = 20 FPS.
        # The old code (smoothing 1/dt) showed hundreds of FPS here.
        counter = self.run_ticks([0.001, 0.099] * 100)
        self.assertAlmostEqual(counter.average_fps, 20.0, places=3)
        self.assertLess(abs(counter.fps - 20.0), 3.0)

    def test_no_frames(self):
        self.assertEqual(FPSCounter().average_fps, 0.0)


if __name__ == "__main__":
    unittest.main()
