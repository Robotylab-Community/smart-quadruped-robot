import os
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

from camera import CameraError, CameraManager, ThreadedCamera


def make_video(path, frames=5, size=(160, 120), fps=100):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), i * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()


class VideoFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "test.avi")
        make_video(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def read_all(self, cam, limit=50):
        frames = []
        for _ in range(limit):
            ok, frame = cam.read()
            if not ok:
                break
            frames.append(frame)
        return frames

    def test_video_follows_configured_size(self):
        with CameraManager("video", width=320, height=240, video_path=self.path, loop=False) as cam:
            frames = self.read_all(cam)
            self.assertEqual(cam.get_size(), (320, 240))
        self.assertEqual(len(frames), 5)
        self.assertEqual(frames[0].shape, (240, 320, 3))

    def test_video_end_sets_finished(self):
        with CameraManager("video", width=160, height=120, video_path=self.path, loop=False) as cam:
            self.read_all(cam)
            self.assertTrue(cam.finished)

    def test_video_loops(self):
        with CameraManager("video", width=160, height=120, video_path=self.path, loop=True) as cam:
            frames = self.read_all(cam, limit=12)
            self.assertFalse(cam.finished)
        self.assertEqual(len(frames), 12)

    def test_video_is_never_threaded(self):
        cam = CameraManager("video", video_path=self.path, threaded=True)
        self.assertNotIsInstance(cam.camera, ThreadedCamera)

    def test_bad_settings(self):
        with self.assertRaises(CameraError):
            CameraManager("laser")
        with self.assertRaises(CameraError):
            CameraManager("video", video_path="")
        with self.assertRaises(CameraError):
            CameraManager("video", video_path=os.path.join(self.tmp.name, "missing.mp4")).start()


class FakeCamera:
    """Gives numbered frames, a bit slowly, like a real camera."""

    def __init__(self):
        self.count = 0
        self.released = False
        self.finished = False

    def open(self):
        pass

    def read(self):
        time.sleep(0.005)
        self.count += 1
        return True, np.full((4, 4, 3), self.count % 256, dtype=np.uint8)

    def get_size(self):
        return 4, 4

    def release(self):
        self.released = True


class ThreadedCameraTest(unittest.TestCase):
    def test_returns_new_frames_and_stops(self):
        fake = FakeCamera()
        cam = ThreadedCamera(fake)
        cam.open()
        try:
            values = []
            for _ in range(5):
                ok, frame = cam.read()
                self.assertTrue(ok)
                values.append(int(frame[0, 0, 0]))
            # Never the same frame twice in a row.
            self.assertTrue(all(a != b for a, b in zip(values, values[1:])), values)
        finally:
            cam.release()
        self.assertTrue(fake.released)
        self.assertFalse(any(t.name == "camera-reader" and t.is_alive() for t in threading.enumerate()))

    def test_read_times_out_without_frames(self):
        class DeadCamera(FakeCamera):
            def read(self):
                time.sleep(0.01)
                return False, None

        cam = ThreadedCamera(DeadCamera(), read_timeout=0.1)
        cam.open()
        try:
            self.assertEqual(cam.read(), (False, None))
        finally:
            cam.release()


if __name__ == "__main__":
    unittest.main()
