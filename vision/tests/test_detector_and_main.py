import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import config
import main
from detector import ObjectDetector, draw_detections
from tests.test_camera import make_video

MODEL_PRESENT = os.path.exists(config.MODEL_WEIGHTS) and os.path.exists(config.MODEL_PROTOTXT)


@unittest.skipUnless(MODEL_PRESENT, "model files are missing (run utils/download_models.py)")
class DetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = ObjectDetector(config.MODEL_PROTOTXT, config.MODEL_WEIGHTS)

    def test_black_frame_has_no_objects(self):
        self.assertEqual(self.detector.detect(np.zeros((480, 640, 3), np.uint8)), [])

    def test_boxes_stay_inside_the_frame(self):
        frame = np.random.RandomState(0).randint(0, 255, (240, 320, 3)).astype(np.uint8)
        self.detector.confidence_threshold = 0.01  # get some boxes even from noise
        try:
            for d in self.detector.detect(frame):
                x, y, w, h = d["bbox"]
                self.assertTrue(0 <= x and 0 <= y and w > 0 and h > 0)
                self.assertLessEqual(x + w, 320)
                self.assertLessEqual(y + h, 240)
        finally:
            self.detector.confidence_threshold = 0.5


class DrawTest(unittest.TestCase):
    def test_draws_with_and_without_id(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        draw_detections(frame, [
            {"label": "person", "confidence": 0.9, "bbox": [10, 30, 40, 40]},
            {"label": "dog", "confidence": 0.8, "bbox": [50, 50, 30, 30], "id": 3},
        ])
        self.assertGreater(frame.sum(), 0)


class ArgsTest(unittest.TestCase):
    def test_defaults_come_from_config(self):
        s = main.build_settings(main.parse_args([]))
        self.assertEqual(s.camera_type, config.CAMERA_TYPE)
        self.assertEqual(s.send_mode, config.SEND_MODE)

    def test_video_option_sets_camera_type(self):
        s = main.build_settings(main.parse_args(["--video", "x.mp4", "--no-window", "--no-tracking"]))
        self.assertEqual((s.camera_type, s.video_path), ("video", "x.mp4"))
        self.assertFalse(s.show_window)
        self.assertFalse(s.tracking)

    def test_bad_values_are_rejected(self):
        with mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                main.parse_args(["--confidence", "2"])
            with self.assertRaises(SystemExit):
                main.parse_args(["--every", "0"])


@unittest.skipUnless(MODEL_PRESENT, "model files are missing")
class MainRunTest(unittest.TestCase):
    def test_runs_on_a_video_without_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.avi")
            make_video(path, frames=6)
            with mock.patch.object(config, "VIDEO_LOOP", False):
                code = main.main(["--video", path, "--no-window", "--send", "none", "--every", "1"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
