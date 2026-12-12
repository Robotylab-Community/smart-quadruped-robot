"""
detector.py
-----------
Object detection with MobileNet SSD (Caffe model) running on OpenCV's DNN module.
It is light enough for Raspberry Pi 4 and needs no extra deep-learning library.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger("robot_vision.detector")

# The 20 classes this model knows (index 0 is "background").
CLASS_NAMES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
    "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
PERSON_CLASS_ID = CLASS_NAMES.index("person")

# One color per class (BGR) so boxes are easy to tell apart.
_rng = np.random.RandomState(42)
CLASS_COLORS = _rng.randint(0, 255, size=(len(CLASS_NAMES), 3)).tolist()


class ModelNotFoundError(Exception):
    """Raised when the model files are missing or broken."""


class ObjectDetector:
    def __init__(self, prototxt_path, weights_path, confidence_threshold=0.5,
                 person_only=False, num_threads=4):
        self.confidence_threshold = confidence_threshold
        self.person_only = person_only

        try:
            cv2.setNumThreads(int(num_threads))
        except Exception:
            pass

        try:
            self.net = cv2.dnn.readNetFromCaffe(prototxt_path, weights_path)
        except Exception as exc:
            raise ModelNotFoundError(
                "Cannot load the model.\n"
                "  prototxt: %s\n  weights : %s\n"
                "Download the files with:  python utils/download_models.py\n"
                "Also make sure OpenCV is version 4.x (check: python -c \"import cv2; print(cv2.__version__)\").\n"
                "If it is 5.x run:  pip install \"opencv-python>=4.5,<5\"\n"
                "Details: %s" % (prototxt_path, weights_path, exc)
            )

        # Run on the CPU (Raspberry Pi 4 has no OpenCV GPU support).
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        logger.info("MobileNet SSD loaded.")

    def detect(self, frame):
        """
        Find objects in a BGR frame.
        Returns a list of dicts:
            {"label": "person", "confidence": 0.92, "bbox": [x, y, width, height]}
        bbox is in pixels of the given frame.
        """
        frame_h, frame_w = frame.shape[:2]

        # The model wants a 300x300 image, scaled and centered like in training.
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5
        )
        self.net.setInput(blob)
        output = self.net.forward()  # shape: (1, 1, N, 7)

        detections = []
        for i in range(output.shape[2]):
            confidence = float(output[0, 0, i, 2])
            if confidence < self.confidence_threshold:
                continue

            class_id = int(output[0, 0, i, 1])
            if class_id <= 0 or class_id >= len(CLASS_NAMES):
                continue
            if self.person_only and class_id != PERSON_CLASS_ID:
                continue

            # Box values are between 0 and 1. Convert them to pixels.
            x1 = int(output[0, 0, i, 3] * frame_w)
            y1 = int(output[0, 0, i, 4] * frame_h)
            x2 = int(output[0, 0, i, 5] * frame_w)
            y2 = int(output[0, 0, i, 6] * frame_h)

            # Keep the box inside the image. x2/y2 are "end" edges, so they may
            # equal the frame size (a full-width box is exactly frame_w wide).
            x1 = max(0, min(x1, frame_w - 1))
            y1 = max(0, min(y1, frame_h - 1))
            x2 = max(0, min(x2, frame_w))
            y2 = max(0, min(y2, frame_h))
            width, height = x2 - x1, y2 - y1
            if width <= 0 or height <= 0:
                continue

            detections.append({
                "label": CLASS_NAMES[class_id],
                "confidence": round(confidence, 4),
                "bbox": [x1, y1, width, height],
            })
        return detections


def draw_detections(frame, detections):
    """
    Draw a box and a label like 'Person: 92%' for every detection (in place).
    If the detection has a tracking id, the label becomes '#3 Person: 92%'.
    """
    for det in detections:
        x, y, w, h = det["bbox"]
        label = det["label"]
        color = CLASS_COLORS[CLASS_NAMES.index(label)] if label in CLASS_NAMES else (0, 255, 0)
        text = "%s: %d%%" % (label.capitalize(), int(det["confidence"] * 100))
        if det.get("id") is not None:
            text = "#%d %s" % (det["id"], text)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Text background so the label is easy to read.
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y - th - baseline - 4, 0)
        cv2.rectangle(frame, (x, top), (x + tw + 4, top + th + baseline + 4), color, -1)
        cv2.putText(frame, text, (x + 2, top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
