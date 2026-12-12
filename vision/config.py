"""
config.py
---------
All project settings live here. Change a value, save, and run main.py again.
"""

import os

# Folder that contains this file (used to build safe absolute paths).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Camera settings
# ---------------------------------------------------------------------------
# Which camera to use:
#   "webcam"    -> laptop built-in camera (index 0) or any camera OpenCV can open
#   "usb"       -> external USB webcam (set CAMERA_INDEX to 1, 2, ... if needed)
#   "picamera"  -> Raspberry Pi Camera Module (uses the picamera2 library)
#   "video"     -> read a video file (set VIDEO_PATH). Good for testing.
CAMERA_TYPE = "webcam"

# Camera number for "webcam" and "usb". Laptop camera is usually 0.
CAMERA_INDEX = 0

# Camera resolution. Lower values = faster on Raspberry Pi.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Requested camera speed (frames per second). The camera may ignore it.
CAMERA_FPS = 30

# Path to a video file. Only used when CAMERA_TYPE = "video".
VIDEO_PATH = ""

# Loop a video file again when it ends (CAMERA_TYPE = "video" only).
VIDEO_LOOP = True

# ---------------------------------------------------------------------------
# Performance settings
# ---------------------------------------------------------------------------
# Run detection on every N-th frame (1 = every frame, 2 = every 2nd, 3 = ...).
# On Raspberry Pi 4 a value of 2 or 3 is a good start.
PROCESS_EVERY_N_FRAMES = 2

# Number of CPU threads OpenCV may use (Raspberry Pi 4 has 4 cores).
CPU_THREADS = 4

# Read live cameras in a background thread (higher FPS, less delay).
# Not used for video files. Set False if you suspect a camera problem.
USE_THREADED_CAMERA = True

# Apply contrast enhancement (CLAHE) before detection. Slower, helps in dark rooms.
USE_ENHANCEMENT = False

# ---------------------------------------------------------------------------
# Detection settings
# ---------------------------------------------------------------------------
# Minimum confidence (0.0 to 1.0). Lower = more detections, more mistakes.
CONFIDENCE_THRESHOLD = 0.5

# True  -> detect and send only people.
# False -> detect all 20 object classes of MobileNet SSD.
PERSON_ONLY_MODE = False

# Object tracking: give each object a stable id (#1, #2, ...) across frames,
# so the robot knows it is the same person and not a new one.
USE_TRACKING = True

# Minimum box overlap (0.0 - 1.0) to say "this is the same object as before".
TRACK_IOU_THRESHOLD = 0.3

# Forget an object after this many detection rounds without seeing it.
TRACK_MAX_MISSED = 5

# Model files (download them with:  python utils/download_models.py)
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PROTOTXT = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.prototxt")
MODEL_WEIGHTS = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.caffemodel")

# ---------------------------------------------------------------------------
# Display settings
# ---------------------------------------------------------------------------
# True  -> show the live video window (needs a screen).
# False -> run without a window (for a robot with no monitor). Stop with Ctrl+C.
SHOW_CAMERA_WINDOW = True

# Also show a second window with Canny edges (for testing image processing).
SHOW_EDGES_WINDOW = False

# ---------------------------------------------------------------------------
# Output settings
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# How detection results are sent:
#   "none"    -> do not send anything
#   "console" -> print JSON to the terminal
#   "file"    -> append JSON lines to output/detections.jsonl
#   "http"    -> POST JSON to HTTP_URL (backend / AI server)
#   "udp"     -> send JSON over UDP to UDP_HOST:UDP_PORT (another process on the robot)
SEND_MODE = "file"

# Send a message only when something was detected (saves disk and network).
SEND_ONLY_WHEN_DETECTED = True

# Settings for SEND_MODE = "file"
DETECTIONS_FILE = os.path.join(OUTPUT_DIR, "detections.jsonl")
MAX_FILE_SIZE_MB = 5  # when the file is bigger, it is renamed to .old and a new one starts

# Settings for SEND_MODE = "http"
HTTP_URL = "http://127.0.0.1:5000/detections"
HTTP_TIMEOUT_SECONDS = 0.5

# Settings for SEND_MODE = "udp"
UDP_HOST = "127.0.0.1"
UDP_PORT = 9999

# Folder where snapshots (key "s") are saved.
SNAPSHOT_DIR = OUTPUT_DIR

# ---------------------------------------------------------------------------
# Security & Alert Logic settings (Sara's module)
# ---------------------------------------------------------------------------
ENABLE_ALERT_LOGIC = True
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")

# Optional YuNet + SFace ONNX models (downloaded via utils/download_models.py)
YUNET_MODEL_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_MODEL_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")

# Objects from MobileNet SSD that trigger a security threat alert
THREAT_OBJECTS = ["bottle", "dog", "cat", "bicycle", "motorbike"]
THREAT_MIN_CONFIDENCE = 0.65
FACE_MATCH_THRESHOLD = 0.40
ALERT_CONFIRM_FRAMES = 2
ALERT_COOLDOWN_SECONDS = 3.0