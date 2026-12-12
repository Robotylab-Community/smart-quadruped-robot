"""
camera.py
---------
Camera Manager: one simple interface for different camera types.

Supported types (chosen in config.py with CAMERA_TYPE):
    "webcam"   - laptop built-in camera (OpenCV)
    "usb"      - external USB webcam (OpenCV)
    "picamera" - Raspberry Pi Camera Module (picamera2)
    "video"    - a video file (OpenCV), useful for testing

Usage:
    with CameraManager("webcam", index=0, width=640, height=480) as cam:
        ok, frame = cam.read()
"""

import logging
import platform
import threading
import time

import cv2

logger = logging.getLogger("robot_vision.camera")


class CameraError(Exception):
    """Raised when a camera cannot be opened or used."""


# ---------------------------------------------------------------------------
# Base class: every camera type must provide open(), read() and release()
# ---------------------------------------------------------------------------
class BaseCamera:
    def __init__(self, width, height, fps):
        self.width = width
        self.height = height
        self.fps = fps
        self.finished = False  # only a video file can "finish"

    def open(self):
        raise NotImplementedError

    def read(self):
        """Return (success, frame). Frame is a BGR numpy array."""
        raise NotImplementedError

    def release(self):
        raise NotImplementedError

    def get_size(self):
        """Return the real (width, height) the camera is using."""
        return self.width, self.height


# ---------------------------------------------------------------------------
# OpenCV camera: laptop camera, USB webcam, or a video file
# ---------------------------------------------------------------------------
class OpenCVCamera(BaseCamera):
    def __init__(self, source, width, height, fps, is_file=False, loop=False):
        super().__init__(width, height, fps)
        self.source = source      # camera index (int) or file path (str)
        self.is_file = is_file
        self.loop = loop
        self.cap = None
        self.finished = False          # True when a (non-looping) video file has ended
        self._frame_interval = 0.0     # seconds between video frames (files only)
        self._next_frame_time = 0.0

    def _backends_to_try(self):
        """Pick OpenCV backends in a good order for the current system."""
        if self.is_file:
            return [cv2.CAP_ANY]
        system = platform.system()
        if system == "Windows":
            return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        if system == "Linux":
            return [cv2.CAP_V4L2, cv2.CAP_ANY]
        return [cv2.CAP_ANY]  # macOS and others

    def open(self):
        for backend in self._backends_to_try():
            try:
                cap = cv2.VideoCapture(self.source, backend)
            except Exception as exc:  # some builds raise instead of returning False
                logger.debug("Backend %s failed: %s", backend, exc)
                continue
            if cap is not None and cap.isOpened():
                self.cap = cap
                break
            if cap is not None:
                cap.release()

        if self.cap is None:
            if self.is_file:
                raise CameraError("Cannot open video file: %s" % self.source)
            raise CameraError(
                "Cannot open camera index %s. Check that the camera is connected, "
                "not used by another program, and try another CAMERA_INDEX (0, 1, 2)."
                % self.source
            )

        if not self.is_file:
            # Ask the camera for our settings. MJPG makes USB cameras faster.
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            # Keep only the newest frame (less delay).
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Some cameras need a few frames to start. Try to read one.
            ok = False
            for _ in range(10):
                ok, _frame = self.cap.read()
                if ok:
                    break
                time.sleep(0.1)
            if not ok:
                self.release()
                raise CameraError(
                    "Camera opened but gives no image. Try another CAMERA_INDEX "
                    "or unplug and reconnect the camera."
                )

        real_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        real_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.is_file:
            # A video file is resized to FRAME_WIDTH x FRAME_HEIGHT in read(),
            # so keep the configured size (use the video size only if none is set).
            if not (self.width and self.height):
                self.width, self.height = real_w, real_h
            # Play the video at its real speed, not as fast as the CPU can read it.
            video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 0
            self._frame_interval = 1.0 / video_fps if 0 < video_fps <= 240 else 0.0
            self._next_frame_time = time.monotonic()
        elif real_w and real_h:
            # A live camera may not support the size we asked for; use the real one.
            self.width, self.height = real_w, real_h
        logger.info("OpenCV camera ready: %dx%d", self.width, self.height)

    def read(self):
        if self.cap is None or self.finished:
            return False, None
        if self.is_file:
            self._wait_for_next_video_frame()
        ok, frame = self.cap.read()
        if not ok and self.is_file:
            if self.loop:
                # Start the video again from the beginning.
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok:
                # The video ended (and is not looping): this is normal, not an error.
                self.finished = True
                return False, None
        if ok and self.is_file and (frame.shape[1] != self.width or frame.shape[0] != self.height):
            # Make a video file follow FRAME_WIDTH / FRAME_HEIGHT too.
            frame = cv2.resize(frame, (self.width, self.height))
        return ok, frame

    def _wait_for_next_video_frame(self):
        if not self._frame_interval:
            return
        now = time.monotonic()
        if self._next_frame_time > now:
            time.sleep(self._next_frame_time - now)
        # If we are far behind (slow detection), do not try to catch up with a burst.
        self._next_frame_time = max(self._next_frame_time, now - self._frame_interval) + self._frame_interval

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# ---------------------------------------------------------------------------
# Raspberry Pi Camera Module (needs picamera2, only on Raspberry Pi OS)
# ---------------------------------------------------------------------------
class PiCamera(BaseCamera):
    def __init__(self, width, height, fps):
        super().__init__(width, height, fps)
        self.picam = None

    def open(self):
        try:
            from picamera2 import Picamera2
        except ImportError:
            raise CameraError(
                "The 'picamera2' library is not installed. On Raspberry Pi OS run:\n"
                "    sudo apt install -y python3-picamera2\n"
                "If you use a virtual environment, create it with --system-site-packages.\n"
                "On a laptop use CAMERA_TYPE = \"webcam\" instead."
            )

        try:
            self.picam = Picamera2()
            config = self.picam.create_video_configuration(
                # "RGB888" in picamera2 is already in BGR byte order, which OpenCV expects.
                main={"size": (self.width, self.height), "format": "RGB888"},
                controls={"FrameRate": float(self.fps)},
            )
            self.picam.configure(config)
            self.picam.start()
            time.sleep(0.5)  # let auto exposure settle
        except Exception as exc:
            self.release()
            raise CameraError(
                "Cannot start the Raspberry Pi Camera: %s\n"
                "Check the ribbon cable, run 'rpicam-hello' to test, and reboot." % exc
            )
        logger.info("Raspberry Pi camera ready: %dx%d", self.width, self.height)

    def read(self):
        if self.picam is None:
            return False, None
        try:
            frame = self.picam.capture_array("main")
        except Exception as exc:
            logger.error("Pi camera read error: %s", exc)
            return False, None
        # Some cameras return 4 channels (BGRA). Keep 3 channels.
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return True, frame

    def release(self):
        if self.picam is not None:
            try:
                self.picam.stop()
                self.picam.close()
            except Exception:
                pass
            self.picam = None


# ---------------------------------------------------------------------------
# Threaded reader: reads a live camera in the background
# ---------------------------------------------------------------------------
class ThreadedCamera:
    """
    Wraps a live camera and reads it in a background thread.

    Without it, the main loop waits for the camera on every frame. With it,
    the camera keeps reading while we run detection, and read() returns the
    newest frame at once (old frames are dropped, so there is less delay).
    Not used for video files: there we want every frame, in order.
    """

    def __init__(self, camera, read_timeout=1.0):
        self.camera = camera
        self.read_timeout = read_timeout
        self._cond = threading.Condition()
        self._frame = None
        self._frame_id = 0        # increases with every new frame
        self._last_read_id = 0    # the frame id the caller got last time
        self._running = False
        self._thread = None

    @property
    def finished(self):
        return False

    def open(self):
        self.camera.open()
        self._running = True
        self._thread = threading.Thread(target=self._reader, name="camera-reader", daemon=True)
        self._thread.start()

    def _reader(self):
        failures = 0
        while self._running:
            ok, frame = self.camera.read()
            if not ok or frame is None:
                failures += 1
                time.sleep(0.01 if failures < 10 else 0.05)
                continue
            failures = 0
            with self._cond:
                self._frame = frame
                self._frame_id += 1
                self._cond.notify_all()

    def read(self):
        """Return the newest frame that the caller has not seen yet."""
        with self._cond:
            got_new = self._cond.wait_for(
                lambda: self._frame_id != self._last_read_id or not self._running,
                timeout=self.read_timeout,
            )
            if not got_new or self._frame is None or not self._running:
                return False, None
            self._last_read_id = self._frame_id
            # Copy: the main loop draws on the frame while the thread keeps reading.
            return True, self._frame.copy()

    def get_size(self):
        return self.camera.get_size()

    def release(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.camera.release()


# ---------------------------------------------------------------------------
# Camera Manager: creates the right camera from a simple name
# ---------------------------------------------------------------------------
class CameraManager:
    VALID_TYPES = ("webcam", "usb", "picamera", "video")

    def __init__(self, camera_type="webcam", index=0, width=640, height=480,
                 fps=30, video_path="", loop=True, threaded=False):
        camera_type = str(camera_type).lower().strip()
        if camera_type not in self.VALID_TYPES:
            raise CameraError(
                "Unknown CAMERA_TYPE '%s'. Use one of: %s"
                % (camera_type, ", ".join(self.VALID_TYPES))
            )
        self.camera_type = camera_type

        if camera_type in ("webcam", "usb"):
            self.camera = OpenCVCamera(index, width, height, fps)
        elif camera_type == "video":
            if not video_path:
                raise CameraError("CAMERA_TYPE is 'video' but VIDEO_PATH is empty.")
            self.camera = OpenCVCamera(video_path, width, height, fps, is_file=True, loop=loop)
        else:  # picamera
            self.camera = PiCamera(width, height, fps)

        # Live cameras can be read in a background thread (faster, less delay).
        if threaded and camera_type != "video":
            self.camera = ThreadedCamera(self.camera)

    @property
    def finished(self):
        """True when a video file has ended (live cameras never finish)."""
        return self.camera.finished

    def start(self):
        self.camera.open()
        return self

    def read(self):
        return self.camera.read()

    def get_size(self):
        return self.camera.get_size()

    def stop(self):
        self.camera.release()

    # Allow:  with CameraManager(...) as cam:
    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False
