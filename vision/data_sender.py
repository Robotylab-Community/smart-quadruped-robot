"""
data_sender.py
--------------
Turns detections into structured JSON and sends them somewhere.
This module is separate on purpose: change SEND_MODE in config.py to send the
same data to a file, an HTTP backend, or another process on the robot (UDP).

Sending happens in a background thread, so a slow or offline backend never
slows down the camera loop. If messages pile up, the oldest ones are dropped
(for a robot, fresh data matters more than old data).
"""

import json
import logging
import os
import queue
import socket
import threading
import urllib.request
from datetime import datetime

logger = logging.getLogger("robot_vision.sender")

_STOP = object()  # tells the worker thread to finish


def build_payload(detections, frame_size=None, security_summary=None):
    """
    Create the message that is sent to other robot parts.
    frame_size       = (width, height) of the image the boxes refer to.
    security_summary = result of AlertLogicEngine.analyze() (alert_logic.py), if used.
    """
    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "objects": [],
    }
    if frame_size is not None:
        payload["frame"] = {"width": int(frame_size[0]), "height": int(frame_size[1])}
    for d in detections:
        obj = {
            "label": d["label"],
            "confidence": d["confidence"],
            "bbox": d["bbox"],  # [x, y, width, height] in pixels
            # Security fields from alert_logic.py (defaults when it is off).
            "classification": d.get("classification", "NEUTRAL_OBJECT"),
            "identity": d.get("identity", d["label"]),
            "severity": d.get("severity", "CLEAR"),
        }
        if d.get("id") is not None:
            obj["id"] = d["id"]  # stable tracking id (same object = same id)
        payload["objects"].append(obj)
    if security_summary is not None:
        payload["security_status"] = security_summary.get("security_status", "CLEAR")
        payload["alerts"] = security_summary.get("alerts", [])
    return payload


class DataSender:
    VALID_MODES = ("none", "console", "file", "http", "udp")

    def __init__(self, mode="file", only_when_detected=True,
                 file_path=None, max_file_mb=5,
                 http_url=None, http_timeout=0.5,
                 udp_host="127.0.0.1", udp_port=9999,
                 queue_size=100):
        mode = str(mode).lower().strip()
        if mode not in self.VALID_MODES:
            logger.warning("Unknown SEND_MODE '%s'. Using 'none'.", mode)
            mode = "none"
        self.mode = mode
        self.only_when_detected = only_when_detected
        self.file_path = file_path
        self.max_file_bytes = int(max_file_mb * 1024 * 1024)
        self.http_url = http_url
        self.http_timeout = http_timeout
        self.udp_addr = (udp_host, udp_port)
        self.sock = None
        self.dropped = 0          # messages dropped because the queue was full
        self._error_count = 0

        if mode == "file" and file_path:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if mode == "udp":
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self._queue = None
        self._thread = None
        if mode not in ("none", "console"):
            self._queue = queue.Queue(maxsize=max(1, int(queue_size)))
            self._thread = threading.Thread(target=self._worker, name="data-sender", daemon=True)
            self._thread.start()

    def send(self, detections, frame_size=None, security_summary=None):
        """
        Queue one message and return at once. Never raises: a sending problem
        must not stop the camera. Returns the payload (or None if nothing was sent).
        """
        if self.mode == "none":
            return None
        if self.only_when_detected and not detections:
            return None

        payload = build_payload(detections, frame_size, security_summary)
        if self.mode == "console":
            print(json.dumps(payload))
            return payload

        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            # Drop the oldest message to make room for the newest one.
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            self.dropped += 1
            try:
                self._queue.put_nowait(payload)
            except queue.Full:
                pass
        return payload

    def _worker(self):
        while True:
            payload = self._queue.get()
            try:
                if payload is _STOP:
                    return
                self._deliver(payload)
            finally:
                self._queue.task_done()

    def _deliver(self, payload):
        try:
            if self.mode == "file":
                self._write_file(payload)
            elif self.mode == "http":
                self._post_http(payload)
            elif self.mode == "udp":
                self.sock.sendto(json.dumps(payload).encode("utf-8"), self.udp_addr)
            if self._error_count:
                logger.info("Sending works again (%s).", self.mode)
            self._error_count = 0
        except Exception as exc:
            # Log the first errors only, to avoid filling the screen.
            self._error_count += 1
            if self._error_count <= 3:
                logger.warning("Could not send data (%s): %s", self.mode, exc)
            elif self._error_count == 4:
                logger.warning("More send errors are hidden until sending works again.")

    def _write_file(self, payload):
        # Start a new file when the old one is too big.
        if os.path.exists(self.file_path) and os.path.getsize(self.file_path) > self.max_file_bytes:
            os.replace(self.file_path, self.file_path + ".old")
        with open(self.file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def _post_http(self, payload):
        request = urllib.request.Request(
            self.http_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.http_timeout) as response:
            response.read()

    def flush(self, timeout=2.0):
        """Wait (up to timeout seconds) until queued messages are delivered."""
        if self._queue is None:
            return True
        done = threading.Event()

        def _wait():
            self._queue.join()
            done.set()

        threading.Thread(target=_wait, daemon=True).start()
        return done.wait(timeout)

    def close(self, timeout=2.0):
        """Deliver what is left (up to timeout seconds), then stop the thread."""
        if self._thread is not None:
            self.flush(timeout)
            try:
                self._queue.put(_STOP, timeout=0.5)
            except queue.Full:
                pass
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.sock is not None:
            self.sock.close()
            self.sock = None
        if self.dropped:
            logger.info("%d message(s) were dropped because sending was too slow.", self.dropped)
