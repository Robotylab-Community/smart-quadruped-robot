"""
data_sender.py
--------------
Turns detections into structured JSON and sends them somewhere.
This module is separate on purpose: change SEND_MODE in config.py to send the
same data to a file, an HTTP backend, or another process on the robot (UDP).
"""

import json
import logging
import os
import socket
import urllib.request
from datetime import datetime

logger = logging.getLogger("robot_vision.sender")


def build_payload(detections, security_summary=None):
    """Create the message that is sent to other robot parts."""
    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "objects": [
            {
                "label": d["label"],
                "confidence": d["confidence"],
                "bbox": d["bbox"],  # [x, y, width, height]
                "classification": d.get("classification", "NEUTRAL_OBJECT"),
                "identity": d.get("identity", d["label"]),
                "severity": d.get("severity", "CLEAR"),
            }
            for d in detections
        ],
    }
    if security_summary is not None:
        payload["security_status"] = security_summary.get("security_status", "CLEAR")
        payload["alerts"] = security_summary.get("alerts", [])
    return payload


class DataSender:
    VALID_MODES = ("none", "console", "file", "http", "udp")

    def __init__(self, mode="file", only_when_detected=True,
                 file_path=None, max_file_mb=5,
                 http_url=None, http_timeout=0.5,
                 udp_host="127.0.0.1", udp_port=9999):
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
        self._error_count = 0

        if mode == "file" and file_path:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if mode == "udp":
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, detections, security_summary=None):
        """Send one message. Never raises: a sending problem must not stop the camera."""
        if self.mode == "none":
            return None
        if self.only_when_detected and not detections:
            return None

        payload = build_payload(detections, security_summary=security_summary)
        try:
            if self.mode == "console":
                print(json.dumps(payload))
            elif self.mode == "file":
                self._write_file(payload)
            elif self.mode == "http":
                self._post_http(payload)
            elif self.mode == "udp":
                self.sock.sendto(json.dumps(payload).encode("utf-8"), self.udp_addr)
            self._error_count = 0
        except Exception as exc:
            # Log the first errors only, to avoid filling the screen.
            self._error_count += 1
            if self._error_count <= 3:
                logger.warning("Could not send data (%s): %s", self.mode, exc)
        return payload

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

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None