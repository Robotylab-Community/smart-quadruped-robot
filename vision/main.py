"""
main.py
-------
Entry point of the robot vision project.

Run:
    python main.py

Keys (when the window is shown):
    q  - quit
    s  - save a snapshot into the output folder
"""

import logging
import os
import sys
import time

import cv2

import config
import image_processing as ip
from camera import CameraError, CameraManager
from data_sender import DataSender
from detector import ModelNotFoundError, ObjectDetector, draw_detections
from utils.fps import FPSCounter
from utils.logger import setup_logger

MAX_READ_FAILURES = 30  # stop after this many bad frames in a row


def main():
    log = setup_logger(logging.INFO)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # 1) Load the detection model.
    try:
        detector = ObjectDetector(
            config.MODEL_PROTOTXT,
            config.MODEL_WEIGHTS,
            confidence_threshold=config.CONFIDENCE_THRESHOLD,
            person_only=config.PERSON_ONLY_MODE,
            num_threads=config.CPU_THREADS,
        )
    except ModelNotFoundError as exc:
        log.error(exc)
        return 1

    # 2) Prepare the data sender.
    sender = DataSender(
        mode=config.SEND_MODE,
        only_when_detected=config.SEND_ONLY_WHEN_DETECTED,
        file_path=config.DETECTIONS_FILE,
        max_file_mb=config.MAX_FILE_SIZE_MB,
        http_url=config.HTTP_URL,
        http_timeout=config.HTTP_TIMEOUT_SECONDS,
        udp_host=config.UDP_HOST,
        udp_port=config.UDP_PORT,
    )

    # 3) Open the camera.
    try:
        camera = CameraManager(
            camera_type=config.CAMERA_TYPE,
            index=config.CAMERA_INDEX,
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            fps=config.CAMERA_FPS,
            video_path=config.VIDEO_PATH,
            loop=config.VIDEO_LOOP,
        )
        camera.start()
    except CameraError as exc:
        log.error("Camera error: %s", exc)
        sender.close()
        return 1

    width, height = camera.get_size()
    log.info("Running: camera=%s, size=%dx%d, detect every %d frame(s). Press Q to quit.",
             config.CAMERA_TYPE, width, height, config.PROCESS_EVERY_N_FRAMES)

    show_window = config.SHOW_CAMERA_WINDOW
    fps_counter = FPSCounter()
    frame_count = 0
    read_failures = 0
    last_detections = []  # drawn again on frames where we skip detection
    every_n = max(1, int(config.PROCESS_EVERY_N_FRAMES))

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures >= MAX_READ_FAILURES:
                    log.error("Camera stopped giving frames. Exiting.")
                    break
                time.sleep(0.05)
                continue
            read_failures = 0
            frame_count += 1

            # Detect only on every N-th frame to save CPU.
            if frame_count % every_n == 0:
                try:
                    input_frame = ip.enhance(frame) if config.USE_ENHANCEMENT else frame
                    last_detections = detector.detect(input_frame)
                    sender.send(last_detections)
                except Exception as exc:
                    log.error("Detection error: %s", exc)
                    last_detections = []

            draw_detections(frame, last_detections)

            fps = fps_counter.tick()
            cv2.putText(frame, "FPS: %.1f" % fps, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            if show_window:
                try:
                    cv2.imshow("Robot Vision", frame)
                    if config.SHOW_EDGES_WINDOW:
                        cv2.imshow("Edges (Canny)", ip.canny_edges(frame))
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as exc:
                    # Happens on a robot with no screen or with headless OpenCV.
                    log.warning("Cannot show a window (%s). Continuing without it. Stop with Ctrl+C.",
                                str(exc).splitlines()[0])
                    show_window = False
                    key = 255
                if key in (ord("q"), ord("Q")):
                    log.info("Q pressed. Stopping.")
                    break
                if key in (ord("s"), ord("S")):
                    path = os.path.join(config.SNAPSHOT_DIR, "snapshot_%d.jpg" % int(time.time()))
                    cv2.imwrite(path, frame)
                    log.info("Snapshot saved: %s", path)

    except KeyboardInterrupt:
        log.info("Stopped with Ctrl+C.")
    finally:
        # Always release the camera, even after an error.
        camera.stop()
        sender.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        log.info("Camera released. Bye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
