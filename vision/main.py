"""
main.py
-------
Entry point of the robot vision project.

Run:
    python main.py                       # settings from config.py
    python main.py --camera usb --index 1
    python main.py --video test.mp4 --no-window
    python main.py --help                # all options

Keys (when the window is shown):
    q  - quit (closing the window also quits)
    s  - save a snapshot into the output folder
    e  - enroll visible face in RAM (cleared on exit / D)   [alert logic]
    d  - delete/clear enrolled faces immediately            [alert logic]
"""

import argparse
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
from alert_logic import AlertLogicEngine, draw_security_overlay
from tracker import ObjectTracker
from utils.fps import FPSCounter
from utils.logger import setup_logger

MAX_READ_FAILURES = 30          # stop after this many bad frames in a row
WINDOW_NAME = "Robot Vision"
EDGES_WINDOW_NAME = "Edges (Canny)"


def parse_args(argv=None):
    """Command-line options. Anything not given keeps its value from config.py."""
    parser = argparse.ArgumentParser(
        description="Robot vision: detect and track objects with MobileNet SSD.")
    parser.add_argument("--camera", choices=CameraManager.VALID_TYPES,
                        help="camera type (default from config.py: %s)" % config.CAMERA_TYPE)
    parser.add_argument("--index", type=int, help="camera number for webcam/usb")
    parser.add_argument("--video", metavar="PATH",
                        help="read this video file (same as --camera video)")
    parser.add_argument("--no-window", action="store_true",
                        help="run without a video window (robot with no screen)")
    parser.add_argument("--person-only", action="store_true", help="detect people only")
    parser.add_argument("--confidence", type=float, metavar="0-1",
                        help="minimum confidence (default %.2f)" % config.CONFIDENCE_THRESHOLD)
    parser.add_argument("--send", choices=DataSender.VALID_MODES,
                        help="where to send results (default %s)" % config.SEND_MODE)
    parser.add_argument("--every", type=int, metavar="N",
                        help="detect on every N-th frame (default %d)" % config.PROCESS_EVERY_N_FRAMES)
    parser.add_argument("--no-tracking", action="store_true", help="turn object tracking off")
    parser.add_argument("--no-alerts", action="store_true",
                        help="turn the security & alert logic (face recognition) off")
    parser.add_argument("--no-thread", action="store_true",
                        help="read the camera in the main loop (no background thread)")
    parser.add_argument("--max-frames", type=int, default=0, metavar="N",
                        help="stop after N frames (0 = run until stopped). Useful for tests.")
    parser.add_argument("--debug", action="store_true", help="show debug messages")
    args = parser.parse_args(argv)
    if args.confidence is not None and not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.every is not None and args.every < 1:
        parser.error("--every must be 1 or more")
    return args


def build_settings(args):
    """Merge config.py with the command-line options into one simple object."""
    s = argparse.Namespace()
    s.camera_type = "video" if args.video else (args.camera or config.CAMERA_TYPE)
    s.camera_index = config.CAMERA_INDEX if args.index is None else args.index
    s.video_path = args.video or config.VIDEO_PATH
    s.show_window = config.SHOW_CAMERA_WINDOW and not args.no_window
    s.show_edges = config.SHOW_EDGES_WINDOW
    s.person_only = config.PERSON_ONLY_MODE or args.person_only
    s.confidence = config.CONFIDENCE_THRESHOLD if args.confidence is None else args.confidence
    s.send_mode = args.send or config.SEND_MODE
    s.every_n = max(1, int(args.every or config.PROCESS_EVERY_N_FRAMES))
    s.tracking = config.USE_TRACKING and not args.no_tracking
    s.alerts = getattr(config, "ENABLE_ALERT_LOGIC", True) and not args.no_alerts
    s.threaded = config.USE_THREADED_CAMERA and not args.no_thread
    s.max_frames = max(0, args.max_frames)
    return s


def window_was_closed():
    """True when the user closed the video window with its X button."""
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def save_snapshot(frame, log):
    # Milliseconds in the name, so two snapshots in the same second do not overwrite.
    path = os.path.join(config.SNAPSHOT_DIR, "snapshot_%d.jpg" % int(time.time() * 1000))
    if cv2.imwrite(path, frame):
        log.info("Snapshot saved: %s", path)
    else:
        log.warning("Could not save snapshot: %s", path)


def main(argv=None):
    args = parse_args(argv)
    log = setup_logger(logging.DEBUG if args.debug else logging.INFO)
    s = build_settings(args)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # 1) Load the detection model.
    try:
        detector = ObjectDetector(
            config.MODEL_PROTOTXT,
            config.MODEL_WEIGHTS,
            confidence_threshold=s.confidence,
            person_only=s.person_only,
            num_threads=config.CPU_THREADS,
        )
    except ModelNotFoundError as exc:
        log.error(exc)
        return 1

    tracker = ObjectTracker(config.TRACK_IOU_THRESHOLD, config.TRACK_MAX_MISSED) if s.tracking else None

    # 2) Initialize the Security & Alert Logic subsystem (alert_logic.py).
    alert_engine = None
    if s.alerts:
        alert_engine = AlertLogicEngine(
            known_faces_dir=config.KNOWN_FACES_DIR,
            yunet_model_path=config.YUNET_MODEL_PATH,
            sface_model_path=config.SFACE_MODEL_PATH,
            threat_objects=config.THREAT_OBJECTS,
            min_threat_confidence=config.THREAT_MIN_CONFIDENCE,
            face_match_threshold=config.FACE_MATCH_THRESHOLD,
            confirm_frames=config.ALERT_CONFIRM_FRAMES,
            alert_cooldown_sec=config.ALERT_COOLDOWN_SECONDS,
            num_threads=config.CPU_THREADS,
        )

    # 3) Prepare the data sender.
    sender = DataSender(
        mode=s.send_mode,
        only_when_detected=config.SEND_ONLY_WHEN_DETECTED,
        file_path=config.DETECTIONS_FILE,
        max_file_mb=config.MAX_FILE_SIZE_MB,
        http_url=config.HTTP_URL,
        http_timeout=config.HTTP_TIMEOUT_SECONDS,
        udp_host=config.UDP_HOST,
        udp_port=config.UDP_PORT,
    )

    # 4) Open the camera.
    try:
        camera = CameraManager(
            camera_type=s.camera_type,
            index=s.camera_index,
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            fps=config.CAMERA_FPS,
            video_path=s.video_path,
            loop=config.VIDEO_LOOP,
            threaded=s.threaded,
        )
        camera.start()
    except CameraError as exc:
        log.error("Camera error: %s", exc)
        sender.close()
        return 1

    width, height = camera.get_size()
    log.info("Running: camera=%s, size=%dx%d, detect every %d frame(s), tracking=%s, alerts=%s, thread=%s.%s",
             s.camera_type, width, height, s.every_n,
             "on" if tracker else "off", "on" if alert_engine else "off",
             "on" if s.threaded and s.camera_type != "video" else "off",
             " Press Q to quit." if s.show_window else " Stop with Ctrl+C.")

    show_window = s.show_window
    fps_counter = FPSCounter()
    frame_count = 0
    read_failures = 0
    detection_errors = 0
    last_detections = []  # drawn again on frames where we skip detection
    last_summary = {"security_status": "CLEAR", "authorized_profiles_count": 0, "alerts": []}
    exit_code = 0

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                if camera.finished:
                    log.info("The video ended.")
                    break
                read_failures += 1
                if read_failures >= MAX_READ_FAILURES:
                    log.error("Camera stopped giving frames. Exiting.")
                    exit_code = 1
                    break
                time.sleep(0.05)
                continue
            read_failures = 0
            frame_count += 1

            # Detect only on every N-th frame to save CPU.
            if frame_count % s.every_n == 0:
                try:
                    input_frame = ip.enhance(frame) if config.USE_ENHANCEMENT else frame
                    detections = detector.detect(input_frame)
                    summary = None
                    if alert_engine is not None:
                        # Adds classification / identity / severity and builds the alert summary.
                        detections, summary = alert_engine.analyze(input_frame, detections)
                        last_summary = summary
                        if summary.get("should_emit") and summary.get("alerts"):
                            log.warning("SECURITY ALERT [%s]: %s",
                                        summary["security_status"], summary["alerts"])
                    if tracker is not None:
                        # After alert_logic, so each object keeps both its id and its security fields.
                        detections = tracker.update(detections)
                    last_detections = detections
                    sender.send(detections, frame_size=(frame.shape[1], frame.shape[0]),
                                security_summary=summary)
                    detection_errors = 0
                except Exception as exc:
                    detection_errors += 1
                    # Log the first errors only, so the screen does not fill up.
                    if detection_errors <= 3:
                        log.error("Detection error: %s", exc)
                    last_detections = []

            fps = fps_counter.tick()
            if alert_engine is not None:
                draw_security_overlay(frame, last_detections, last_summary, fps=fps,
                                      interactive_hint=show_window)
            else:
                draw_detections(frame, last_detections)
                cv2.putText(frame, "FPS: %.1f" % fps, (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            if show_window:
                try:
                    cv2.imshow(WINDOW_NAME, frame)
                    if s.show_edges:
                        cv2.imshow(EDGES_WINDOW_NAME, ip.canny_edges(frame))
                    key = cv2.waitKey(1) & 0xFF
                    if window_was_closed():
                        log.info("Window closed. Stopping.")
                        break
                except cv2.error as exc:
                    # Happens on a robot with no screen or with headless OpenCV.
                    log.warning("Cannot show a window (%s). Continuing without it. Stop with Ctrl+C.",
                                str(exc).splitlines()[0])
                    show_window = False
                    key = 255
                if key in (ord("q"), ord("Q")):
                    log.info("Q pressed. Stopping.")
                    break
                elif key in (ord("s"), ord("S")):
                    save_snapshot(frame, log)
                elif alert_engine is not None and key in (ord("e"), ord("E")):
                    if alert_engine.enroll_face_in_memory(frame, name="Authorized Operator"):
                        log.info("Enrolled face in RAM (not saved to disk).")
                    else:
                        log.warning("No clear face detected to enroll.")
                elif alert_engine is not None and key in (ord("d"), ord("D")):
                    alert_engine.clear_enrolled_faces()

            if s.max_frames and frame_count >= s.max_frames:
                log.info("Reached --max-frames %d. Stopping.", s.max_frames)
                break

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
        log.info("Camera released after %d frame(s), average FPS %.1f. Bye.",
                 frame_count, fps_counter.average_fps)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
