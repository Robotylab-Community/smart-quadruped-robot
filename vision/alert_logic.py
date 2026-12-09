"""
alert_logic.py
-------------------
Security & Alert Logic Subsystem for Robot Vision.

Plugs directly between ObjectDetector (detector.py) and DataSender (data_sender.py):
  1. Consumes detections in Abu Bakr's [x, y, width, height] format.
  2. Runs YuNet + SFace (OpenCV DNN ONNX) for Known vs. Unknown face identification,
     with automatic fallback to OpenCV's built-in cascade if ONNX files are absent.
  3. Filters single-frame object hallucinations via temporal persistence.
  4. Emits debounced, structured security alerts compatible with DataSender and
     headless Raspberry Pi 4 deployment (SHOW_CAMERA_WINDOW = False).
"""

import logging
import os
import time
from datetime import datetime

import cv2
import numpy as np

logger = logging.getLogger("robot_vision.alert_logic")

# BGR Palette
COLOR_AUTHORIZED = (75, 195, 110)    # Green: Recognized authorized person
COLOR_UNVERIFIED = (0, 185, 255)     # Amber: Person visible, face unclear/turned
COLOR_ALERT = (55, 55, 235)          # Red: Unknown person or security threat
COLOR_HUD_BG = (24, 27, 32)          # Dark slate banner


def _iou(box_a, box_b):
    """Intersection-over-Union for [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


class AlertLogicEngine:
    def __init__(
        self,
        known_faces_dir,
        yunet_model_path="",
        sface_model_path="",
        threat_objects=None,
        min_threat_confidence=0.65,
        face_match_threshold=0.40,
        confirm_frames=2,
        alert_cooldown_sec=3.0,
        num_threads=4,
    ):
        self.known_faces_dir = known_faces_dir
        os.makedirs(self.known_faces_dir, exist_ok=True)

        self.threat_objects = set(threat_objects or ["bottle", "dog", "cat", "bicycle", "motorbike"])
        self.min_threat_confidence = float(min_threat_confidence)
        self.face_match_threshold = float(face_match_threshold)
        self.confirm_frames = max(1, int(confirm_frames))
        self.alert_cooldown_sec = float(alert_cooldown_sec)

        try:
            cv2.setNumThreads(int(num_threads))
        except Exception:
            pass

        # Initialize YuNet + SFace (OpenCV DNN ONNX) if downloaded, else built-in fallback
        self.face_detector = None
        self.face_recognizer = None
        self.use_dnn_face = False

        if (
            yunet_model_path
            and sface_model_path
            and os.path.exists(yunet_model_path)
            and os.path.exists(sface_model_path)
        ):
            try:
                self.face_detector = cv2.FaceDetectorYN.create(
                    yunet_model_path, "", (320, 320), 0.75, 0.3, 500
                )
                self.face_recognizer = cv2.FaceRecognizerSF.create(sface_model_path, "")
                self.use_dnn_face = True
                logger.info("Face engine ready: YuNet + SFace (ONNX).")
            except Exception as exc:
                logger.warning("Could not load YuNet/SFace ONNX (%s). Using built-in fallback.", exc)

        if not self.use_dnn_face:
            alt2 = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
            default = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.cascade = cv2.CascadeClassifier(alt2 if os.path.exists(alt2) else default)
            self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            logger.info("Face engine ready: Built-in OpenCV Cascade fallback.")

        # Enrolled profiles: {name: [feature_vector, ...]}
        self.known_profiles = {}
        self.reload_known_faces()

        # Tracking & alert debounce state
        self._tracks = []
        self._last_emit_ts = {}

    # ------------------------------------------------------------------
    # Face Detection, Embedding & Enrollment (Disk + Ephemeral RAM)
    # ------------------------------------------------------------------
    def _detect_faces_dnn(self, bgr_img):
        """Returns list of dicts: {'bbox': [x, y, w, h], 'raw': yunet_row}."""
        h, w = bgr_img.shape[:2]
        if h < 32 or w < 32:
            return []
        self.face_detector.setInputSize((w, h))
        _, faces = self.face_detector.detect(bgr_img)
        if faces is None:
            return []
        results = []
        for row in faces:
            fx, fy, fw, fh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            if fw > 16 and fh > 16:
                results.append({"bbox": [fx, fy, fw, fh], "raw": row})
        return results

    def _detect_faces_fallback(self, bgr_img):
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] < 36 or gray.shape[1] < 36:
            return []
        eq = self.clahe.apply(gray)
        boxes = self.cascade.detectMultiScale(eq, scaleFactor=1.12, minNeighbors=5, minSize=(36, 36))
        return [{"bbox": [int(x), int(y), int(w), int(h)], "raw": None} for (x, y, w, h) in boxes]

    def _detect_faces(self, bgr_img):
        if self.use_dnn_face:
            return self._detect_faces_dnn(bgr_img)
        return self._detect_faces_fallback(bgr_img)

    def _compute_feature(self, bgr_img, face_entry):
        """Extract 128-D SFace embedding (or normalized spatial fallback)."""
        if self.use_dnn_face and face_entry.get("raw") is not None:
            aligned = self.face_recognizer.alignCrop(bgr_img, face_entry["raw"])
            return self.face_recognizer.feature(aligned)

        fx, fy, fw, fh = face_entry["bbox"]
        h, w = bgr_img.shape[:2]
        x1, y1 = max(0, fx), max(0, fy)
        x2, y2 = min(w, fx + fw), min(h, fy + fh)
        crop = bgr_img[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = self.clahe.apply(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA))
        vec = resized.flatten().astype(np.float32)
        vec -= np.mean(vec)
        norm = np.linalg.norm(vec)
        return (vec / (norm + 1e-7)).reshape(1, -1) if norm > 0 else None

    def _compare_features(self, feat_a, feat_b):
        if self.use_dnn_face:
            return float(self.face_recognizer.match(feat_a, feat_b, cv2.FaceRecognizerSF_FR_COSINE))
        return float(np.dot(feat_a.flatten(), feat_b.flatten()))

    def reload_known_faces(self):
        """Automatically load pre-authorized images from known_faces/ on robot boot."""
        self.known_profiles.clear()
        if not os.path.isdir(self.known_faces_dir):
            return
        for fname in sorted(os.listdir(self.known_faces_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = cv2.imread(os.path.join(self.known_faces_dir, fname))
            if img is None:
                continue
            faces = self._detect_faces(img)
            if not faces:
                continue
            best_face = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
            feat = self._compute_feature(img, best_face)
            if feat is not None:
                identity = os.path.splitext(fname)[0].replace("_", " ")
                self.known_profiles.setdefault(identity, []).append(feat)
        if self.known_profiles:
            logger.info("Loaded %d authorized profile(s) from disk.", len(self.known_profiles))

    def enroll_face_in_memory(self, frame, name="Authorized Operator"):
        """
        Enroll the clearest visible face strictly in RAM (zero files written to disk).
        Ideal for live testing without leaving personal photos in the project folder.
        """
        faces = self._detect_faces(frame)
        if not faces:
            return False
        best_face = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
        feat = self._compute_feature(frame, best_face)
        if feat is None:
            return False
        self.known_profiles[name] = [feat]
        self._tracks.clear()
        logger.info("Enrolled '%s' in memory (RAM only).", name)
        return True

    def clear_enrolled_faces(self):
        """Remove all RAM profiles and any image files in known_faces/."""
        self.known_profiles.clear()
        self._tracks.clear()
        self._last_emit_ts.clear()
        removed = 0
        if os.path.isdir(self.known_faces_dir):
            for fname in os.listdir(self.known_faces_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    try:
                        os.remove(os.path.join(self.known_faces_dir, fname))
                        removed += 1
                    except OSError:
                        pass
        logger.info("Cleared all enrolled face profiles (disk files removed: %d).", removed)
        return removed

    def _match_identity(self, bgr_img, face_entry):
        if not self.known_profiles:
            return False, "Unknown", 0.0
        feat = self._compute_feature(bgr_img, face_entry)
        if feat is None:
            return False, "Unknown", 0.0

        threshold = self.face_match_threshold if self.use_dnn_face else 0.72
        best_name = "Unknown"
        best_score = -1.0
        for name, ref_list in self.known_profiles.items():
            for ref in ref_list:
                score = self._compare_features(feat, ref)
                if score > best_score:
                    best_score = score
                    best_name = name

        if best_score >= threshold:
            return True, best_name, round(best_score, 3)
        return False, "Unknown", round(best_score, 3)

    # ------------------------------------------------------------------
    # Frame Analysis & Temporal Stabilization
    # ------------------------------------------------------------------
    def analyze(self, frame, raw_detections):
        """
        Enrich Abu Bakr's detector.detect(frame) list with security classifications.
        Returns (enriched_detections, summary_dict).
        """
        frame_h, frame_w = frame.shape[:2]
        observations = []

        for det in raw_detections:
            label = det["label"]
            conf = float(det["confidence"])
            x, y, w, h = [int(v) for v in det["bbox"]]
            x1 = max(0, min(x, frame_w - 1))
            y1 = max(0, min(y, frame_h - 1))
            x2 = max(0, min(x + w, frame_w))
            y2 = max(0, min(y + h, frame_h))
            if (x2 - x1) < 12 or (y2 - y1) < 12:
                continue

            if label == "person":
                person_crop = frame[y1:y2, x1:x2]
                faces = self._detect_faces(person_crop)
                if faces:
                    best_face = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
                    is_known, identity, score = self._match_identity(person_crop, best_face)
                    fx, fy, fw, fh = best_face["bbox"]
                    face_bbox = [x1 + fx, y1 + fy, fw, fh]

                    if is_known:
                        observations.append({
                            "label": "person",
                            "confidence": round(conf, 4),
                            "bbox_xyxy": [x1, y1, x2, y2],
                            "face_bbox": face_bbox,
                            "classification": "AUTHORIZED_PERSON",
                            "identity": identity,
                            "match_score": score,
                            "severity": "CLEAR",
                        })
                    else:
                        observations.append({
                            "label": "person",
                            "confidence": round(conf, 4),
                            "bbox_xyxy": [x1, y1, x2, y2],
                            "face_bbox": face_bbox,
                            "classification": "UNKNOWN_PERSON_ALERT",
                            "identity": "Unknown",
                            "match_score": score,
                            "severity": "HIGH",
                        })
                else:
                    observations.append({
                        "label": "person",
                        "confidence": round(conf, 4),
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "face_bbox": None,
                        "classification": "UNVERIFIED_PERSON",
                        "identity": "Unverified",
                        "match_score": 0.0,
                        "severity": "MEDIUM",
                    })

            elif label in self.threat_objects and conf >= self.min_threat_confidence:
                observations.append({
                    "label": label,
                    "confidence": round(conf, 4),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "face_bbox": None,
                    "classification": "SECURITY_THREAT_OBJECT",
                    "identity": label.upper(),
                    "match_score": 0.0,
                    "severity": "HIGH",
                })
            else:
                # Non-threat background object (e.g., chair, tvmonitor) -> pass through cleanly
                observations.append({
                    "label": label,
                    "confidence": round(conf, 4),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "face_bbox": None,
                    "classification": "NEUTRAL_OBJECT",
                    "identity": label,
                    "match_score": 0.0,
                    "severity": "CLEAR",
                })

        stabilized = self._stabilize_tracks(observations)
        enriched_list = []
        alerts = []
        highest_status = "CLEAR"
        now = time.time()
        should_emit = False

        for trk in stabilized:
            # Suppress single-frame hallucinations for threat objects
            if trk["classification"] == "SECURITY_THREAT_OBJECT" and trk["hits"] < self.confirm_frames:
                continue

            bx1, by1, bx2, by2 = trk["bbox_xyxy"]
            item = {
                "label": trk["label"],
                "confidence": trk["confidence"],
                "bbox": [bx1, by1, bx2 - bx1, by2 - by1],  # Exact Abu Bakr [x, y, w, h] format
                "face_bbox": trk["face_bbox"],
                "classification": trk["classification"],
                "identity": trk["identity"],
                "match_score": trk["match_score"],
                "severity": trk["severity"],
            }
            enriched_list.append(item)

            if trk["severity"] in ("HIGH", "MEDIUM"):
                if trk["severity"] == "HIGH":
                    highest_status = "ALERT_TRIGGERED"
                elif highest_status == "CLEAR":
                    highest_status = "WARNING"

                alerts.append({
                    "classification": item["classification"],
                    "label": item["label"],
                    "identity": item["identity"],
                    "severity": item["severity"],
                    "confidence": item["confidence"],
                    "bbox": item["bbox"],
                })

                key = f"{item['classification']}:{item['label']}:{item['identity']}"
                if (now - self._last_emit_ts.get(key, 0.0)) >= self.alert_cooldown_sec:
                    self._last_emit_ts[key] = now
                    should_emit = True

        summary = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "security_status": highest_status,
            "authorized_profiles_count": len(self.known_profiles),
            "alerts": alerts,
            "should_emit": should_emit,
        }
        return enriched_list, summary

    def _stabilize_tracks(self, observations):
        matched = set()
        next_tracks = []

        for obs in observations:
            best_idx = -1
            best_iou = 0.35
            for idx, trk in enumerate(self._tracks):
                if idx in matched or trk["label"] != obs["label"]:
                    continue
                score = _iou(trk["bbox_xyxy"], obs["bbox_xyxy"])
                if score > best_iou:
                    best_iou = score
                    best_idx = idx

            if best_idx >= 0:
                matched.add(best_idx)
                old = self._tracks[best_idx]
                obs["bbox_xyxy"] = [
                    int(0.6 * o + 0.4 * n) for o, n in zip(old["bbox_xyxy"], obs["bbox_xyxy"])
                ]
                obs["hits"] = old.get("hits", 1) + 1
                obs["missed"] = 0
                # Preserve face identity across brief 1-3 frame head turns
                if (
                    obs["classification"] == "UNVERIFIED_PERSON"
                    and old["classification"] in ("AUTHORIZED_PERSON", "UNKNOWN_PERSON_ALERT")
                    and old.get("hold", 0) < 3
                ):
                    obs["classification"] = old["classification"]
                    obs["identity"] = old["identity"]
                    obs["severity"] = old["severity"]
                    obs["match_score"] = old["match_score"]
                    obs["hold"] = old.get("hold", 0) + 1
                else:
                    obs["hold"] = 0
                next_tracks.append(obs)
            else:
                obs["hits"] = 1
                obs["missed"] = 0
                obs["hold"] = 0
                next_tracks.append(obs)

        for idx, trk in enumerate(self._tracks):
            if idx not in matched:
                trk["missed"] = trk.get("missed", 0) + 1
                if trk["missed"] <= 3:
                    next_tracks.append(trk)

        self._tracks = next_tracks
        return next_tracks


def draw_security_overlay(frame, enriched_detections, summary, fps=0.0, interactive_hint=True):
    """Render unified bounding boxes and top security status bar (in place)."""
    frame_h, frame_w = frame.shape[:2]

    for det in enriched_detections:
        x, y, w, h = det["bbox"]
        cls = det.get("classification", "NEUTRAL_OBJECT")

        if cls == "AUTHORIZED_PERSON":
            color = COLOR_AUTHORIZED
            tag = f"AUTHORIZED: {det['identity']}"
        elif cls == "UNKNOWN_PERSON_ALERT":
            color = COLOR_ALERT
            tag = f"ALERT: UNKNOWN PERSON ({int(det['confidence'] * 100)}%)"
        elif cls == "UNVERIFIED_PERSON":
            color = COLOR_UNVERIFIED
            tag = f"PERSON: UNVERIFIED ({int(det['confidence'] * 100)}%)"
        elif cls == "SECURITY_THREAT_OBJECT":
            color = COLOR_ALERT
            tag = f"THREAT: {det['label'].upper()} ({int(det['confidence'] * 100)}%)"
        else:
            color = (160, 165, 175)
            tag = f"{det['label'].capitalize()}: {int(det['confidence'] * 100)}%"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        if det.get("face_bbox"):
            fx, fy, fw, fh = det["face_bbox"]
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), color, 1)

        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        top = max(34, y - th - baseline - 6)
        cv2.rectangle(frame, (x, top), (min(frame_w, x + tw + 8), top + th + baseline + 6), color, -1)
        cv2.putText(
            frame,
            tag,
            (x + 4, top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Top HUD Bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame_w, 30), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    status = summary.get("security_status", "CLEAR")
    status_color = (
        COLOR_ALERT
        if status == "ALERT_TRIGGERED"
        else (COLOR_UNVERIFIED if status == "WARNING" else COLOR_AUTHORIZED)
    )
    controls = " | [E] Enroll RAM  [D] Clear  [Q] Quit" if interactive_hint else ""
    hud = (
        f"FPS: {fps:.1f} | SECURITY: {status} | "
        f"Profiles: {summary.get('authorized_profiles_count', 0)}{controls}"
    )
    cv2.putText(frame, hud, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1, cv2.LINE_AA)
    return frame