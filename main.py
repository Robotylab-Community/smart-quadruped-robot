import asyncio
import datetime
import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VISION_CANDIDATES = [
    os.path.join(BASE_DIR, "vision"),
    os.path.join(BASE_DIR, "robot_vision"),
    os.path.join(os.path.dirname(BASE_DIR), "vision"),
    os.path.join(os.path.dirname(BASE_DIR), "robot_vision"),
]
for _vdir in VISION_CANDIDATES:
    if os.path.isdir(_vdir) and _vdir not in sys.path:
        sys.path.insert(0, _vdir)

import config as vision_config  # noqa: E402
import image_processing as ip  # noqa: E402
from alert_logic import AlertLogicEngine, draw_security_overlay  # noqa: E402
from camera import CameraManager  # noqa: E402
from detector import ObjectDetector, draw_detections  # noqa: E402

# --------------------------------------------------
# 1. نظام حفظ السجلات في ملف نصي (Log System)
# --------------------------------------------------
LOG_FILE = os.path.join(BASE_DIR, "robot_logs.txt")


def write_log(event_type: str, message: str) -> None:
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] [{event_type}] {message}\n"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(log_entry)
    print(log_entry.strip())


# --------------------------------------------------
# 2. إدارة اتصالات الـ WebSocket
# --------------------------------------------------
class ConnectionManager:
    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)
        write_log("SYSTEM", "تم اتصال واجهة مستخدم جديدة.")

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        write_log("SYSTEM", "انقطع اتصال الواجهة.")

    async def broadcast(self, data: dict[str, Any]) -> None:
        message = json.dumps(data, ensure_ascii=False)
        stale: list[WebSocket] = []
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception:
                stale.append(connection)
        for connection in stale:
            self.disconnect(connection)


manager = ConnectionManager()


# --------------------------------------------------
# 3. تشغيل موديول الرؤية والأمان (Vision & Security)
# --------------------------------------------------
class VisionRuntime:
    def __init__(self) -> None:
        self.camera: Optional[CameraManager] = None
        self.detector: Optional[ObjectDetector] = None
        self.alert_engine: Optional[AlertLogicEngine] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_detections: list[dict[str, Any]] = []
        self.latest_summary: dict[str, Any] = {
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "security_status": "CLEAR",
            "authorized_profiles_count": 0,
            "alerts": [],
            "should_emit": False,
        }
        self.frame_counter = 0

    def start(self) -> None:
        try:
            self.detector = ObjectDetector(
                vision_config.MODEL_PROTOTXT,
                vision_config.MODEL_WEIGHTS,
                confidence_threshold=vision_config.CONFIDENCE_THRESHOLD,
                person_only=vision_config.PERSON_ONLY_MODE,
                num_threads=vision_config.CPU_THREADS,
            )
        except Exception as exc:
            write_log("WARN", f"تعذر تحميل نموذج MobileNet SSD: {exc}")
            self.detector = None

        if getattr(vision_config, "ENABLE_ALERT_LOGIC", True) and self.detector is not None:
            try:
                self.alert_engine = AlertLogicEngine(
                    known_faces_dir=vision_config.KNOWN_FACES_DIR,
                    yunet_model_path=vision_config.YUNET_MODEL_PATH,
                    sface_model_path=vision_config.SFACE_MODEL_PATH,
                    threat_objects=vision_config.THREAT_OBJECTS,
                    min_threat_confidence=vision_config.THREAT_MIN_CONFIDENCE,
                    face_match_threshold=vision_config.FACE_MATCH_THRESHOLD,
                    confirm_frames=vision_config.ALERT_CONFIRM_FRAMES,
                    alert_cooldown_sec=vision_config.ALERT_COOLDOWN_SECONDS,
                    num_threads=vision_config.CPU_THREADS,
                )
            except Exception as exc:
                write_log("WARN", f"تعذر تشغيل AlertLogicEngine: {exc}")
                self.alert_engine = None

        try:
            self.camera = CameraManager(
                camera_type=vision_config.CAMERA_TYPE,
                index=vision_config.CAMERA_INDEX,
                width=vision_config.FRAME_WIDTH,
                height=vision_config.FRAME_HEIGHT,
                fps=vision_config.CAMERA_FPS,
                video_path=vision_config.VIDEO_PATH,
                loop=vision_config.VIDEO_LOOP,
            ).start()
            write_log("SYSTEM", f"تم تشغيل الكاميرا ({vision_config.CAMERA_TYPE}).")
        except Exception as exc:
            write_log("WARN", f"تعذر فتح الكاميرا الحالية: {exc}")
            self.camera = None

    def step(self) -> Optional[np.ndarray]:
        frame: Optional[np.ndarray] = None
        if self.camera is not None:
            ok, cam_frame = self.camera.read()
            if ok and cam_frame is not None:
                frame = cam_frame

        if frame is None:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                "Vision / Gazebo Stream Ready",
                (25, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        self.frame_counter += 1
        every_n = max(1, int(getattr(vision_config, "PROCESS_EVERY_N_FRAMES", 2)))

        if self.detector is not None and self.frame_counter % every_n == 0:
            proc_frame = ip.enhance(frame) if getattr(vision_config, "USE_ENHANCEMENT", False) else frame
            raw_detections = self.detector.detect(proc_frame)
            if self.alert_engine is not None:
                self.latest_detections, self.latest_summary = self.alert_engine.analyze(proc_frame, raw_detections)
            else:
                self.latest_detections = raw_detections
                self.latest_summary = {
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "security_status": "CLEAR",
                    "authorized_profiles_count": 0,
                    "alerts": [],
                    "should_emit": False,
                }

        annotated = frame.copy()
        if self.alert_engine is not None:
            draw_security_overlay(annotated, self.latest_detections, self.latest_summary, interactive_hint=False)
        elif self.latest_detections:
            draw_detections(annotated, self.latest_detections)

        self.latest_frame = annotated
        return annotated

    def stop(self) -> None:
        if self.camera is not None:
            self.camera.stop()
            self.camera = None


runtime = VisionRuntime()


async def telemetry_loop() -> None:
    while True:
        runtime.step()
        alerts = runtime.latest_summary.get("alerts", [])
        alert_text = None
        if alerts:
            first = alerts[0]
            alert_text = f"{first.get('classification')}: {first.get('identity')} ({first.get('label')})"
            if runtime.latest_summary.get("should_emit"):
                write_log("VISION_ALERT", alert_text)

        await manager.broadcast({
            "timestamp": runtime.latest_summary.get("timestamp"),
            "security_status": runtime.latest_summary.get("security_status", "CLEAR"),
            "objects": runtime.latest_detections,
            "objects_count": len(runtime.latest_detections),
            "alerts": alerts,
            "alert": alert_text,
        })
        await asyncio.sleep(0.1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime.start()
    task = asyncio.create_task(telemetry_loop())
    try:
        yield
    finally:
        task.cancel()
        runtime.stop()


app = FastAPI(lifespan=lifespan)


# --------------------------------------------------
# 4. استقبال بيانات DataSender وتنبيهات الذكاء الاصطناعي
# --------------------------------------------------
class AIAlertModel(BaseModel):
    timestamp: Optional[str] = None
    objects: list[dict[str, Any]] = []
    security_status: Optional[str] = None
    alerts: list[dict[str, Any]] = []
    alert_type: Optional[str] = None
    description: Optional[str] = None


@app.post("/api/ai_alert")
async def receive_ai_alert(payload: AIAlertModel) -> dict[str, str]:
    alerts = list(payload.alerts)
    if payload.alert_type or payload.description:
        alerts.append({
            "classification": payload.alert_type or "AI_ALERT",
            "identity": payload.description or "",
            "label": payload.alert_type or "alert",
            "severity": "HIGH",
        })

    status = payload.security_status or ("ALERT_TRIGGERED" if alerts else "CLEAR")
    summary_msg = (
        f"Status={status} | Objects={len(payload.objects)} | "
        f"Alerts={len(alerts)} | {payload.description or ''}".strip()
    )
    write_log("AI_ALERT", summary_msg)

    first_alert_text = None
    if alerts:
        top = alerts[0]
        first_alert_text = f"{top.get('classification', 'ALERT')}: {top.get('identity') or top.get('label') or ''}"

    await manager.broadcast({
        "timestamp": payload.timestamp or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "security_status": status,
        "objects": payload.objects,
        "objects_count": len(payload.objects),
        "alerts": alerts,
        "alert": first_alert_text,
    })
    return {"status": "success"}


# --------------------------------------------------
# 5. واجهة التحكم (HTML / CSS / JS)
# --------------------------------------------------
html_page = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>لوحة تحكم الروبوت المركزية</title>
    <style>
        :root {
            --bg: #111317;
            --card: #1a1e24;
            --border: #2b313b;
            --text: #f3f4f6;
            --muted: #9ca3af;
            --green: #22c55e;
            --yellow: #eab308;
            --red: #ef4444;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            padding: 20px;
            font-family: Tahoma, Arial, sans-serif;
            background: var(--bg);
            color: var(--text);
            text-align: right;
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 20px;
            padding-bottom: 12px;
            border-bottom: 1px solid var(--border);
        }
        .header h1 { margin: 0; font-size: 22px; }
        .ws-badge {
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: bold;
            background: rgba(239, 68, 68, 0.15);
            color: var(--red);
            border: 1px solid rgba(239, 68, 68, 0.4);
        }
        .ws-badge.connected {
            background: rgba(34, 197, 94, 0.15);
            color: var(--green);
            border-color: rgba(34, 197, 94, 0.4);
        }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
            gap: 18px;
        }
        .card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 18px;
        }
        .card h2 { margin: 0 0 14px 0; font-size: 17px; color: #93c5fd; }
        .video-box {
            width: 100%;
            aspect-ratio: 4 / 3;
            object-fit: cover;
            border-radius: 8px;
            background: #090b0e;
            border: 1px solid var(--border);
        }
        .metric {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
            font-size: 15px;
        }
        .metric:last-child { border-bottom: none; }
        .status-pill {
            padding: 4px 10px;
            border-radius: 6px;
            font-weight: bold;
            font-size: 13px;
            background: rgba(34, 197, 94, 0.15);
            color: var(--green);
        }
        .status-pill.warning {
            background: rgba(234, 179, 8, 0.18);
            color: var(--yellow);
        }
        .status-pill.alert {
            background: rgba(239, 68, 68, 0.2);
            color: var(--red);
        }
        .btn-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
            margin-top: 8px;
        }
        button {
            border: none;
            border-radius: 8px;
            padding: 12px;
            font-size: 16px;
            font-weight: bold;
            cursor: pointer;
            color: #fff;
            background: #2563eb;
        }
        button:hover { opacity: 0.92; }
        .btn-stop { background: #4b5563; }
        .btn-estop {
            width: 100%;
            margin-top: 12px;
            padding: 14px;
            font-size: 16px;
            background: var(--red);
        }
        .objects-list {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 10px;
        }
        .obj-tag {
            background: #252b34;
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 6px 10px;
            font-size: 13px;
        }
        .log-box {
            background: #0d1015;
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 12px;
            max-height: 220px;
            overflow-y: auto;
            font-family: Consolas, monospace;
            font-size: 13px;
            direction: ltr;
            text-align: left;
        }
        .log-item {
            padding: 4px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
        }
        .log-item.alert-log { color: #fca5a5; font-weight: bold; }
        .muted { color: var(--muted); font-size: 13px; }
    </style>
</head>
<body>
    <div class="header">
        <h1>لوحة تحكم الروبوت المركزية</h1>
        <span id="ws_badge" class="ws-badge">غير متصل</span>
    </div>

    <div class="grid">
        <div class="card">
            <h2>البث المرئي والكشف الحي</h2>
            <img src="/video_feed" class="video-box" alt="Live Camera Feed">
        </div>

        <div class="card">
            <h2>حالة الأمان والرؤية (AI Telemetry)</h2>
            <div class="metric">
                <span>حالة الأمان:</span>
                <span id="sec_status" class="status-pill">CLEAR</span>
            </div>
            <div class="metric">
                <span>عدد الأجسام المكتشفة:</span>
                <strong id="obj_count">0</strong>
            </div>
            <div class="metric">
                <span>آخر تحديث:</span>
                <span id="last_update" class="muted">--</span>
            </div>
            <div style="margin-top: 12px;">
                <span class="muted">الأجسام والتصنيفات الحالية:</span>
                <div id="objects_list" class="objects-list">
                    <span class="muted">لا توجد أجسام حالياً</span>
                </div>
            </div>
        </div>

        <div class="card">
            <h2>التحكم اليدوي</h2>
            <div class="btn-grid">
                <div></div>
                <button onclick="sendCommand('FORWARD')">⬆️</button>
                <div></div>
                <button onclick="sendCommand('LEFT')">⬅️</button>
                <button class="btn-stop" onclick="sendCommand('STOP')">⏹️</button>
                <button onclick="sendCommand('RIGHT')">➡️</button>
                <div></div>
                <button onclick="sendCommand('BACKWARD')">⬇️</button>
                <div></div>
            </div>
            <button class="btn-estop" onclick="sendCommand('EMERGENCY_STOP')">🚨 إيقاف طوارئ (E-STOP)</button>
            <p id="last_cmd" class="muted" style="margin-top: 10px;">آخر أمر مرسل: لا يوجد</p>
        </div>

        <div class="card" style="grid-column: 1 / -1;">
            <h2>سجل التنبيهات والأحداث المباشرة</h2>
            <div id="event_log" class="log-box">
                <div class="log-item">[SYSTEM] Waiting for live telemetry & alerts...</div>
            </div>
        </div>
    </div>

    <script>
        const wsBadge = document.getElementById("ws_badge");
        const secStatusEl = document.getElementById("sec_status");
        const objCountEl = document.getElementById("obj_count");
        const lastUpdateEl = document.getElementById("last_update");
        const objectsListEl = document.getElementById("objects_list");
        const eventLogEl = document.getElementById("event_log");
        const lastCmdEl = document.getElementById("last_cmd");

        let ws;
        let lastAlertSignature = "";

        function addLog(text, isAlert = false) {
            const now = new Date().toLocaleTimeString("en-GB");
            const div = document.createElement("div");
            div.className = "log-item" + (isAlert ? " alert-log" : "");
            div.textContent = `[${now}] ${text}`;
            eventLogEl.prepend(div);
            while (eventLogEl.children.length > 80) {
                eventLogEl.removeChild(eventLogEl.lastChild);
            }
        }

        function updateSecurityBadge(status) {
            const normalized = (status || "CLEAR").toUpperCase();
            secStatusEl.textContent = normalized;
            secStatusEl.className = "status-pill";
            if (normalized === "ALERT_TRIGGERED") {
                secStatusEl.classList.add("alert");
            } else if (normalized === "WARNING") {
                secStatusEl.classList.add("warning");
            }
        }

        function renderObjects(objects) {
            if (!Array.isArray(objects) || objects.length === 0) {
                objectsListEl.innerHTML = '<span class="muted">لا توجد أجسام حالياً</span>';
                return;
            }
            objectsListEl.innerHTML = "";
            objects.slice(0, 12).forEach((obj) => {
                const label = obj.label || "object";
                const identity = obj.identity && obj.identity !== label ? ` (${obj.identity})` : "";
                const cls = obj.classification ? ` [${obj.classification}]` : "";
                const conf = typeof obj.confidence === "number" ? ` ${Math.round(obj.confidence * 100)}%` : "";
                const tag = document.createElement("span");
                tag.className = "obj-tag";
                tag.textContent = `${label}${identity}${conf}${cls}`;
                objectsListEl.appendChild(tag);
            });
        }

        function connectWS() {
            const protocol = location.protocol === "https:" ? "wss:" : "ws:";
            ws = new WebSocket(`${protocol}//${location.host}/ws`);

            ws.onopen = () => {
                wsBadge.textContent = "متصل مباشر";
                wsBadge.classList.add("connected");
                addLog("WebSocket connected.");
            };

            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                if (data.security_status) updateSecurityBadge(data.security_status);

                const objects = Array.isArray(data.objects) ? data.objects : [];
                const count = typeof data.objects_count === "number" ? data.objects_count : objects.length;
                objCountEl.textContent = count;
                renderObjects(objects);

                lastUpdateEl.textContent = data.timestamp || new Date().toLocaleTimeString("ar-EG");

                const alerts = Array.isArray(data.alerts) ? data.alerts : [];
                if (alerts.length > 0) {
                    const top = alerts[0];
                    const sig = JSON.stringify(alerts);
                    if (sig !== lastAlertSignature) {
                        lastAlertSignature = sig;
                        addLog(`ALERT [${top.classification || "THREAT"}]: ${top.identity || top.label || "Unknown"}`, true);
                    }
                } else if (data.alert) {
                    if (data.alert !== lastAlertSignature) {
                        lastAlertSignature = data.alert;
                        addLog(`ALERT: ${data.alert}`, true);
                    }
                } else {
                    lastAlertSignature = "";
                }
            };

            ws.onclose = () => {
                wsBadge.textContent = "غير متصل - إعادة محاولة...";
                wsBadge.classList.remove("connected");
                addLog("WebSocket disconnected. Reconnecting in 2s...");
                setTimeout(connectWS, 2000);
            };
        }

        function sendCommand(command) {
            if (!ws || ws.readyState !== WebSocket.OPEN) {
                addLog(`Failed to send ${command}: WebSocket not connected.`, true);
                return;
            }
            ws.send(JSON.stringify({ command }));
            lastCmdEl.textContent = `آخر أمر مرسل: ${command}`;
            addLog(`CMD -> ${command}`, command === "EMERGENCY_STOP");
        }

        connectWS();
    </script>
</body>
</html>
"""


# --------------------------------------------------
# 6. بث الفيديو والواجهة والـ WebSocket
# --------------------------------------------------
async def generate_frames():
    while True:
        frame = runtime.latest_frame if runtime.latest_frame is not None else runtime.step()
        if frame is not None:
            frame_bytes = ip.compress_to_jpeg(frame, quality=75)
            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
        await asyncio.sleep(0.04)


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/")
async def get() -> HTMLResponse:
    return HTMLResponse(html_page)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await manager.connect(websocket)
    try:
        while True:
            data_str = await websocket.receive_text()
            data = json.loads(data_str)
            command = data.get("command")
            if command:
                write_log("COMMAND", f"تم استقبال أمر حركة: {command}")
    except WebSocketDisconnect:
        manager.disconnect(websocket)