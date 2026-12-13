# Smart Quadruped Robot

> **Project Status:** This project is actively **under development**. Features, hardware configurations, and modules are continuously being refined. If you encounter any bugs, setup errors, or have suggestions, please report them in the **[Issues](https://github.com/Robotylab-Community/smart-quadruped-robot/issues)** tab.

An autonomous, AI-enabled quadruped robot combining custom mechanical design, embedded motion control, and real-time edge computer vision. Powered locally on a **Raspberry Pi 4**, the robot navigates dynamic environments while detecting objects, verifying authorized personnel via facial recognition, and streaming structured security telemetry to the control interface.

---

## Key Capabilities

- **Quadruped Locomotion & Mechanical Architecture (`stl parts.zip`):** Custom four-legged 3D-printable chassis engineered for stability, balanced weight distribution, and forward camera mounting.
- **Real-Time Edge Vision (`vision/`):** Runs locally on Raspberry Pi 4 CPU using **OpenCV DNN** without external GPUs or cloud dependencies.
- **Object Detection & Tracking:** Uses **MobileNet SSD** and an IoU object tracker (`tracker.py`) to detect 20 object classes in real time, assign persistent object IDs across frames, and flag designated threat items.
- **Facial Recognition & Identity Verification:** Integrates **YuNet** (face detection) and **SFace** (128-D face recognition) to distinguish between `AUTHORIZED_PERSON` and `UNKNOWN_PERSON_ALERT`.
- **Anti-Flicker Temporal Stabilization:** Combines Intersection-over-Union (IoU) bounding-box tracking, multi-frame confirmation, and alert cooldowns to minimize false alarms.
- **Privacy-First & Headless Ready:** Supports headless SSH execution (`SHOW_CAMERA_WINDOW = False`) and RAM-only face enrollment during testing so no biometric photos are written to disk.
- **Modular Control Telemetry:** Outputs standardized JSON payloads over **UDP**, **HTTP POST**, or local **JSONL** logs.

---

## Repository Structure

    smart-quadruped-robot/
    ├── README.md                  # Project overview, setup guide, and documentation
    ├── LICENSE                    # Apache License 2.0
    ├── stl parts.zip              # 3D-printable mechanical chassis and leg CAD/STL files
    └── vision/                    # Computer vision & security alert subsystem
        ├── main.py                # Main pipeline orchestrator & CLI entrypoint
        ├── camera.py              # Threaded unified camera interface (Pi Camera, USB, webcam, video)
        ├── detector.py            # MobileNet SSD object detector
        ├── tracker.py             # Multi-frame IoU object tracker (persistent object IDs)
        ├── alert_logic.py         # Facial recognition, IoU tracking, and security alert engine
        ├── image_processing.py    # Frame preprocessing and CLAHE low-light enhancement
        ├── data_sender.py         # JSON payload builder and UDP/HTTP/file transmitter
        ├── config.py              # Centralized runtime configuration
        ├── requirements.txt       # Python dependencies (OpenCV 4.x, NumPy)
        ├── known_faces/           # Optional reference images for pre-authorized personnel
        ├── models/                # AI model weights (fetched via download_models.py)
        ├── output/                # Runtime logs and saved snapshots
        ├── tests/                 # Automated unit test suite
        └── utils/
            ├── download_models.py # Automated downloader for MobileNet SSD, YuNet, and SFace
            ├── fps.py             # Real-time frame rate counter
            └── logger.py          # Standardized logging utility

---

## System Architecture

1. **Mechanical & Structural Layer (`stl parts.zip`):** Custom 4-legged frame housing actuators, power distribution, and a front-mounted camera module.
2. **Hardware & Edge Compute Layer:** **Raspberry Pi 4** paired with a **Pi Camera Module** or **USB Webcam** running Linux (64-bit).
3. **Vision & Security AI Layer (`vision/`):**
   - Captures and preprocesses frames (`camera.py`, `image_processing.py`).
   - Detects objects and people (`detector.py`).
   - Verifies facial identity and evaluates security rules (`alert_logic.py`).
   - Assigns persistent cross-frame object IDs (`tracker.py`).
4. **Communication & Control Layer (`data_sender.py`):** Transmits real-time JSON packets containing bounding boxes (`[x, y, width, height]`), tracking IDs, identity classifications, and `security_status` (`CLEAR`, `WARNING`, or `ALERT_TRIGGERED`) to the robot controller.

---

## Getting Started

### 1. Clone the Repository

    git clone https://github.com/Robotylab-Community/smart-quadruped-robot.git
    cd smart-quadruped-robot/vision

### 2. Install Dependencies

**On Laptop (Windows / macOS / Linux):**

    python -m venv venv
    # Windows: venv\Scripts\activate
    # macOS/Linux: source venv/bin/activate
    pip install -r requirements.txt

**On Raspberry Pi 4:**

    sudo apt update && sudo apt install -y python3-opencv python3-numpy python3-picamera2

### 3. Download AI Models

    python utils/download_models.py

This downloads `MobileNetSSD_deploy` (prototxt & caffemodel), `face_detection_yunet_2023mar.onnx`, and `face_recognition_sface_2021dec.onnx` into `vision/models/`.

### 4. Run the Vision & Security Pipeline

    python main.py

**Live Testing Shortcuts (when `SHOW_CAMERA_WINDOW = True`):**

- `E` — Enroll visible face in **RAM only** as an authorized user
- `D` — Clear all enrolled faces from memory and disk
- `S` — Save a timestamped snapshot to `vision/output/`
- `Q` — Quit safely

---

## Contributing & Reporting Issues

This repository is an active work in progress. If you run into any bugs, installation problems, or unexpected behavior:

1. Check existing tickets in the **[Issues](https://github.com/Robotylab-Community/smart-quadruped-robot/issues)** section to see if it has already been reported.
2. Open a **New Issue** with a clear description of the problem, steps to reproduce it, and your environment details (OS, Python version, Raspberry Pi or Laptop).

---

## Team

- **Sara Mahfouz** — AI Security Engine, Facial Recognition & Alert Logic (`alert_logic.py`)
- **Abubakr Mohabbek** — Core Computer Vision, Object Detection & Tracking (`detector.py`, `camera.py`, `main.py`)
- **Liwaa** — System Integration, Control Interface & Network Telemetry (`data_sender.py`)
- **Sara Kamel** — Mechanical Design & Robot Illustrations

---

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
