"""
utils/download_models.py
------------------------
Downloads MobileNet SSD + YuNet + SFace ONNX model files into the models/ folder.

Run from the robot_vision folder:
    python utils/download_models.py
"""

import os
import sys
import urllib.request

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_DIR, "models")

# Each file has a list of mirrors. The first one that works is used.
FILES = {
    "MobileNetSSD_deploy.prototxt": {
        "min_size": 10_000,
        "urls": [
            "https://raw.githubusercontent.com/PINTO0309/MobileNet-SSD-RealSense/master/caffemodel/MobileNetSSD/MobileNetSSD_deploy.prototxt",
            "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt",
        ],
    },
    "MobileNetSSD_deploy.caffemodel": {
        "min_size": 5_000_000,
        "urls": [
            "https://github.com/PINTO0309/MobileNet-SSD-RealSense/raw/master/caffemodel/MobileNetSSD/MobileNetSSD_deploy.caffemodel",
        ],
    },
    "face_detection_yunet_2023mar.onnx": {
        "min_size": 100_000,
        "urls": [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
    },
    "face_recognition_sface_2021dec.onnx": {
        "min_size": 10_000_000,
        "urls": [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        ],
    },
}


def download(url, destination):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response, open(destination, "wb") as out:
        while True:
            chunk = response.read(64 * 1024)
            if not chunk:
                break
            out.write(chunk)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    all_ok = True

    for name, info in FILES.items():
        destination = os.path.join(MODEL_DIR, name)
        if os.path.exists(destination) and os.path.getsize(destination) >= info["min_size"]:
            print("[OK] Already exists: %s" % name)
            continue

        done = False
        for url in info["urls"]:
            try:
                print("Downloading %s ..." % name)
                download(url, destination)
                if os.path.getsize(destination) < info["min_size"]:
                    raise ValueError("file is too small, probably not the real file")
                print("[OK] Saved: %s" % destination)
                done = True
                break
            except Exception as exc:
                print("  failed (%s): %s" % (url, exc))
                if os.path.exists(destination):
                    os.remove(destination)
        if not done:
            all_ok = False
            print("[ERROR] Could not download %s. See the README (model section) to download it by hand." % name)

    if not all_ok:
        sys.exit(1)
    print("All model files are ready in: %s" % MODEL_DIR)


if __name__ == "__main__":
    main()
