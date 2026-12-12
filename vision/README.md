# 🤖 Robot Vision

**نظام رؤية حاسوبية للروبوت:** يلتقط الفيديو من الكاميرا، يكتشف الأشخاص والأجسام بنموذج **MobileNet SSD**، يرسم المربعات ونسبة الثقة على الصورة، ويرسل النتائج بصيغة **JSON** لباقي أجزاء الروبوت.

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white">
  <img alt="Raspberry Pi" src="https://img.shields.io/badge/Raspberry%20Pi-4-A22846?logo=raspberrypi&logoColor=white">
  <img alt="Platforms" src="https://img.shields.io/badge/Windows%20%7C%20macOS%20%7C%20Linux-supported-2ea44f">
</p>

---

## 📑 المحتويات

1. [المميزات](#-المميزات)
2. [كيف يعمل](#-كيف-يعمل)
3. [هيكل المشروع](#-هيكل-المشروع)
4. [التشغيل السريع على اللابتوب](#-التشغيل-السريع-على-اللابتوب)
5. [التشغيل على Raspberry Pi 4](#-التشغيل-على-raspberry-pi-4)
6. [الإعدادات](#️-الإعدادات)
7. [صيغة النتائج وإرسالها](#-صيغة-النتائج-وإرسالها)
8. [الاختبارات](#-الاختبارات)
9. [حل المشاكل الشائعة](#-حل-المشاكل-الشائعة)
10. [خطة التطوير](#️-خطة-التطوير)

---

## ✨ المميزات

- 🎥 **كود واحد لكل الكاميرات:** كاميرا اللابتوب، USB Webcam، Raspberry Pi Camera، أو ملف فيديو. التبديل من `config.py` فقط.
- 🧠 **كشف 20 فئة** منها `person` و`car` و`dog` و`chair` و`bottle`، مع وضع **للأشخاص فقط**.
- 🔢 **تتبّع الأجسام:** كل جسم يأخذ رقماً ثابتاً (`#1`، `#2`...) بين الإطارات، فيعرف الروبوت أنه نفس الشخص وليس شخصاً جديداً.
- ⚡ **خفيف وسريع:** يعمل على CPU بدون TensorFlow أو PyTorch، ويكشف كل N إطار لتوفير المعالج، ويقرأ الكاميرا في Thread منفصل.
- 📤 **إرسال مرن للنتائج:** ملف، Terminal، HTTP، أو UDP، في الخلفية حتى لا يبطئ الكاميرا.
- 🛡️ **متين:** فشل الإرسال أو غياب الشاشة لا يوقف الكاميرا، والكاميرا تُغلق دائماً بشكل سليم.
- ⌨️ **خيارات من سطر الأوامر** واختبارات تلقائية (35 اختباراً) لا تحتاج كاميرا.
- 🖼️ **أدوات معالجة صور جاهزة:** Grayscale، Resize، Blur، Canny، CLAHE، ضغط JPEG.

---

## 🔄 كيف يعمل

```text
 ┌──────────┐    frame    ┌────────────┐  detections  ┌───────────────┐   JSON   ┌───────────────────┐
 │  Camera  │ ──────────► │  Detector  │ ───────────► │  Draw + FPS   │ ───────► │    Data Sender    │
 │ camera.py│             │detector.py │              │   (window)    │          │ file/http/udp/... │
 └──────────┘             └────────────┘              └───────────────┘          └───────────────────┘
```

### لماذا MobileNet SSD؟

| | |
|---|---|
| **الحجم** | حوالي 23 MB فقط |
| **السرعة** | تقريباً 5–10 إطار/ثانية على Raspberry Pi 4 (بدقة 640x480 و`PROCESS_EVERY_N_FRAMES = 2`) |
| **المتطلبات** | OpenCV فقط (وحدة DNN) |
| **بدائل أقوى لاحقاً** | YOLOv8n / YOLO11n بصيغة NCNN أو TFLite (تحتاج مكتبات إضافية) |

> ⚠️ **مهم:** استخدم OpenCV **4.x**. النسخة 5.x لا تحتوي على محمّل Caffe الذي يحتاجه النموذج، لذلك `requirements.txt` يثبّت `<5`.

---

## 📁 هيكل المشروع

```text
vision/                   # داخل مستودع smart-quadruped-robot
├── main.py               # نقطة التشغيل
├── camera.py             # مدير الكاميرا (webcam / usb / picamera / video)
├── detector.py           # الكشف بـ MobileNet SSD + رسم المربعات
├── tracker.py            # تتبّع الأجسام وإعطاؤها أرقاماً ثابتة
├── image_processing.py   # دوال معالجة الصور
├── data_sender.py        # تحويل النتائج إلى JSON وإرسالها
├── config.py             # كل الإعدادات في مكان واحد
├── requirements.txt
├── models/               # ملفات النموذج (.prototxt و .caffemodel)
├── output/               # detections.jsonl واللقطات
├── tests/                # الاختبارات التلقائية
└── utils/
    ├── fps.py            # عدّاد FPS
    ├── logger.py         # إعداد الـ logging
    └── download_models.py# تنزيل ملفات النموذج
```

---

## 🚀 التشغيل السريع على اللابتوب

**المتطلبات:** Python 3.9 أو أحدث، وكاميرا (أو ملف فيديو للتجربة).

### 1. تنزيل المشروع

```bash
git clone https://github.com/Robotylab-Community/smart-quadruped-robot.git
cd smart-quadruped-robot/vision
```

> 💡 تأكد أنك **داخل** مجلد المشروع (مجلد `vision` الذي يحتوي `main.py`) قبل تنفيذ أي أمر.

### 2. إنشاء البيئة الافتراضية وتثبيت المكتبات

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> 💡 إذا رفض PowerShell تشغيل `Activate.ps1`، نفّذ مرة واحدة:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
> أو شغّل البرنامج مباشرة بدون تفعيل: `.\venv\Scripts\python.exe main.py`

> ⚠️ لا تنقل مجلد `venv` من مكان لآخر، فهو يحفظ مساره الأصلي. إذا نقلت المشروع، احذف `venv` وأنشئه من جديد بنفس الأوامر أعلاه.

### 3. تنزيل النموذج (إذا لم يكن موجوداً)

```bash
python utils/download_models.py
```

### 4. التشغيل

```bash
python main.py
```

| الزر | الوظيفة |
|:---:|---|
| <kbd>Q</kbd> | إغلاق البرنامج (أو أغلق النافذة بزر ✕) |
| <kbd>S</kbd> | حفظ لقطة في مجلد `output/` |
| <kbd>E</kbd> | تسجيل الوجه الظاهر كشخص مصرّح له (في الذاكرة فقط، يُمسح عند الإغلاق) |
| <kbd>D</kbd> | مسح الوجوه المسجّلة فوراً |
| <kbd>Ctrl</kbd>+<kbd>C</kbd> | الإيقاف من الـ Terminal (عند التشغيل بدون نافذة) |

**اختيار الكاميرا** في `config.py`:

| الحالة | الإعداد |
|---|---|
| كاميرا اللابتوب | `CAMERA_TYPE = "webcam"` و`CAMERA_INDEX = 0` |
| USB Webcam | `CAMERA_TYPE = "usb"` و`CAMERA_INDEX = 1` (أو `2`) |
| تجربة بدون كاميرا | `CAMERA_TYPE = "video"` و`VIDEO_PATH = "path/to/video.mp4"` |

### خيارات سطر الأوامر

بدل تعديل `config.py` كل مرة، يمكنك تمرير الخيارات مباشرة (ما لا تكتبه يبقى من `config.py`):

```bash
python main.py --camera usb --index 1        # USB Webcam رقم 1
python main.py --video test.mp4 --no-window  # ملف فيديو بدون نافذة
python main.py --person-only --confidence 0.6
python main.py --send console                # اطبع JSON في الـ Terminal
python main.py --help                        # كل الخيارات
```

| الخيار | المعنى |
|---|---|
| `--camera` / `--index` / `--video` | نوع الكاميرا ورقمها، أو ملف فيديو |
| `--no-window` | بدون نافذة (روبوت بدون شاشة) |
| `--person-only` / `--confidence` | الأشخاص فقط / أقل نسبة ثقة |
| `--send` | `none` / `console` / `file` / `http` / `udp` |
| `--every N` | الكشف كل N إطار |
| `--no-tracking` / `--no-thread` | إيقاف التتبّع / إيقاف قراءة الكاميرا في Thread |
| `--no-alerts` | إيقاف نظام الأمان والتنبيهات (التعرّف على الوجوه، `alert_logic.py`) |
| `--max-frames N` | التوقف بعد N إطار (مفيد للتجربة وقياس الـ FPS) |
| `--debug` | رسائل تفصيلية |

عند الإغلاق يطبع البرنامج **متوسط الـ FPS الحقيقي** للتشغيل كله، استعمله لمقارنة الإعدادات.

---

## 🍓 التشغيل على Raspberry Pi 4

<details>
<summary><b>الخطوة 1: تثبيت Raspberry Pi OS</b></summary>

1. حمّل **Raspberry Pi Imager** من الموقع الرسمي: https://www.raspberrypi.com/software/
2. ضع بطاقة microSD (يفضّل 32GB أو أكثر) في الكمبيوتر.
3. اختر الجهاز **Raspberry Pi 4**، ثم النظام **Raspberry Pi OS (64-bit)**، ثم البطاقة.
4. من إعدادات التخصيص (⚙️): اسم المستخدم وكلمة المرور، شبكة Wi-Fi، وفعّل **SSH** إن أردت التحكم عن بُعد.
5. اضغط **Write**، ضع البطاقة في الـ Pi، شغّله وانتظر دقيقتين.

</details>

<details>
<summary><b>الخطوة 2: توصيل كاميرا Raspberry Pi واختبارها</b></summary>

1. أطفئ الـ Pi تماماً قبل توصيل الكاميرا.
2. ارفع القفل البلاستيكي لمنفذ **CAMERA** (وليس DISPLAY).
3. أدخل الشريط بحيث تكون الأطراف المعدنية باتجاه منفذ HDMI، ثم أغلق القفل.
4. شغّل الـ Pi. في الإصدار الحديث (Bookworm) تعمل الكاميرا تلقائياً.
5. اختبرها:

```bash
rpicam-hello -t 5000      # في الإصدارات الأقدم: libcamera-hello
```

</details>

<details>
<summary><b>الخطوة 3: تثبيت المكتبات</b></summary>

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y python3-opencv python3-numpy python3-picamera2
python3 -c "import cv2; print(cv2.__version__)"   # يجب أن يبدأ بـ 4
```

> على الـ Pi يُفضّل تثبيت OpenCV عبر `apt` وليس `pip` (أسرع وأكثر استقراراً). إذا أردت venv، أنشئه بـ `python3 -m venv --system-site-packages venv` ليرى مكتبة `picamera2`.

</details>

<details>
<summary><b>الخطوة 4: نسخ المشروع وتشغيله</b></summary>

```bash
git clone https://github.com/Robotylab-Community/smart-quadruped-robot.git ~/smart-quadruped-robot
cd ~/smart-quadruped-robot/vision
python3 utils/download_models.py
python3 main.py
```

وفي `config.py` غيّر نوع الكاميرا:

```python
CAMERA_TYPE = "picamera"   # كاميرا Pi
# أو
CAMERA_TYPE = "usb"        # USB Webcam، مع CAMERA_INDEX = 0 أو 1 أو 2
```

> عند التحكم عبر SSH بدون شاشة: اجعل `SHOW_CAMERA_WINDOW = False` وأوقف البرنامج بـ <kbd>Ctrl</kbd>+<kbd>C</kbd>.

</details>

---

## ⚙️ الإعدادات

كل الإعدادات في [`config.py`](config.py):

| الإعداد | القيمة الافتراضية | المعنى |
|---|:---:|---|
| `CAMERA_TYPE` | `"webcam"` | `"webcam"` / `"usb"` / `"picamera"` / `"video"` |
| `CAMERA_INDEX` | `0` | رقم الكاميرا |
| `FRAME_WIDTH` × `FRAME_HEIGHT` | `640×480` | الدقة (قلّلها إلى `320×240` لتسريع الـ Pi) |
| `PROCESS_EVERY_N_FRAMES` | `2` | الكشف كل N إطار (2 أو 3 للـ Pi) |
| `CONFIDENCE_THRESHOLD` | `0.5` | أقل نسبة ثقة مقبولة |
| `PERSON_ONLY_MODE` | `False` | `True` = الأشخاص فقط |
| `USE_TRACKING` | `True` | إعطاء كل جسم رقماً ثابتاً بين الإطارات |
| `TRACK_IOU_THRESHOLD` | `0.3` | أقل تداخل بين مربعين لاعتبارهما نفس الجسم |
| `TRACK_MAX_MISSED` | `5` | نسيان الجسم بعد هذا العدد من مرات الكشف بدون رؤيته |
| `USE_THREADED_CAMERA` | `True` | قراءة الكاميرا في Thread منفصل (لا يُستخدم مع ملفات الفيديو) |
| `USE_ENHANCEMENT` | `False` | تحسين التباين (CLAHE) قبل الكشف، أبطأ لكن يفيد في الإضاءة الضعيفة |
| `SHOW_CAMERA_WINDOW` | `True` | إظهار نافذة الفيديو |
| `SHOW_EDGES_WINDOW` | `False` | نافذة ثانية لنتيجة Canny |
| `SEND_MODE` | `"file"` | `"none"` / `"console"` / `"file"` / `"http"` / `"udp"` |
| `SEND_ONLY_WHEN_DETECTED` | `True` | الإرسال فقط عند وجود كشف |

---

## 📤 صيغة النتائج وإرسالها

كل رسالة بهذا الشكل:

```json
{
  "timestamp": "2026-11-01 17:00:00",
  "frame": { "width": 640, "height": 480 },
  "objects": [
    { "label": "person", "confidence": 0.92, "bbox": [120, 40, 200, 380], "id": 3 }
  ]
}
```

| الحقل | المعنى |
|---|---|
| `frame` | حجم الصورة التي تعود إليها المربعات، لتحويل البكسل إلى موقع نسبي (مثلاً: هل الشخص يسار أم يمين الروبوت) |
| `bbox` | `[x, y, width, height]` بالبكسل |
| `id` | رقم التتبّع: نفس الجسم = نفس الرقم (يختفي إذا كان `USE_TRACKING = False`) |

| `SEND_MODE` | إلى أين؟ | إعدادات إضافية |
|---|---|---|
| `"file"` | `output/detections.jsonl` (سطر JSON لكل رسالة، ويُدوَّر الملف عند 5 MB) | `DETECTIONS_FILE`، `MAX_FILE_SIZE_MB` |
| `"console"` | طباعة في الـ Terminal | — |
| `"http"` | `POST` إلى Backend أو نظام AI | `HTTP_URL`، `HTTP_TIMEOUT_SECONDS` |
| `"udp"` | عملية أخرى على نفس الروبوت | `UDP_HOST`، `UDP_PORT` |

**مثال استقبال UDP في Python:**

```python
import json
import socket

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("127.0.0.1", 9999))
while True:
    data, _ = s.recvfrom(65535)
    print(json.loads(data))
```

> الإرسال يتم في الخلفية: فشل الإرسال أو بطء السيرفر لا يوقف الكاميرا ولا يبطئها، يظهر تحذير فقط. إذا تراكمت الرسائل تُحذف الأقدم (البيانات الحديثة أهم للروبوت).

---

## 🧪 الاختبارات

اختبارات تلقائية لا تحتاج كاميرا ولا شاشة (تصنع فيديو تجريبياً بنفسها). شغّلها من مجلد `vision` بعد أي تعديل:

```bash
python -m unittest discover -s tests -t . -v
```

تغطي: التتبّع، الإرسال (ومنها أن السيرفر البطيء لا يوقف الكاميرا)، قراءة الفيديو والكاميرا بالـ Thread، الكاشف، عدّاد الـ FPS، وخيارات سطر الأوامر.

> رسائل مثل `Could not send data (http)` أثناء الاختبارات طبيعية: بعض الاختبارات ترسل عمداً إلى سيرفر غير موجود.

---

## 🛠 حل المشاكل الشائعة

| المشكلة | الحل |
|---|---|
| `Cannot open camera index 0` | جرّب `CAMERA_INDEX = 1` أو `2`، وأغلق أي برنامج آخر يستخدم الكاميرا. على Windows/macOS امنح إذن الكاميرا من إعدادات الخصوصية. |
| `Cannot load the model` | شغّل `python utils/download_models.py` وتأكد من وجود الملفين في `models/` ومن أن OpenCV نسخة 4.x. |
| `has no attribute 'readNetFromCaffe'` | لديك OpenCV 5.x. نفّذ: `pip install "opencv-python>=4.5,<5"` |
| `venv\Scripts\python.exe is not recognized` | أنت لست داخل مجلد المشروع، أو `venv` غير موجود/منقول. ادخل المجلد الذي فيه `main.py` وأعد إنشاء `venv`. |
| `picamera2 is not installed` | `sudo apt install -y python3-picamera2`، وأنشئ الـ venv بـ `--system-site-packages`. |
| `rpicam-hello` لا يعمل | افصل الكهرباء وتأكد من الشريط (الأطراف المعدنية نحو HDMI) ومن المنفذ CAMERA. |
| البرنامج بطيء على الـ Pi | دقة `320×240`، و`PROCESS_EVERY_N_FRAMES = 3`، وأغلق البرامج الأخرى. |
| `cannot connect to display` | اجعل `SHOW_CAMERA_WINDOW = False` أو شغّل من سطح مكتب الـ Pi. |
| USB Webcam لا تُعرف على الـ Pi | `ls /dev/video*` للتأكد، وجرّب منفذ USB آخر. |
| الصورة مقلوبة | أضف `frame = cv2.flip(frame, -1)` في `main.py` بعد `camera.read()`. |

---

## 🗺️ خطة التطوير

- [x] تتبّع الأجسام بين الإطارات (Object Tracking) وإعطاء كل جسم رقماً ثابتاً
- [x] قراءة الكاميرا في Thread منفصل
- [x] إعدادات من سطر الأوامر (مثل `--camera usb --person-only`)
- [x] اختبارات تلقائية (unit tests)
- [ ] قياس الـ FPS على Raspberry Pi 4 (مع وبدون `--no-thread`)
- [ ] نموذج أقوى (YOLO11n بصيغة NCNN / TFLite)
- [ ] بث الفيديو عبر الشبكة لمتابعة الروبوت عن بُعد

