"""
image_processing.py
-------------------
Small helper functions for OpenCV image processing.
Every function takes an image (numpy array) and returns a new image.
"""

import cv2


def to_gray(frame):
    """Convert a color (BGR) image to grayscale."""
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def resize(frame, width=None, height=None):
    """
    Resize an image.
    - give only width  -> height is calculated (keeps the shape)
    - give only height -> width is calculated (keeps the shape)
    - give both        -> exact size
    """
    h, w = frame.shape[:2]
    if width is None and height is None:
        return frame
    if width is None:
        width = int(w * (height / float(h)))
    elif height is None:
        height = int(h * (width / float(w)))
    # INTER_AREA is the best choice when making an image smaller.
    interpolation = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    return cv2.resize(frame, (int(width), int(height)), interpolation=interpolation)


def gaussian_blur(frame, ksize=5):
    """Blur the image to remove noise. ksize must be odd (3, 5, 7, ...)."""
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)


def canny_edges(frame, low=50, high=150, blur_ksize=5):
    """Find edges. Returns a single-channel image (white edges on black)."""
    gray = to_gray(frame)
    gray = gaussian_blur(gray, blur_ksize)
    return cv2.Canny(gray, low, high)


_clahe_cache = {}


def _get_clahe(clip_limit, tile_size):
    """Create a CLAHE object once per setting and reuse it (it is called every frame)."""
    key = (float(clip_limit), int(tile_size))
    if key not in _clahe_cache:
        _clahe_cache[key] = cv2.createCLAHE(clipLimit=key[0], tileGridSize=(key[1], key[1]))
    return _clahe_cache[key]


def enhance(frame, clip_limit=2.0, tile_size=8):
    """
    Improve contrast with CLAHE (works on the brightness channel only,
    so colors stay natural). Helpful in dark or low-contrast rooms.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_channel = _get_clahe(clip_limit, tile_size).apply(l_channel)
    merged = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def reduce_size(frame, max_width=320):
    """Make the frame smaller if it is wider than max_width (saves CPU and RAM)."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return resize(frame, width=max_width)


def compress_to_jpeg(frame, quality=60):
    """
    Compress a frame to JPEG bytes (smaller size for sending over a network).
    quality: 1 (smallest, worst) to 100 (biggest, best).
    Returns bytes, or None if encoding failed.
    """
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return buffer.tobytes()
