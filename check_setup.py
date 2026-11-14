"""Check the installed MediaPipe Tasks and OpenCV runtime."""

import sys

try:
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import vision
except ImportError as exc:
    print(f"Missing dependency: {exc}")
    print(r"Run: .\.venv\Scripts\python.exe -m pip install -r requirements.txt")
    raise SystemExit(1) from exc

# Preflight before constructing Image: a failed constructor in some releases
# also raises an unrelated AttributeError from Image.__del__.
try:
    from mediapipe.tasks.python.core import mediapipe_c_bindings
    mediapipe_c_bindings.load_raw_library()
except OSError as exc:
    if getattr(exc, "winerror", None) == 4551:
        print("BLOCKED: Windows application control blocked MediaPipe's native DLL.")
        print("Check Windows Security > App & browser control > Smart App Control.")
        print("See the CodeIntegrity/Operational event log for the blocked file.")
        print("Setup is NOT complete. Reinstalling Python does not resolve this policy block.")
        raise SystemExit(1) from None
    raise

image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((32, 32, 3), dtype=np.uint8))
assert image.width == 32 and image.height == 32
assert vision.HandLandmarker is not None
print(f"Python: {sys.version.split()[0]}")
print(f"MediaPipe: {mp.__version__}")
print(f"OpenCV: {cv2.__version__}")
print("OK: MediaPipe Tasks and image creation are available.")
