"""Hand landmarks demo: webcam by default, --sample for a downloaded image."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from original_gesture import OriginalGesture

ROOT = Path(__file__).resolve().parent
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SAMPLE_URL = "https://storage.googleapis.com/mediapipe-assets/right_hands.jpg"
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7),
         (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
         (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
         (17, 18), (18, 19), (19, 20)]


def download(url, path):
    if path.exists() and path.stat().st_size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {path.name} ...", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            temporary.write_bytes(response.read())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def mp_image(frame):
    return mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def draw(frame, result):
    height, width = frame.shape[:2]
    for landmarks in result.hand_landmarks:
        points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
        for a, b in EDGES:
            cv2.line(frame, points[a], points[b], (0, 220, 0), 2)
        for point in points:
            cv2.circle(frame, point, 4, (0, 80, 255), -1)
    cv2.putText(frame, f"Hands: {len(result.hand_landmarks)} | Q / Esc: quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 0), 2)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Use a sample photo instead of the camera")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--face", action="store_true", help="Also detect face contours and eyes")
    parser.add_argument("--no-window", action="store_true", help="Save sample result without opening a window")
    args = parser.parse_args()
    if args.no_window and not args.sample:
        parser.error("--no-window requires --sample")
    model = download(MODEL_URL, ROOT / "models" / "hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE if args.sample else vision.RunningMode.VIDEO,
        num_hands=2,
    )
    with ExitStack() as stack:
        detector = stack.enter_context(vision.HandLandmarker.create_from_options(options))
        face_detector = None
        if args.face:
            face_model = download(FACE_MODEL_URL, ROOT / "models" / "face_landmarker.task")
            face_detector = stack.enter_context(vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=str(face_model)),
                    running_mode=options.running_mode,
                    num_faces=1,
                )
            ))
        if args.sample:
            source = download(SAMPLE_URL, ROOT / "examples" / "right_hands.jpg")
            frame = cv2.imread(str(source))
            if frame is None:
                raise RuntimeError(f"Cannot read image: {source}")
            image = mp_image(frame)
            result = detector.detect(image)
            face_result = face_detector.detect(image) if face_detector else None
            draw(frame, result)
            if face_result is not None:
                draw_face(frame, face_result)
                print(f"Detected faces: {len(face_result.face_landmarks)}")
            output = ROOT / "examples" / "hand_result.jpg"
            if not cv2.imwrite(str(output), frame):
                raise RuntimeError(f"Cannot save image: {output}")
            print(f"Detected hands: {len(result.hand_landmarks)}; landmarks per hand: {[len(h) for h in result.hand_landmarks]}")
            print(f"Saved: {output}")
            if not args.no_window:
                cv2.imshow("MediaPipe hands", frame)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            return

        cap = cv2.VideoCapture(args.camera)
        try:
            if not cap.isOpened():
                raise RuntimeError("Cannot open camera. Try --camera 1 and check Windows camera permissions.")
            print("Show your hands to the camera. Press Q or Esc in the preview to quit.")
            previous_ms = -1
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Cannot read a camera frame.")
                frame = cv2.flip(frame, 1)
                timestamp_ms = max(previous_ms + 1, time.monotonic_ns() // 1_000_000)
                previous_ms = timestamp_ms
                image = mp_image(frame)
                result = detector.detect_for_video(image, timestamp_ms)
                face_result = face_detector.detect_for_video(image, timestamp_ms) if face_detector else None
                if face_result is not None:
                    draw_face(frame, face_result)
                cv2.imshow("MediaPipe hands", draw(frame, result))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                if cv2.getWindowProperty("MediaPipe hands", cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


def draw_face(frame, result):
    height, width = frame.shape[:2]
    connections = vision.FaceLandmarksConnections
    edges = (connections.FACE_LANDMARKS_CONTOURS
             + connections.FACE_LANDMARKS_LEFT_IRIS
             + connections.FACE_LANDMARKS_RIGHT_IRIS)
    for landmarks in result.face_landmarks:
        points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
        for edge in edges:
            cv2.line(frame, points[edge.start], points[edge.end], (255, 220, 0), 1)
    cv2.putText(frame, f"Faces: {len(result.face_landmarks)}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)
    return frame


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1) from None
