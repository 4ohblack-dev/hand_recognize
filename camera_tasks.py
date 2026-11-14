"""Local camera runners for MediaPipe vision tasks (project adapter)."""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from hand_demo import download, mp_image
from original_gesture import OriginalGesture

ROOT = Path(__file__).resolve().parent
BASE = 'https://storage.googleapis.com/mediapipe-models/'
TASKS = {
    'pose': ('PoseLandmarker', 'pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task'),
    'gesture': ('GestureRecognizer', 'gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task'),
    'face_detector': ('FaceDetector', 'face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite'),
    'object': ('ObjectDetector', 'object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite'),
    'classifier': ('ImageClassifier', 'image_classifier/efficientnet_lite0/float32/1/efficientnet_lite0.tflite'),
    'segmenter': ('ImageSegmenter', 'image_segmenter/deeplab_v3/float32/1/deeplab_v3.tflite'),
}


def create_task(name):
    class_name, relative_url = TASKS[name]
    model = download(BASE + relative_url, ROOT / 'models' / Path(relative_url).name)
    kwargs = dict(base_options=python.BaseOptions(model_asset_path=str(model)),
                  running_mode=vision.RunningMode.VIDEO)
    if name == 'gesture':
        kwargs.update(num_hands=2)
    if name == 'object':
        kwargs.update(max_results=5, score_threshold=0.4)
    if name == 'classifier':
        kwargs.update(max_results=3)
    if name == 'segmenter':
        kwargs.update(output_category_mask=True, output_confidence_masks=False)
    return getattr(vision, class_name).create_from_options(getattr(vision, class_name + 'Options')(**kwargs))


def annotate(frame, result, name, gesture=None):
    height, width = frame.shape[:2]
    if name in ('pose', 'gesture'):
        landmarks = result.pose_landmarks if name == 'pose' else result.hand_landmarks
        edges = (vision.PoseLandmarksConnections.POSE_LANDMARKS if name == 'pose'
                 else vision.HandLandmarksConnections.HAND_CONNECTIONS)
        for hand_or_pose in landmarks:
            points = [(int(p.x * width), int(p.y * height)) for p in hand_or_pose]
            for edge in edges:
                cv2.line(frame, points[edge.start], points[edge.end], (0, 220, 0), 2)
            for point in points:
                cv2.circle(frame, point, 3, (0, 80, 255), -1)
        if name == 'gesture':
            for i, hand in enumerate(result.hand_landmarks):
                categories = result.gestures[i] if i < len(result.gestures) else []
                if gesture is not None and gesture.pick(hand)==1:
                    label = 'Pick'
                elif gesture is not None and gesture.pick(hand)==2:
                    label = 'finger Circle'
                elif gesture is not None and gesture.threeFinger(hand):
                    label = 'ThreeFinger'
                elif gesture is not None and gesture.fourFinger(hand):
                    label = 'FourFinger'
                elif gesture is not None and gesture.ffkk(hand):
                    label = 'Fxxk'
                elif categories:
                    label = f'{categories[0].category_name}: {categories[0].score:.2f}'
                else:
                    continue
                cv2.putText(frame, label, (10, 65 + i * 30), 0, 0.7, (0, 220, 0), 2)
    elif name in ('face_detector', 'object'):
        for detection in result.detections:
            b = detection.bounding_box
            cv2.rectangle(frame, (b.origin_x, b.origin_y), (b.origin_x+b.width, b.origin_y+b.height), (0,220,0), 2)
            if detection.categories:
                c = detection.categories[0]
                cv2.putText(frame, f'{c.category_name or "face"}: {c.score:.2f}',
                            (b.origin_x, max(20, b.origin_y-5)), 0, 0.6, (0,220,0), 2)
    elif name == 'classifier':
        for group in result.classifications:
            for i, c in enumerate(group.categories):
                cv2.putText(frame, f'{c.category_name}: {c.score:.2f}', (10,65+i*30), 0, 0.65, (0,220,0), 2)
    elif name == 'segmenter':
        mask = result.category_mask.numpy_view()
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        palette = np.random.default_rng(0).integers(40, 255, (256,3), dtype=np.uint8)
        palette[0] = 0
        frame[:] = cv2.addWeighted(frame, 0.65, palette[mask], 0.35, 0)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--smoke', action='store_true', help='Run a synthetic frame without opening the camera')
    args = parser.parse_args()
    method = {'gesture':'recognize_for_video', 'classifier':'classify_for_video', 'segmenter':'segment_for_video'}.get(args.task, 'detect_for_video')
    gesture = OriginalGesture()
    with create_task(args.task) as detector:
        if args.smoke:
            frame = np.zeros((480,640,3), dtype=np.uint8)
            result = getattr(detector, method)(mp_image(frame), 0)
            annotate(frame, result, args.task, gesture)
            print('OK: model loaded, inference and rendering completed (synthetic image).')
            return
        cap = cv2.VideoCapture(args.camera)
        try:
            if not cap.isOpened():
                raise RuntimeError('Cannot open camera. Try --camera 1.')
            last_ms = -1
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Cannot read camera frame.')
                frame = cv2.flip(frame, 1)
                last_ms = max(last_ms+1, time.monotonic_ns()//1_000_000)
                result = getattr(detector, method)(mp_image(frame), last_ms)
                annotate(frame, result, args.task, gesture)
                cv2.putText(frame, args.task+' | Q / Esc: quit', (10,30), 0, 0.65, (255,255,255), 2)
                cv2.imshow('MediaPipe tasks', frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'),27):
                    break
                if cv2.getWindowProperty('MediaPipe tasks', cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'ERROR: {exc}')
        raise SystemExit(1) from None
