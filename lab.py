"""MediaPipe official sample launcher. Run without arguments for a menu."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import webbrowser

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parent
LABELS = {
 'audio_classifier':'音声・環境音の分類', 'audio_transcriber':'音声の文字起こし',
 'decision_maker':'意思決定', 'face_detector':'顔の検出', 'face_landmarker':'顔の特徴点・表情',
 'gesture_recognizer':'手のジェスチャー', 'hand_landmarker':'手の関節',
 'holistic_landmarker':'全身・顔・手の統合認識', 'image_classification':'画像分類',
 'image_embedder':'画像の類似度・埋め込み', 'image_segmentation':'画像の領域分割',
 'interactive_segmentation':'指定した対象の切り抜き', 'language_detector':'言語判定',
 'object_detection':'物体検出', 'pose_landmarker':'姿勢・骨格',
 'semantic_retriever':'意味検索', 'text_classification':'文章分類',
 'text_embedder':'文章の類似度・埋め込み', 'text_proofreader':'文章校正',
 'text_summarizer':'文章要約', 'text_to_speech':'音声合成', 'universal_embedder':'マルチモーダル埋め込み',
}
CAMERA = {
 'hand_landmarker':['hand_demo.py'], 'face_landmarker':['hand_demo.py','--face'],
 'pose_landmarker':['camera_tasks.py','pose'], 'gesture_recognizer':['camera_tasks.py','gesture'],
 'face_detector':['camera_tasks.py','face_detector'], 'object_detection':['camera_tasks.py','object'],
 'image_classification':['camera_tasks.py','classifier'], 'image_segmentation':['camera_tasks.py','segmenter'],
}


def catalog():
    return json.loads((ROOT/'sample_catalog.json').read_text(encoding='utf-8'))['samples']


def list_samples(samples):
    for number, item in enumerate(samples,1):
        mode = 'Colab / PCカメラ' if item['id'] in CAMERA else 'Colab'
        print(f"{number:2}. {LABELS.get(item['id'],item['id'])} [{item['id']}]  {mode}")


def doctor(samples):
    errors = []
    for item in samples:
        path = ROOT/item['path']
        try:
            data = path.read_bytes()
            nb = json.loads(data)
            assert nb['nbformat'] == 4 and nb['cells']
            # apply_patch may normalize the final newline; verify either form.
            variants = [data, data.rstrip(b'\n'), data.rstrip(b'\n')+b'\n']
            hashes = [hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest() for b in variants]
            if item['sha'] not in hashes:
                errors.append(f"Source hash mismatch: {path}")
        except (OSError, ValueError, AssertionError, KeyError) as exc:
            errors.append(f'{path}: {exc}')
    for module in ('mediapipe','cv2','numpy'):
        print(f'{module}: {"installed" if importlib.util.find_spec(module) else "MISSING"}')
    result = subprocess.run([sys.executable, str(ROOT/'check_setup.py')], cwd=ROOT)
    if result.returncode:
        errors.append('MediaPipe native runtime check failed')
    print(f'Official notebooks: {len(samples)}; integrity errors: {len(errors)}')
    for error in errors:
        print(error)
    print('Model inference / camera / microphone / Colab execution are separate checks.')
    return 1 if errors else 0


def run_sample(item, mode, camera):
    if mode == 'camera':
        if item['id'] not in CAMERA:
            raise ValueError('この機能は公式Colabから試してください。')
        return subprocess.call([sys.executable, *CAMERA[item['id']], '--camera',str(camera)], cwd=ROOT)
    url = item['colab'] if mode == 'colab' else item['source']
    print(url)
    webbrowser.open(url)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--doctor',action='store_true')
    parser.add_argument('--prepare-camera',action='store_true',help='Download all eight camera task models')
    parser.add_argument('--task',choices=list(LABELS))
    parser.add_argument('--mode',choices=['colab','camera','source'],default='colab')
    parser.add_argument('--camera',type=int,default=0)
    args = parser.parse_args()
    samples = catalog()
    if args.prepare_camera:
        from camera_tasks import TASKS, BASE
        from hand_demo import download, MODEL_URL, FACE_MODEL_URL
        urls = [MODEL_URL, FACE_MODEL_URL] + [BASE+entry[1] for entry in TASKS.values()]
        failures = []
        for url in urls:
            try:
                path = download(url, ROOT/'models'/url.rsplit('/',1)[1])
                print(f'Ready: {path.name}')
            except OSError as exc:
                failures.append(url)
                print(f'FAILED: {url}: {exc}')
        print(f'Model downloads: {len(urls)-len(failures)}/{len(urls)} ready (inference not checked).')
        return 1 if failures else 0
    if args.doctor:
        return doctor(samples)
    if args.list:
        list_samples(samples)
        return 0
    if args.task:
        return run_sample(next(s for s in samples if s['id']==args.task),args.mode,args.camera)
    while True:
        print('\nMediaPipe テスト環境 — 公式Pythonサンプル一覧')
        list_samples(samples)
        print('\n番号: 公式Colabで実行 / c番号: PCカメラ / d: 環境確認 / q: 終了')
        choice = input('選択 > ').strip().lower()
        if choice == 'q':
            return 0
        if choice == 'd':
            doctor(samples)
            continue
        try:
            mode = 'camera' if choice.startswith('c') else 'colab'
            index = int(choice[1:] if mode=='camera' else choice)-1
            if index < 0 or index >= len(samples):
                raise ValueError('一覧にある番号を選んでください。')
            run_sample(samples[index],mode,args.camera)
        except (ValueError, OSError) as exc:
            print(exc)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print('\n終了')
