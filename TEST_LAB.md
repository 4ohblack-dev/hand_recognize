# MediaPipe テスト環境

`start_lab.cmd` をダブルクリックするか、PowerShellで実行します。

```powershell
.\.venv\Scripts\python.exe lab.py
```

## 選び方

- 数字: その機能の公式Colabノートブックをブラウザで開く。上から順にセルを実行する。
- `c` + 数字: 対応機能をPCのカメラで実行。Q / Esc で映像を閉じる。
- `d`: 公式ファイルの整合性とPython/DLLの動作確認。
- `q`: ランチャー終了。

```powershell
# 手と顔をPCカメラで同時に認識
.\.venv\Scripts\python.exe lab.py --task face_landmarker --mode camera
# 姿勢
.\.venv\Scripts\python.exe lab.py --task pose_landmarker --mode camera
# ジェスチャー
.\.venv\Scripts\python.exe lab.py --task gesture_recognizer --mode camera
# 一覧 / 環境確認
.\.venv\Scripts\python.exe lab.py --list
.\.venv\Scripts\python.exe lab.py --doctor
```

別のカメラは `--camera 1`。初回はGoogleのモデルをダウンロードします。

カメラ用8モデルを先にまとめて取得する場合:

```powershell
.\.venv\Scripts\python.exe lab.py --prepare-camera
```

ダウンロードの成否を個別に表示します。既存モデルは再取得しません。
カメラ用アダプターはこのプロジェクトで作成したもので、公式原本ではありません。
推論はこのPCで行い、カメラ画像を外部へ送信する処理はありません。

## 対応範囲

公式 `google-ai-edge/mediapipe-samples` に存在するPythonノートブック全22種類を
`official_samples/examples/` に保存しています。取得コミット・ファイルハッシュ・実行リンクは
`sample_catalog.json` に記録しています。原本のライセンスは `official_samples/LICENSE` です。

PCカメラ対応: 手、顔の特徴点（手も同時表示）、顔検出、姿勢、ジェスチャー、物体検出、画像分類、領域分割。
その他は公式Colabで試します。ColabではGoogleアカウント、通信、追加モデル、GPUなどが必要な場合があります。
ノートブックに利用条件や認証の指示がある場合はそれに従ってください。

これはMediaPipeの全プラットフォーム・全APIの完全テストではありません。
Android/iOS、Web固有機能、モデル学習、C++ Frameworkのグラフなどは別の開発環境が必要です。
公式Pythonサンプルの網羅と、主要なカメラ機能を試せる入口を提供します。

## 検証について

`--doctor` の成功は各モデルの認識精度やColab全セルの成功を保証しません。
カメラ用モデルの初期化・推論だけを試すには、例えば次を実行します。

```powershell
.\.venv\Scripts\python.exe camera_tasks.py pose --smoke
```

これは黒画像による動作確認です。実際の対象を認識するかはカメラで確認してください。
モデルのダウンロードが通信制限で失敗したら、ネット接続できる手元のPowerShellで再実行してください。
WinError 4551 はWindowsアプリケーション制御のブロックです。`check_setup.py` で状況を確認してください。
