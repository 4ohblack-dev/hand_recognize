# MediaPipe Python environment

## 初回セットアップ

Python 3.11 をインストールして、リポジトリ直下で実行します。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

仮想環境、モデル、サンプル実行時の画像はGit管理対象外です。必要なモデルとサンプル画像は実行時にダウンロードします。

## 機能を一覧から試す

`start_lab.cmd` をダブルクリックすると、公式サンプルとPCカメラ用のメニューが開きます。
詳しくは [TEST_LAB.md](TEST_LAB.md) を参照してください。

```powershell
.\.venv\Scripts\python.exe lab.py
```

このフォルダ直下の `.venv` は Python 3.11.7 を使用します。
PowerShell でこのフォルダを開き、次を実行してください。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_setup.py
```

`OK` と表示されれば、MediaPipe Tasks と OpenCV の基本セットアップは完了です。
この確認はカメラを起動せず、推論用モデルもダウンロードしません。
手・顔・姿勢などの推論には、用途に対応したモデルが別途必要です。

上のコマンドはこの README があるフォルダで実行してください。MediaPipe本体はpipでインストールするため、本体のソースコードはこのリポジトリには含めていません。
VS Code では Python インタープリターに `.venv\Scripts\python.exe` を選択してください。

公式セットアップガイド: https://developers.google.com/edge/mediapipe/solutions/setup_python

## 手の検出サンプル

手と顔を同時に認識する場合（顔の輪郭・目・眉・口を表示）:

```powershell
.\.venv\Scripts\python.exe hand_demo.py --face
```

初回は顔用モデルも自動ダウンロードします。顔は1人、手は最大2つを検出します。

カメラで手に21個の点と接続線を描きます。初回はGoogle配布のモデルを自動ダウンロードします。

```powershell
.\.venv\Scripts\python.exe hand_demo.py
```

プレビュー画面で Q または Esc を押すと終了します。別のカメラは `--camera 1` で選択できます。

カメラを使わず、サンプル画像で確認する場合:

```powershell
.\.venv\Scripts\python.exe hand_demo.py --sample
```

結果は `examples/hand_result.jpg` に保存されます。画像ウィンドウは任意のキーで閉じます。
画面表示なしで実行する場合は `--sample --no-window` を指定します。
ダウンロードが通信制限で失敗した場合は、ネット接続できる手元のPowerShellから同じコマンドを実行してください。
