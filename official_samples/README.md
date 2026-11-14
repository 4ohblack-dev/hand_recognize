# MediaPipe 公式 Python サンプル

現在は公式リポジトリのPythonノートブック全22種類と付随するPythonスクリプトを保存しています。
完全な一覧・取得コミットは親フォルダの `sample_catalog.json`、起動方法は `TEST_LAB.md` を参照してください。
親フォルダの `start_lab.cmd` から各サンプルを選べます。

取得元: https://github.com/google-ai-edge/mediapipe-samples
取得日: 2026-11-13 / main ブランチ

公式ファイルの内容は変更していません。ライセンスは同梱の LICENSE (Apache-2.0) を参照してください。

- 手: `examples/hand_landmarker/python/hand_landmarker.ipynb`
- 顔: `examples/face_landmarker/python/[MediaPipe_Python_Tasks]_Face_Landmarker.ipynb`

これらは Google Colab 向けの静止画認識ノートブックです。VS Code でコードを読むことはできますが、`google.colab` と `wget` を使うため、そのまま Windows の Python では実行できません。

ブラウザで公式版を実行する場合:

- 手: https://colab.research.google.com/github/google-ai-edge/mediapipe-samples/blob/main/examples/hand_landmarker/python/hand_landmarker.ipynb
- 顔: https://colab.research.google.com/github/google-ai-edge/mediapipe-samples/blob/main/examples/face_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Face_Landmarker.ipynb

Colab では上から順番にセルを実行してください。モデル・サンプル画像のダウンロードもセルに含まれます。取得したノートブックの実行は未検証です。

PC カメラで手・顔を同時に検出する、このプロジェクト独自のサンプルは親フォルダの `hand_demo.py --face` です。
