# MOSS-Image の複数面生成と RGBA レイヤー分離

AI Toolkit のルートから実行します。既存の MOSS 用 Python 環境を使用できます。
各 YAML のモデル、データ、出力のパスは実行ディレクトリ基準です。
モデルや学習画像は同梱していません。

| 設定 | 横に並べる学習画像の順序 | 指示の与え方 |
| --- | --- | --- |
| [pair.yaml](pair.yaml) | RGB の左面・右面 | 左は a_text、右は同名の txt |
| [joint.yaml](joint.yaml) | RGBA の背景・前景 | [joint.json](joint.json) の texts |
| [layers.yaml](layers.yaml) | 合成画像・背景・透過前景・透過効果 | [layers.json](layers.json) で composite を固定 |

## 学習

1. YAML 内のモデルパスを変更し、学習ごとに新しい config.name を指定します。layers の例は編集用 LoRA を固定し、2 層分離 LoRA から継続学習します。初期重みなしで始める場合は network.pretrained_lora_path を削除します。
2. 同じ大きさの正方形を横に連結した PNG と同名の txt をデータフォルダに置きます。各面 512 px なら 2 面で 1024×512、4 面で 2048×512 です。合成画像と背景には不透明なアルファを付けます。左右反転や切り抜きで面順や境界が変わらないようにします。
3. canvas_set は 2〜5 面に対応します。JSON のキーは拡張子を除いたファイル名です。例の 00001.png に合わせて、画像ごとに canvases、texts、r を同じ順番で指定します。txt の代わりに texts が各面の指示として使われます。読み込み時に全固有プロンプトをエンコードします。
4. バッチサイズは 1、通常の学習中プレビューは無効にします。最初は steps と save_every を 1 にして、ログのバケット寸法と保存を確認できます。

```sh
python run.py config/examples/moss_canvas/pair.yaml
python run.py config/examples/moss_canvas/joint.yaml
python run.py config/examples/moss_canvas/layers.yaml
```

aligned は面の座標を重ね、continuous は横続きにします。各面の画像は全画像と自分の文を参照します。
text_to_image を有効にすると文から同じ面の画像も参照できます。
individual_encode は面ごとに VAE を適用し、境界をまたぐ混色を防ぎます。
rgba には入出力とも 4 チャンネルの VAE が必要です。fixed に指定した面は時刻 0 の参照として扱い、他の面だけを生成します。
2 層分離の場合は layers の画像と JSON から効果面を外し、対応する 2 層用の重みと指示を使用します。

画風変換で固定面を縮小して右にずらす場合は、canvas_set に `fixed_size_range: [16, 32]` と `fixed_gap_range: [0, 16]` を追加します。
単位は 16 px のトークンです。元の PNG から固定面を切り出し、画素を縮小してから再エンコードします。推論では `--fixed-size 24 --fixed-gap 8` のように指定します。

## 推論

CUDA と bf16 を使用します。下記の LoRA は各学習で保存したファイルに置き換えます。
出力先には新しいディレクトリを指定します。固定面を除き、元の面番号で panel_0.png などを保存します。
指定した画像は正方形にリサイズされます。元の縦横比を保つには事前に正方形に整えてください。

```sh
python scripts/moss_canvas.py config/examples/moss_canvas/pair.yaml --lora pair.safetensors --prompt "A watercolor illustration." --out results/pair
python scripts/moss_canvas.py config/examples/moss_canvas/joint.yaml --lora joint.safetensors --key 00001 --out results/joint
python scripts/moss_canvas.py config/examples/moss_canvas/layers.yaml --lora layers.safetensors --key 00001 --input composite.png --out results/layers --model models/moss_image_sft_turbo_int8_convrot.safetensors --steps 8 --shift 3
```

SFT の既定値は 28 ステップ、shift 5、seed 42、各面 512 px です。学習時の sample 設定は使いません。
推論は全ての面を一度のデノイズ処理で更新し、各面を個別にデコードします。
3 層分離の出力は panel_1 が背景、panel_2 が前景、panel_3 が効果です。

## テスト

```sh
python -m unittest testing.test_moss_canvas
```

小型のランダム初期化モデルで実行でき、学習済み重みは不要です。
