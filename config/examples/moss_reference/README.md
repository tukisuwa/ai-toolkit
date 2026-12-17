# 複数の参照画像から 1 枚を生成する

[フォークの概要](../../../README.md) · [English](README.en.md)

たとえば、人物のイラストと夕暮れの街の画像を用意し、「この人物を街に立たせ、夕日の色に合わせて」と指示します。入力は 2 枚、出力は人物と街を描いた 1 枚です。

**画像の一部を指定したい場合**は空間参照を選びます。たとえば人物の参照画像で、背景を除いて人物だけを選べます。**画像の順番と文章で指示したい場合**は独立参照を選びます。画像ごとにマスクを作る必要はありません。

[学習用の画像を用意する](#教材と学習) · [画像を生成する](#推論) · [LoRA を事前に組み込む](#量子化前に-lora-をマージする場合)

| 設定 | 向いている用途 | 参照の渡し方 |
| --- | --- | --- |
| [spatial.yaml](spatial.yaml) | 参照のどの部分を、画面のどこから読めるか指定する | [references.json](references.json) に画像、座標、マスクを記載 |
| [independent.yaml](independent.yaml) | 複数画像を見ながら文章で編集内容を指示する | 編集モードの `control_path_1`、`control_path_2` |

## 教材と学習

このフォークを取得したら、[手動インストール](../../../README.md#manual-installation) の仮想環境作成から進めます。コマンドは `run.py` があるフォルダで実行します。選んだ YAML（設定ファイル）の `model` 欄で、次の 3 つを手元のファイルに合わせてください。

| 設定名 | 指定するもの |
| --- | --- |
| `name_or_path` | 画像を生成する MOSS-Image 本体 |
| `te_name_or_path` | 指示文を読み取るテキストエンコーダー（設定例は画像入力にも対応した Qwen3.5-9B。独立参照では画像入力対応版が必須） |
| `vae_path` | 画像をモデル用のデータに変換し、生成結果を画像に戻す VAE |

学習には、参照画像のほかに、お手本となる完成画像と指示文が必要です。次は 1 組分の配置例です。2 組目は `00002` のように名前を揃えて追加します。

```text
data/reference/
  target/00001.png       完成画像
  target/00001.txt       指示文
  subject/00001.png      参照 1
  background/00001.png   参照 2
  masks/00001.png        参照 1 のマスク（空間参照の例のみ）
```

**空間参照**では [references.json](references.json) の `00001` が完成画像 `00001.png` に対応します。画像やマスクのパスは JSON ファイルの場所が基準です。マスクは利用する部分を白、除外する部分を黒で塗った画像です。画像全体を使う場合は、例から `reference_mask` と `isolate_reference` を削除します。

**独立参照**では `control_path_1` が人物、`control_path_2` が背景のフォルダです。`target/00001.txt` には「画像 1 の人物を画像 2 の背景に配置し、背景の光に合わせる」のように、画像の順序と役割を書きます。

どちらもバッチサイズは 1 です。次のうち目的に合う方を実行します。

```sh
python run.py config/examples/moss_reference/spatial.yaml
python run.py config/examples/moss_reference/independent.yaml
```

## 空間参照の調整

各参照の設定は JSON の `image` と同じ階層に書きます。位置は画像中心が原点で、右と下が正です。単位は出力画像の 16 px に相当するトークンです。座標はモデルに伝える位置情報を変えるだけなので、指定どおりの位置にそのまま貼り付く保証はありません。

| キー | 意味 |
| --- | --- |
| `center_w`, `center_h` | 中心の横・縦位置。例として `center_w: -8` は左へ 128 px 相当 |
| `extent_w`, `extent_h` | 位置座標上での幅と高さ。省略時は参照のトークン数 |
| `mirror_horizontal`, `rotation_degrees` | 参照座標を左右反転してから回転 |
| `r_offset` | 参照画像を区別する位置座標（既定は参照 1 が 1、参照 2 が 2）への加算値 |
| `reference_mask` | 参照画像のどこを読み取れるか |
| `target_mask` | 出力画像のどこからその参照を直接読めるか |
| `isolate_reference` | 選択された参照部分がマスク外を読むのを防ぐ |
| `text_reads_reference` | 文章トークンも選択範囲を読めるようにする。既定は無効 |

マスクは白が有効、黒が無効です。縮小後に 0.5 以上の場所を選びます。マスク外の出力領域にも、生成中の他領域を経由して間接的に影響が広がることがあります。参照の長辺は `reference_resolution` を上限に縮小し、16 px 単位に揃えます。VAE の出力は `spatial_cache_dir` に保存します。

## 独立参照の範囲

設定例では `edit`、`kv_cache`、`independent_refs` をすべて有効にしています。画像を描く部分（DiT）では、参照画像同士が互いを読み込まないようにし、生成中の画像からは両方を参照できるようにします。毎ステップ同じ参照情報を再利用するのが `kv_cache` です。

指示を解釈する Qwen は複数の画像を一緒に読むため、人物や衣装などの特徴が混ざることはあります。空間参照と独立参照は別々に使います。

## 推論

使用するモードのコマンドを 1 つ選びます。推論には CUDA と bf16 に対応する環境を使います。`--lora` のファイル名は学習結果に置き換えます。追加の LoRA なしで試す場合は `--lora` オプションを省きます。

- 空間参照の `--key 00001` は JSON に登録した画像の組を選びます。
- 独立参照の `--reference` は画像 1、画像 2 の順に指定します。
- `--out` は生成した PNG の保存先です。未使用のファイル名を指定してください。

```sh
python scripts/moss_reference.py config/examples/moss_reference/spatial.yaml --key 00001 --prompt "A character in a detailed environment." --lora spatial.safetensors --out results/spatial.png
python scripts/moss_reference.py config/examples/moss_reference/independent.yaml --reference data/reference/subject/00001.png --reference data/reference/background/00001.png --prompt "Place the person from image 1 in the scene from image 2." --lora independent.safetensors --out results/edit.png
```

## 量子化前に LoRA をマージする場合

たとえば、手持ちの画風 LoRA を適用した状態で、新しく人物の LoRA を学習したいときに使います。モデルの重みに LoRA の差分を足してから、メモリ使用量を抑えるために数値の精度を下げます。この処理が「量子化前のマージ」です。通常の参照学習ではこの設定を省けます。

使う場合は、量子化済みの INT8 版から BF16 などの未量子化モデルへ切り替えます。以下は YAML の一部です。選んだ設定の `model` 欄に変更を反映し、参照用の `model_kwargs` は残してください。

```yaml
model:
  name_or_path: ./models/moss_image_sft_bf16.safetensors
  quantize: true
  qtype: convrot8
  model_kwargs:
    merge_loras:
      - path: ./models/style.safetensors
        strength: 0.8
    merge_lora_record_dir: ./output/merge-records
```

`strength` は適用の強さです。`merge_loras` に複数の LoRA を並べることもできます。処理はメモリ上で行うため、元のモデルファイルは変わりません。

**推論でも同じマージ設定を使ってください。** 新しく保存する LoRA に、最初に組み込んだ画風の重みは含まれません。同じ LoRA を推論時の固定適用（`frozen_loras` や `--lora`）にも指定すると二重に適用されます。

## テスト

```sh
python -m unittest testing.test_moss_reference
```

小型のランダム初期化モデルで実行でき、学習済み重みは不要です。
