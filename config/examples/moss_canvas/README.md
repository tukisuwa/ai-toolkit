# MOSS-Image の複数面生成と RGBA レイヤー分離

[フォークの概要](../../../README.md) · [3 層分離の作例を拡大](three-layer-demo.png) · [English](README.en.md)

[3 層分離のデータ例](#3-層分離のデータ例) · [LoRA を学習する](#学習) · [手持ちの LoRA で生成する](#推論)

## どういう仕組みか

たとえば、背景と人物を別ファイルで描きたいとします。背景には「窓のある部屋」、人物には「透明な背景に立つ画家」と指定します。このフォークでは、生成中の 2 枚が互いの画像情報を参照しながら、それぞれの指示に沿って描き進めます。こうして光の向きや人物の位置を合わせる方法を、対応する画像の組から学習できます。

このガイドでは、組の中の画像 1 枚を **面（キャンバス）** と呼びます。学習時はデータを扱いやすくするために全ての面を横に並べて 1 枚の PNG に収めます。推論時には各面が別ファイルになります。

- **同時生成**では全ての面をノイズから描きます。同じ構図のまま画風を変える、背景と人物を別々に出力する、といった用途があります。
- **固定面を使う生成**では、手元の画像を 1 面に置き、その面を変えずに残りを描きます。3 層分離では、合成画像を含む 4 面のうち 3 面が出力です。
- **RGBA** の A は透明度を表すアルファチャンネルです。髪の縁や薄い煙のような半透明部分も、色と一緒に PNG に保存できます。

モデルは画像から各層を推定します。人物の後ろに隠れた背景などは描き足すため、元の制作ファイルと同じレイヤーが復元される保証はありません。分離結果は各面を単独で確認し、背景・人物・エフェクトの順に重ねて、輪郭や透け方も確認してください。

## 何を用意するか

1. このフォークを取得し、[手動インストール](../../../README.md#manual-installation) の仮想環境作成から進めます。リンク先の `git clone` は公式版を取得するため省きます。追加機能は CLI から使います。
2. MOSS-Image 本体、対応するテキストエンコーダー、画像を圧縮・復元する VAE を用意します。設定例は事前量子化済みの ConvRot INT8 を使います。RGB 用と RGBA 用で VAE が異なります。
3. **学習する場合**は、覚えさせたい関係を示す画像の組を用意します。**推論する場合**は、その関係を学習した追加重み（LoRA）が必要です。用意できていれば [推論](#推論) に進めます。重みがない場合でも [テスト](#テスト) は実行できます。

### 透過画像用の VAE を準備する

[joint.yaml](joint.yaml) と [layers.yaml](layers.yaml) では、学習時も生成時も **入出力が 4 チャンネルの RGBA 対応 VAE** を使います。通常の RGB 用 VAE は透明度を扱えません。RGB 画像だけを扱う [pair.yaml](pair.yaml) では、この手順を省けます。

1. Hugging Face の [trmz/flux2-klein-alpha の VAE](https://huggingface.co/trmz/flux2-klein-alpha/blob/main/vae/diffusion_pytorch_model.safetensors) から `vae/diffusion_pytorch_model.safetensors` をダウンロードします。
2. 設定例をそのまま使う場合は、ファイル名を `flux2_klein_alpha_rgba_vae.safetensors` に変更し、`run.py` と同じ階層にある `models` フォルダに保存します。
3. YAML の `model.vae_path` が保存先と一致し、`model.model_kwargs.rgba` が `true` になっていることを確認します。元のファイル名を使う場合は、`vae_path` を実際のパスに変更します。

既存の `model` 欄で確認する項目は次の 2 つです。ほかの設定は残してください。

```yaml
model:
  vae_path: ./models/flux2_klein_alpha_rgba_vae.safetensors
  model_kwargs:
    rgba: true
```

## 設定の選び方

コマンドは `run.py` があるフォルダで実行します。YAML は学習や生成の設定ファイルです。モデルとデータの保存場所を自分の環境に合わせて書き換えてください。

| 設定 | 横に並べる学習画像の順序 | 指示の与え方 |
| --- | --- | --- |
| [pair.yaml](pair.yaml) | RGB の左面・右面 | 左は `a_text`、右は同名の txt |
| [joint.yaml](joint.yaml) | RGBA の背景・前景 | [joint.json](joint.json) の `texts` |
| [layers.yaml](layers.yaml) | 合成画像・背景・透過前景・透過エフェクト | [layers.json](layers.json) で `composite` を固定 |

### 3 層分離のデータ例

学習用の `data/layers/00001.png` は下記の順に連結した **2048×512 px の RGBA 画像 1 枚** です。同じ場所に `00001.txt` も置きます（データ読み込み用にファイルが必要ですが、`canvas_set` では中身を使わないため空や仮の文で構いません）。[layers.json](layers.json) のキー `00001` が、この画像と各面の説明を結び付けます。

| 面番号 | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 役割 | 合成画像 | 背景 | 人物 | エフェクト |
| JSON の名前 | `composite` | `background` | `foreground` | `effect` |
| 推論時 | 手元の画像を入力 | `panel_1.png` | `panel_2.png` | `panel_3.png` |

`texts` は各面への指示、`r` はモデルが面の役割を区別するための位置座標です。推論時も学習時の面順と座標を使います。`--key 00001` は JSON の項目を選び、`--input` は実際に分離する画像を指定します。新しい画像のファイル名は自由です。

## 学習

1. YAML 内のモデルパスを変更し、学習ごとに新しい `config.name` を指定します。どの設定例でも、用意した画像の組から新しい LoRA を学習できます。
2. 同じ大きさの正方形を横に連結した PNG と同名の txt をデータフォルダに置きます。各面 512 px なら 2 面で 1024×512、4 面で 2048×512 です。YAML の `resolution` は画像全体の面積基準です（例: 2048×512 は 1024×1024 と同じ面積のため `resolution: [1024]` を指定します）。合成画像と背景には不透明なアルファを付けます。左右反転や切り抜きで面順や境界が変わらないようにします。
3. `canvas_set` は 2〜5 面に対応します。画像ごとに JSON に項目を作り、`canvases`（面の名前）、`texts`（指示文）、`r`（位置座標）を画像と同じ順番で並べます。各面の指示には JSON の `texts` が使われるため、同名の txt は空や仮の文で構いません。
4. 設定例のバッチサイズは 1 です。学習中のプレビューは無効のままにしてください。保存までの動作を短時間で確認するには、`steps` と `save_every` を両方 1 にします。

目的に合うコマンドを 1 つ選びます。

```sh
python run.py config/examples/moss_canvas/pair.yaml
python run.py config/examples/moss_canvas/joint.yaml
python run.py config/examples/moss_canvas/layers.yaml
```

### 必要に応じて変更する設定

| 設定 | 効果 |
| --- | --- |
| `layout` | `aligned` は各面の中心を揃え、`continuous` は横続きに配置します。 |
| `text_to_image` | 有効にすると、指示文を処理するときに対応する面の画像も参照します。 |
| `individual_encode` | 面ごとに画像を圧縮し、隣の面の色が境界に混ざるのを防ぎます。 |
| `rgba` | 透明度を含む画像を読み込みます。入出力ともに 4 チャンネルの VAE が必要です。 |
| `fixed` | 指定した名前の面を入力として固定し、ほかの面だけを生成します。 |

背景と人物の 2 層に分ける場合は、学習画像と JSON の両方からエフェクトの面を外します。推論には同じ面構成で学習した LoRA を使います。

画風変換で固定面を縮小して右にずらす場合は、`canvas_set` に `fixed_size_range: [16, 32]` と `fixed_gap_range: [0, 16]` を追加します。
単位は 16 px のトークンです。元の PNG から固定面を切り出し、画素を縮小してから再エンコードします。推論では `--fixed-size 24 --fixed-gap 8` のように指定します。

## 推論

CUDA と bf16 を使用します。下記の LoRA は各学習で保存したファイルに置き換えます。
出力先には新しいディレクトリを指定します。固定面を除き、元の面番号で `panel_0.png` などを保存します。
指定した画像は正方形にリサイズされます。元の縦横比を保つには事前に正方形に整えてください。

```sh
python scripts/moss_canvas.py config/examples/moss_canvas/pair.yaml --lora pair.safetensors --prompt "A watercolor illustration." --out results/pair
python scripts/moss_canvas.py config/examples/moss_canvas/joint.yaml --lora joint.safetensors --key 00001 --out results/joint
python scripts/moss_canvas.py config/examples/moss_canvas/layers.yaml --lora layers.safetensors --key 00001 --input composite.png --out results/layers
```

3 層分離のコマンドでは、`composite.png` を分離したい画像に置き換えます。生成後は `results/layers` にある `panel_1.png`（背景）、`panel_2.png`（人物）、`panel_3.png`（エフェクト）を順に重ねて確認できます。

## テスト

```sh
python -m unittest testing.test_moss_canvas
```

小型のランダム初期化モデルで実行でき、学習済み重みは不要です。
