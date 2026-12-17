# Joint generation and RGBA layers for MOSS-Image

[Fork overview](../../../README.md) · [Japanese guide](README.md)

A canvas is one image in a related set. Imagine prompting one canvas with "an empty room with a window" and another with "a painter on a transparent background." At each denoising step, both images can see each other, while each reads its own prompt. A LoRA trained on paired examples can learn how the subject and setting fit together. You get two PNGs you can edit independently.

You can also hold one canvas fixed. In the [three-layer example](three-layer-demo.png), the input illustration stays fixed while MOSS-Image generates the landscape, the character with butterflies and the icy wind effect together. The model estimates hidden areas, so recomposing the outputs can differ from the input.

## Choose a recipe

| Recipe | Training strip, left to right | Inference |
| --- | --- | --- |
| [pair.yaml](pair.yaml) | Two RGB versions of one scene | Set `a_text` in YAML and supply the right prompt with `--prompt`. |
| [joint.yaml](joint.yaml) | Background and transparent foreground | Select both prompts from [joint.json](joint.json) with `--key`. |
| [layers.yaml](layers.yaml) | Composite, background, foreground, effect | Pass a composite with `--input` and select the layer descriptions in [layers.json](layers.json). |

## Set up

Use this fork and follow the [manual installation instructions](../../../README.md#manual-installation) starting at virtual environment creation. The upstream clone commands fetch the original repository. Run commands from this fork's root. The sampling script uses CUDA and bfloat16.

Supply the MOSS-Image transformer, text encoder and VAE at the paths in your YAML. The examples use ConvRot INT8 checkpoints. Transparent layers require a VAE with four input and output channels. The fourth channel stores opacity.

The repository includes code and example configurations. Model weights, task LoRAs and training datasets are separate. To check the implementation without downloading weights, run the following test.

```sh
python -m unittest testing.test_moss_canvas
```

### Set up the RGBA VAE

Both [joint.yaml](joint.yaml) and [layers.yaml](layers.yaml) require four-channel input and output for training and sampling. A standard RGB VAE cannot preserve transparency. Skip this step for the RGB-only [pair.yaml](pair.yaml) example.

1. Download `vae/diffusion_pytorch_model.safetensors` from [trmz/flux2-klein-alpha on Hugging Face](https://huggingface.co/trmz/flux2-klein-alpha/blob/main/vae/diffusion_pytorch_model.safetensors).
2. To use the example paths, rename the file to `flux2_klein_alpha_rgba_vae.safetensors` and place it in the `models` directory next to `run.py`. To keep the original filename, set `vae_path` to the actual file path.
3. Check these two fields in the existing `model` section and keep the other settings.

```yaml
model:
  vae_path: ./models/flux2_klein_alpha_rgba_vae.safetensors
  model_kwargs:
    rgba: true
```

## Train a LoRA

1. Pack corresponding square panels side by side in a PNG. For three-layer separation, four 512 px panels make one 2048 by 512 RGBA strip. Because `resolution` in YAML is area-based, 2048 by 512 matches `resolution: [1024]` (the same pixel area as 1024 by 1024). Keep the composite and background opaque. Preserve the alpha channels of the foreground and effect.
2. Put `00001.png` and `00001.txt` in the configured dataset folder. For `canvas_pair`, the caption describes the right panel. For `canvas_set`, add one JSON entry per filename stem and keep panel names, prompts and position coordinates (`r`) in matching order. The JSON supplies the prompts, so `00001.txt` only needs to exist for the dataset loader (it can be empty or placeholder text).
3. Choose a new run name and set the paths in your YAML. Each recipe starts a new LoRA from your paired training data. Keep batch size at 1 and training previews disabled.
4. Run your chosen recipe. For a smoke test, set `steps` and `save_every` to 1 first.

```sh
python run.py config/examples/moss_canvas/layers.yaml
```

### Optional settings

| Setting | Effect |
| --- | --- |
| `layout` | `aligned` centers each canvas at the same origin; `continuous` places them side by side. |
| `text_to_image` | Lets each canvas's text tokens attend to its own image tokens. |
| `individual_encode` | Encodes each panel separately with the VAE to prevent color bleeding across panel edges. |
| `rgba` | Loads four-channel RGBA images. Requires a four-channel VAE. |
| `fixed` | Holds the named canvas fixed as a clean input and generates only the remaining panels. |

For two-layer separation (background and foreground only), remove the effect panel from both the training strips and the JSON manifest, and sample with a LoRA trained on that layout.

To shrink and shift the fixed panel to the right (for example in style transfer), add `fixed_size_range: [16, 32]` and `fixed_gap_range: [0, 16]` under `canvas_set` (measured in 16 px tokens). The loader crops the fixed panel from the source PNG, resizes the pixels and re-encodes it. At inference, pass `--fixed-size 24 --fixed-gap 8`.

## Sample with a trained LoRA

Choose one command. Replace the LoRA filename with your trained checkpoint and use a new output directory. For layer separation, replace `composite.png` with the illustration you want to split.

```sh
python scripts/moss_canvas.py config/examples/moss_canvas/pair.yaml --lora pair.safetensors --prompt "A watercolor illustration." --out results/pair
python scripts/moss_canvas.py config/examples/moss_canvas/joint.yaml --lora joint.safetensors --key 00001 --out results/joint
python scripts/moss_canvas.py config/examples/moss_canvas/layers.yaml --lora layers.safetensors --key 00001 --input composite.png --out results/layers
```

The manifest key selects prompts and panel roles. The input filename can be different. The script resizes the input to a square and saves one PNG per generated canvas, retaining the original indices. With the layers recipe, panel 0 is the fixed input. Stack `panel_1.png`, `panel_2.png` and `panel_3.png` in that order to preview the result.
