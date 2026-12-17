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

## Train a LoRA

1. Pack corresponding square panels side by side in a PNG. For three-layer separation, four 512 px panels make one 2048 by 512 RGBA strip. Keep the composite and background opaque. Preserve the alpha channels of the foreground and effect.
2. Put `00001.png` and `00001.txt` in the configured dataset folder. For `canvas_pair`, the caption describes the right panel. For `canvas_set`, add one JSON entry per filename stem. Keep panel names, prompts and position coordinates (`r`) in matching order. The JSON supplies the prompts.
3. Choose a new run name and set the paths in your YAML. Each recipe starts a new LoRA from your paired training data. Keep batch size at one and training previews disabled.
4. Run your chosen recipe. For a smoke test, set `steps` and `save_every` to 1 first.

```sh
python run.py config/examples/moss_canvas/layers.yaml
```

## Sample with a trained LoRA

Replace the example checkpoint names with your own. Use a new output directory for each run. The first two examples use the SFT defaults. The last uses Turbo with eight steps.

```sh
python scripts/moss_canvas.py config/examples/moss_canvas/pair.yaml --lora pair.safetensors --prompt "A watercolor illustration." --out results/pair
python scripts/moss_canvas.py config/examples/moss_canvas/joint.yaml --lora joint.safetensors --key 00001 --out results/joint
python scripts/moss_canvas.py config/examples/moss_canvas/layers.yaml --lora layers.safetensors --key 00001 --input composite.png --out results/layers --model models/moss_image_sft_turbo_int8_convrot.safetensors --steps 8 --shift 3
```

The manifest key selects prompts and panel roles. The input filename can be different. The script resizes the input to a square and saves one PNG per generated canvas, retaining the original indices. With the layers recipe, panel 0 is the fixed input. Stack `panel_1.png`, `panel_2.png` and `panel_3.png` in that order to preview the result.
