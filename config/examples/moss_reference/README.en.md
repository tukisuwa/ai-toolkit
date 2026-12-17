# Generate one image from multiple references

[Overview](../../../README.md) · [Japanese guide](README.md)

Suppose you have a character illustration and a city at sunset. You want one picture of the character in that city, lit by the setting sun. Choose how to tell the model what to use from each input.

- **[Spatial references](spatial.yaml)** let you select areas of an image. For example, use a black-and-white mask to keep the person and exclude the original background.
- **[Independent edit references](independent.yaml)** let you give instructions by image number, such as "Place the person from image 1 in the scene from image 2." No masks are required.

[Prepare training data](#prepare-and-train) · [Generate an image](#sample) · [Merge a LoRA into the base model](#optional-lora-merge-before-quantization)

## Prepare and train

Follow the [manual installation](../../../README.md#manual-installation) starting at virtual environment setup. Run commands from the folder containing `run.py`. In the YAML configuration, set `name_or_path` to your MOSS-Image model, `te_name_or_path` to the text encoder and `vae_path` to the image encoder and decoder. The examples use an image-capable Qwen3.5-9B checkpoint; edit mode requires image input support. Use a batch size of 1.

For each training example, provide a finished image showing the desired result, an instruction in a text file and the separate reference images.

Place the target and caption in `data/reference/target/00001.png` and `00001.txt`. Put matching images in `data/reference/subject/00001.png` and `data/reference/background/00001.png`. For spatial mode, also supply `data/reference/masks/00001.png` or remove both mask-related fields in [references.json](references.json). Add a manifest entry for each target stem. Image and mask paths are relative to the manifest.

For edit mode, `control_path_1` and `control_path_2` determine the reference order. Use that same order in captions. Enable `edit`, `kv_cache` and `independent_refs` together. Spatial mode has its own attention mask and cannot be combined with edit mode or the joint canvas layouts.

In independent mode, the image generator can read both references, while each reference only reads itself. The instruction encoder still sees both images together, so the model can mix attributes.

Choose one command and give each training run a new name.

```sh
python run.py config/examples/moss_reference/spatial.yaml
python run.py config/examples/moss_reference/independent.yaml
```

## Spatial controls

Set these fields alongside each `image` in the manifest. They change positional encoding and attention. The model still generates the final pixels.

| Field | Function |
| --- | --- |
| `center_w`, `center_h` | Offset from the center in 16 px tokens, positive right and down |
| `extent_w`, `extent_h` | Coordinate width and height, defaulting to the reference token grid |
| `mirror_horizontal`, `rotation_degrees` | Mirror, then rotate the reference coordinates |
| `r_offset` | Offset added to the reference index coordinate (default: 1 for the first reference, 2 for the second) |
| `reference_mask` | Select readable reference tokens |
| `target_mask` | Select output tokens that can directly read this reference |
| `isolate_reference` | Prevent selected reference tokens from attending to excluded ones |
| `text_reads_reference` | Let text tokens read selected reference tokens, off by default |

Masks use white for inclusion, thresholded at 0.5 after area resizing. Information can still spread indirectly to masked-out output regions through other generated tokens. Reference images are scaled down to fit `reference_resolution` and snapped to multiples of 16. The VAE latents are cached under `spatial_cache_dir`.

## Sample

Run one command below on a CUDA device with bfloat16 support. Use a new filename for `--out`. Replace the LoRA path with your checkpoint or omit the `--lora` option to try the configured base model. For spatial mode, `--key` selects a set of images from the JSON file. For edit mode, repeat `--reference` in the order used by your prompt.

```sh
python scripts/moss_reference.py config/examples/moss_reference/spatial.yaml --key 00001 --prompt "A character in a detailed environment." --lora spatial.safetensors --out results/spatial.png
python scripts/moss_reference.py config/examples/moss_reference/independent.yaml --reference data/reference/subject/00001.png --reference data/reference/background/00001.png --prompt "Place the person from image 1 in the scene from image 2." --lora independent.safetensors --out results/edit.png
```

## Optional LoRA merge before quantization

Use this option if you want to train on top of an existing LoRA, such as a particular art style. The loader combines the LoRA with the base model before reducing the precision of the weights to save memory. Skip this step for ordinary reference training.

Update these fields in the existing model section and keep the reference settings in `model_kwargs`.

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

Start with a floating-point checkpoint. The loader accumulates deltas from one or more ordinary linear LoRAs in FP32, casts each layer back to its original dtype and then applies quantization. The source files stay unchanged. Use the same merge settings when sampling because the trained LoRA only stores the new updates. Avoid applying the same adapter again through `frozen_loras` (including `--lora` during sampling).

## Test

```sh
python -m unittest testing.test_moss_reference
```

This runs on a small randomly initialized model and does not require pretrained weights.
