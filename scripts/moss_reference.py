"""Sample MOSS-Image with a spatial manifest or an ordered list of edit references."""
import argparse
import sys
from pathlib import Path

import torch
import yaml
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolkit.config_modules import ModelConfig
from toolkit.util.get_model import get_model_class


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--key", help="Entry in spatial_manifest")
    source.add_argument("--reference", type=Path, action="append", help="Repeat in prompt order for edit mode")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model", help="Optional transformer override")
    parser.add_argument("--lora", type=Path, help="Trained LoRA, omitted for a baseline")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.size < 16 or args.size % 16 or args.steps < 1 or args.shift <= 0:
        parser.error("Use a positive multiple of 16 for size and positive steps and shift")
    if args.out.exists():
        parser.error("Choose a new output filename")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["config"]["process"][0]["model"]
    kw = cfg["model_kwargs"]
    if args.key is not None and not kw.get("spatial_reference"):
        parser.error("--key requires spatial_reference")
    if args.reference and not kw.get("edit"):
        parser.error("--reference requires edit")
    if args.model:
        cfg["name_or_path"] = args.model
    if args.lora:
        kw.setdefault("frozen_loras", []).append(dict(path=str(args.lora)))
        kw["frozen_lora_record_dir"] = str(args.out.parent / "records")
    config = ModelConfig(**cfg)
    model = get_model_class(config)(device="cuda", model_config=config, dtype="bf16")
    model.load_model()
    controls = []
    for path in args.reference or []:
        with Image.open(path) as image:
            controls.append(to_tensor(image.convert("RGB")))
    embeds = model.get_prompt_embeds(args.prompt, control_images=controls or None)
    model.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    specs = None
    if args.key is not None:
        refs, specs = model.load_spatial_references(args.key)
    else:
        refs = [model._encode_ref_latents(controls, target_pixels=args.size ** 2)]
    model.transformer.eval().to(model.device_torch)
    result = model.pipeline(
        conditional_embeds=embeds, unconditional_embeds=None, guidance_scale=1.0,
        height=args.size, width=args.size, num_inference_steps=args.steps, shift=args.shift,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
        ref_latents=refs, spatial_refs=specs, isolate_refs=model.kv_cache,
    )[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as output:
        result.save(output, format="PNG")


if __name__ == "__main__":
    main()
