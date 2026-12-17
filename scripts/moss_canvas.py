"""Joint MOSS sampling from a canvas_pair or canvas_set training YAML."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolkit.config_modules import ModelConfig
from toolkit.util.get_model import get_model_class
from extensions_built_in.diffusion_models.moss_image.src.pipeline import moss_sigmas


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--model", help="Override the training transformer, e.g. with a Turbo checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key", help="canvas_set manifest key")
    parser.add_argument("--prompt", help="canvas_pair right prompt")
    parser.add_argument("--input", type=Path, help="clean panel for fixed mode")
    parser.add_argument("--fixed-size", type=int, help="reference side in 16-pixel tokens")
    parser.add_argument("--fixed-gap", type=int, default=0, help="gap in tokens when resizing a reference")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--shift", type=float, default=5.0)
    args = parser.parse_args()
    if args.size < 16 or args.size % 16 or args.steps < 1 or args.shift <= 0:
        parser.error("Use a positive multiple of 16 for size and positive steps and shift")
    process = yaml.safe_load(args.config.read_text(encoding="utf-8"))["config"]["process"][0]
    cfg = process["model"]
    if args.model:
        cfg["name_or_path"] = args.model
    kw = cfg["model_kwargs"]
    pair = kw.pop("canvas_pair", None)
    group = kw.pop("canvas_set", None)
    if bool(pair) == bool(group):
        parser.error("Set exactly one of canvas_pair or canvas_set")
    fixed = None
    if pair:
        if args.prompt is None:
            parser.error("canvas_pair requires --prompt")
        texts = [pair["a_text"], args.prompt]
        spec = dict(layout=pair.get("layout", "aligned"), right_r=pair.get("right_r", 1.0))
        mode = "canvas_pair"
    else:
        entries = json.loads(Path(group["manifest"]).read_text(encoding="utf-8"))
        if args.key not in entries:
            parser.error("Provide an existing manifest --key")
        entry = entries[args.key]
        texts = entry["texts"]
        spec = dict(layout=group.get("layout", "aligned"), r=entry["r"],
                    text_to_image=group.get("text_to_image", False))
        mode = "canvas_set"
        if group.get("fixed"):
            fixed = entry["canvases"].index(group["fixed"])
            spec.update(fixed=fixed, fixed_shift_w=group.get("fixed_shift_w", 0))
            mode = "canvas_fixed"
    if (fixed is None) != (args.input is None):
        parser.error("Supply --input only and always for fixed mode")
    if args.fixed_size is not None:
        if fixed is None or args.fixed_size < 1:
            parser.error("--fixed-size requires a fixed panel and a positive token count")
        spec.update(fixed_size=args.fixed_size,
                    fixed_shift_w=(args.size / 16 + args.fixed_size) / 2 + args.fixed_gap)
    args.out.mkdir(parents=True, exist_ok=False)
    kw.setdefault("frozen_loras", []).append(dict(path=str(args.lora)))
    kw["frozen_lora_record_dir"] = str(args.out / "records")
    config = ModelConfig(**cfg)
    model = get_model_class(config)(device="cuda", model_config=config, dtype="bf16")
    model.load_model()
    device, dtype = model.device_torch, model.torch_dtype
    parts = [model.get_prompt_embeds(t).text_embeds[0].to(device, dtype) for t in texts]
    spec["lengths"] = [p.shape[0] for p in parts]
    embeds = torch.cat(parts)[None]
    mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=device)
    model.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    model.transformer.eval().to(device)
    extra = {mode: spec}
    if fixed is not None:
        with Image.open(args.input) as image:
            image = image.convert("RGBA" if model.load_rgba else "RGB")
            side = args.fixed_size * 16 if args.fixed_size else args.size
            image = image.resize((side, side), Image.Resampling.LANCZOS if args.fixed_size else Image.Resampling.BILINEAR)
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1) / 127.5 - 1
        extra["ref_latents"] = [[model.encode_images([pixels], device=device, dtype=dtype)[0]]]
    live = [i for i in range(len(texts)) if i != fixed]
    width = args.size // 16
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    x = torch.randn((1, 128, width, width * len(live)), generator=generator).to(device)
    sigmas = moss_sigmas(args.steps, shift=args.shift).to(device)
    for sigma, nxt in zip(sigmas, sigmas[1:]):
        velocity = model.transformer(x.to(dtype), (sigma * 1000).expand(1), embeds, mask, **extra)
        x = x + (nxt - sigma) * velocity.float()
    for index, panel in zip(live, x.split(width, dim=-1)):
        decoded = model.decode_latents(panel, device=device, dtype=torch.float32)[0]
        pixels = ((decoded.clamp(-1, 1) + 1) * 127.5).round().byte()
        Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(args.out / f"panel_{index}.png")


if __name__ == "__main__":
    main()
