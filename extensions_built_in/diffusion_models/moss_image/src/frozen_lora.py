"""Merge LoRAs before quantization or attach fixed residuals after loading.

Nonpersistent buffers follow module placement, never enter optimizer/state_dict.
Hooks keep input autograd enabled: only adapter weights are frozen.
"""
import hashlib
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def _plan_loras(model, entries):
    plans, records = [], []
    modules = dict(model.named_modules())
    for entry in entries:
        path = Path(entry['path']).resolve()
        strength = float(entry.get('strength', 1.0))
        if not math.isfinite(strength):
            raise ValueError('LoRA strength must be finite')
        sd = load_file(str(path), device='cpu')
        used, count = set(), 0
        for key, down in sd.items():
            suffix = next((s for s in ('.lora_A.weight', '.lora_down.weight') if key.endswith(s)), None)
            if suffix is None:
                continue
            base = key[:-len(suffix)]
            up_key = base+('.lora_B.weight' if suffix=='.lora_A.weight' else '.lora_up.weight')
            if up_key not in sd:
                raise ValueError(f'Missing {up_key}')
            up = sd[up_key]
            name = base.removeprefix('diffusion_model.').removeprefix('model.diffusion_model.')
            offset = 0
            split = name.endswith(('proj.q', 'proj.k', 'proj.v'))
            if split:
                part = name[-1]
                name = name[:-1]+'qkv'
            module = modules.get(name)
            if not isinstance(module, torch.nn.Linear):
                raise ValueError(f'Unknown LoRA target: {base}')
            # OstrisLinear.weight materializes a full dequantized matrix, even for shape/device.
            expected_out = module.out_features
            if split:
                expected_out //= 3
                offset = ('q', 'k', 'v').index(part) * expected_out
            if (down.ndim != 2 or up.ndim != 2 or down.shape[0] < 1
                    or up.shape != (expected_out, down.shape[0]) or down.shape[1] != module.in_features):
                raise ValueError(f'Invalid LoRA dimensions: {key}')
            alpha_key = base+'.alpha'
            alpha = float(sd[alpha_key].item()) if alpha_key in sd else down.shape[0]
            if not math.isfinite(alpha) or not torch.isfinite(down).all() or not torch.isfinite(up).all():
                raise ValueError(f'Nonfinite LoRA: {key}')
            used.update((key, up_key))
            if alpha_key in sd:
                used.add(alpha_key)
            plans.append((module, down, up, offset, strength*alpha/down.shape[0]))
            count += 1
        if not count or set(sd)-used:
            raise ValueError(f'Unsupported/unconsumed LoRA tensors in {path}: {sorted(set(sd)-used)[:8]}')
        records.append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'strength': strength, 'projections': count})
    return plans, records


@torch.no_grad()
def merge_loras_into_bf16(model, entries, record_dir=None):
    """Accumulate in FP32 per layer, then cast once before optional quantization."""
    plans, records = _plan_loras(model, entries)
    grouped = {}
    for module, down, up, offset, scale in plans:
        if getattr(module, "is_ostris_quantized", False) or not module.weight.is_floating_point():
            raise ValueError("merge_loras requires a floating-point base checkpoint before quantization")
        grouped.setdefault(module, []).append((down, up, offset, scale))

    for module, updates in grouped.items():
        weight = module.weight
        merged = weight.detach().to(device="cpu", dtype=torch.float32, copy=True)
        for down, up, offset, scale in updates:
            merged[offset:offset + up.shape[0]].addmm_(up.float(), down.float(), alpha=scale)
        weight.copy_(merged)

    record = _write_record(records, record_dir, "merged-bf16-lora-v1") if record_dir else None
    return dict(adapters=len(records), modules_merged=len(grouped), projections=len(plans), record=record)


def install_frozen_loras(model, entries, record_dir):
    if getattr(model, '_frozen_lora_installed', False):
        raise ValueError('Frozen LoRAs are already installed')
    plans, records = _plan_loras(model, entries)
    for index, (module, down, up, offset, scale) in enumerate(plans):
        dn, un = f'_fixed_lora_{index}_down', f'_fixed_lora_{index}_up'
        dtype = model.dtype
        tensor = next(module.parameters(recurse=False), None)
        if tensor is None:
            tensor = next(module.buffers(recurse=False))
        module.register_buffer(dn, down.detach().to(device=tensor.device, dtype=dtype), persistent=False)
        module.register_buffer(un, up.detach().to(device=tensor.device, dtype=dtype), persistent=False)
        def hook(layer, args, output, dn=dn, un=un, offset=offset, scale=scale):
            if scale == 0:
                return output
            x = args[0]
            d = getattr(layer, dn).to(device=x.device, dtype=x.dtype)
            u = getattr(layer, un).to(device=x.device, dtype=x.dtype)
            delta = F.linear(F.linear(x, d), u)*scale
            delta = F.pad(delta, (offset, output.shape[-1]-offset-delta.shape[-1]))
            return output+delta.to(output.dtype)
        module.register_forward_hook(hook)
    model._frozen_lora_installed = True
    return _write_record(records, record_dir, "fixed-residual-lora-v1")


def _write_record(records, record_dir, kind):
    encoded = json.dumps({"format": kind, "adapters": records}, indent=2)
    destination = Path(record_dir)
    destination.mkdir(parents=True, exist_ok=True)
    record = destination/(hashlib.sha256(encoded.encode()).hexdigest()+'.json')
    record.write_text(encoded, encoding='utf-8')
    return str(record)
