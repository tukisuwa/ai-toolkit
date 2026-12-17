"""Training counterpart of RoPE Lab's independent masked reference layout."""
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor


def selection(mask, h, w, device):
    if mask is None:
        return torch.ones(h*w, dtype=torch.bool, device=device)
    mask = mask.to(device=device, dtype=torch.float32)
    if not torch.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
        raise ValueError('Masks must be finite and in [0,1]')
    return F.interpolate(mask.reshape(1, 1, *mask.shape[-2:]), (h, w), mode='area').flatten() >= .5


def spatial_layout(h, w, length, refs, specs, device):
    """Build RoPE coordinates and allowed attention for [image, text, references]."""
    if len(refs) != len(specs):
        raise ValueError('Reference/spec count mismatch')
    n = h*w
    start = n+length
    total = start+sum(x.shape[-2]*x.shape[-1] for x in refs)
    coords = torch.zeros(total, 4, device=device)
    coords[:n, 2] = (torch.arange(h, device=device)-(h-1)/2).repeat_interleave(w)
    coords[:n, 3] = (torch.arange(w, device=device)-(w-1)/2).repeat(h)
    coords[n:start, 1] = torch.arange(length, device=device)-length
    allowed = torch.zeros(total, total, device=device, dtype=torch.bool)
    allowed[:start, :start] = True
    for i, (latent, spec) in enumerate(zip(refs, specs)):
        rh, rw = latent.shape[-2:]
        end = start+rh*rw
        ch, cw = spec.get('center_h', 0), spec.get('center_w', 0)
        eh, ew = spec.get('extent_h', 0) or rh, spec.get('extent_w', 0) or rw
        yy = ((torch.arange(rh, device=device)+.5)*eh/rh-eh/2).repeat_interleave(rw)
        xx = ((torch.arange(rw, device=device)+.5)*ew/rw-ew/2).repeat(rh)
        if spec.get('mirror_horizontal', False):
            xx = -xx
        angle = math.radians(spec.get('rotation_degrees', 0))
        coords[start:end, 0] = i+1+spec.get('r_offset', 0)
        coords[start:end, 2] = math.sin(angle)*xx+math.cos(angle)*yy+ch
        coords[start:end, 3] = math.cos(angle)*xx-math.sin(angle)*yy+cw
        keys = selection(spec.get('reference_mask'), rh, rw, device)
        queries = selection(spec.get('target_mask'), h, w, device)
        allowed[start:end, start:end] = True
        if spec.get('isolate_reference', False):
            allowed[start:end, start:end] = ~keys[:, None] | keys[None, :]
        allowed[:n, start:end] = queries[:, None] & keys[None, :]
        if spec.get('text_reads_reference', False):
            allowed[n:n+length, start:end] = keys[None, :]
        start = end
    return coords, allowed[None, None]


class SpatialReferenceStore:
    """Content-addressed clean VAE latent cache; no model/KV activation cache."""
    def __init__(self, manifest, cache_dir, vae_path, resolution=512):
        self.manifest = Path(manifest).resolve()
        self.root = self.manifest.parent
        self.items = json.loads(self.manifest.read_text(encoding='utf-8'))
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.resolution = int(resolution)
        if self.resolution < 16:
            raise ValueError("reference_resolution must be at least 16")
        digest = hashlib.sha256()
        with Path(vae_path).open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        self.vae_hash = digest.hexdigest()

    def load(self, model, key):
        entries = self.items[key]
        if isinstance(entries, dict):
            if set(entries) != {"references"}:
                raise ValueError(f"Expected only references for {key}")
            entries = entries["references"]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Expected a nonempty reference list for {key}")
        specs, latents = [], []
        for entry in entries:
            spec = dict(entry)
            path = (self.root/spec.pop('image')).resolve()
            digest = hashlib.sha256(path.read_bytes()+json.dumps(
                [self.vae_hash, self.resolution, 'moss-spatial-v2', str(model.vae.dtype),
                 str(model.torch_dtype), model.load_rgba]).encode()).hexdigest()
            cached = self.cache / (digest+'.pt')
            if cached.exists():
                latent = torch.load(cached, map_location='cpu', weights_only=True)
            else:
                with Image.open(path) as image:
                    image = image.convert('RGBA' if model.load_rgba else 'RGB')
                    scale = min(1., self.resolution/max(image.size))
                    size = tuple(max(16, round(x*scale/16)*16) for x in image.size)
                    image = image.resize(size, Image.Resampling.BILINEAR)
                    tensor = to_tensor(image)[None]*2-1
                with torch.no_grad():
                    original_device = model.vae.device
                    try:
                        latent = model.encode_images(tensor, device=model.device_torch, dtype=model.torch_dtype)[0].detach().cpu()
                    finally:
                        model.vae.to(original_device)
                with NamedTemporaryFile(dir=self.cache, delete=False) as file:
                    temp = Path(file.name)
                try:
                    torch.save(latent, temp)
                    temp.replace(cached)
                finally:
                    temp.unlink(missing_ok=True)
            if latent.ndim != 3 or latent.shape[0] != 128 or not torch.isfinite(latent).all():
                raise ValueError(f'Invalid reference cache: {cached}')
            for name in ('reference_mask', 'target_mask'):
                if name in spec:
                    with Image.open(self.root/spec[name]) as mask:
                        spec[name] = to_tensor(mask.convert('L'))
            specs.append(spec)
            latents.append(latent.to(model.device_torch, model.torch_dtype))
        return [latents], specs
