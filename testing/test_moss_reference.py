"""CPU checks for MOSS reference attention, cache and merge semantics."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from PIL import Image
from safetensors.torch import save_file

from extensions_built_in.diffusion_models.moss_image.src.frozen_lora import merge_loras_into_bf16
from extensions_built_in.diffusion_models.moss_image.src.spatial_reference import (
    SpatialReferenceStore, spatial_layout,
)
from extensions_built_in.diffusion_models.moss_image.src.transformer import MossImageParams, MossImageTransformer


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = MossImageTransformer(MossImageParams(
            dim=32, ffn_dim=64, num_heads=2, num_layers=2, text_dim=16, freq_dim=16, latent_channels=4
        ))
        self.args = (torch.randn(1, 4, 2, 2), torch.tensor([500.]), torch.randn(1, 2, 16))
        self.refs = [[torch.randn(4, 1, 2), torch.randn(4, 2, 2)]]

    def test_spatial_positions_and_masks(self):
        spec = dict(center_h=2, center_w=-1, extent_w=4, rotation_degrees=90,
                    mirror_horizontal=True, r_offset=2, isolate_reference=True,
                    reference_mask=torch.tensor([[1., 0.]]), target_mask=torch.tensor([[0., 1.], [0., 0.]]))
        coords, attention = spatial_layout(2, 2, 2, self.refs[0], [spec, {}], "cpu")
        torch.testing.assert_close(coords[6:8], torch.tensor([[3., 0., 3., -1.], [3., 0., 1., -1.]]))
        mask = attention[0, 0]
        self.assertEqual(mask[:4, 6].tolist(), [False, True, False, False])
        self.assertFalse(mask[:6, 7].any())
        self.assertFalse(mask[6, 7])
        self.assertFalse(mask[4:6, 6:].any())
        self.assertFalse(mask[6:, :6].any())
        self.assertFalse(mask[6:8, 8:].any())
        self.assertTrue(mask[:4, 8:].all())

    def test_masked_reference_and_backward(self):
        self.model.enable_gradient_checkpointing()
        specs = [dict(reference_mask=torch.tensor([[1., 0.]]), isolate_reference=True), {}]
        y = self.model(*self.args, ref_latents=self.refs, spatial_refs=specs)
        changed = self.refs[0][0].clone()
        changed[:, :, 1] += 100
        z = self.model(*self.args, ref_latents=[[changed, self.refs[0][1]]], spatial_refs=specs)
        torch.testing.assert_close(y, z)
        y.square().mean().backward()
        self.assertTrue(self.model.video_embedder.weight.grad.abs().sum() > 0)
        with self.assertRaises(ValueError):
            self.model(*self.args, ref_latents=self.refs, spatial_refs=specs, isolate_refs=True)

    def test_independence_and_kv_reuse(self):
        self.model.independent_refs = True
        ref_a, ref_b = self.refs[0]
        cache, other = {}, {}
        first = self.model(*self.args, ref_latents=self.refs, isolate_refs=True, ref_kv_cache=cache)
        second = self.model(*self.args, ref_latents=[[ref_a, -ref_b]], isolate_refs=True, ref_kv_cache=other)
        self.assertFalse(torch.allclose(first, second))
        for layer, pair in cache["kv"].items():
            for a, b in zip(pair, other["kv"][layer]):
                torch.testing.assert_close(a[:, :, :2], b[:, :, :2])
        next_args = (self.args[0] * 0.5, torch.tensor([250.]), self.args[2])
        cached = self.model(*next_args, isolate_refs=True, ref_kv_cache=cache)
        live = self.model(*next_args, ref_latents=self.refs, isolate_refs=True)
        torch.testing.assert_close(cached, live)
        self.model.enable_gradient_checkpointing()
        self.model(*self.args, ref_latents=self.refs, isolate_refs=True).sum().backward()
        self.assertTrue(torch.isfinite(self.model.video_embedder.weight.grad).all())
        with self.assertRaises(ValueError):
            self.model(*self.args, ref_latents=self.refs)

    def test_spatial_cache(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "ref.png"
            Image.new("RGB", (32, 16), "red").save(image)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"a": [{"image": image.name}]}), encoding="utf-8")
            store = SpatialReferenceStore(manifest, root / "cache", manifest)
            calls = []
            def encode(tensor, **kwargs):
                calls.append(tensor.shape)
                return torch.ones(1, 128, 1, 2)
            vae = SimpleNamespace(device="cpu", dtype=torch.float32, to=lambda device: None)
            model = SimpleNamespace(vae=vae, device_torch="cpu", torch_dtype=torch.float32,
                                    load_rgba=False, encode_images=encode)
            store.load(model, "a")
            store.load(model, "a")
            self.assertEqual(len(calls), 1)
            Image.new("RGB", (32, 16), "blue").save(image)
            store.load(model, "a")
            self.assertEqual(len(calls), 2)

    def test_merge_split_qkv_and_validation(self):
        model = torch.nn.Module()
        model.proj = torch.nn.ModuleDict({"qkv": torch.nn.Linear(2, 6, bias=False, dtype=torch.bfloat16)})
        layer = model.proj["qkv"]
        original = layer.weight.detach().clone()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "adapter.safetensors"
            save_file({"diffusion_model.proj.k.lora_A.weight": torch.ones(1, 2),
                       "diffusion_model.proj.k.lora_B.weight": torch.ones(2, 1),
                       "diffusion_model.proj.k.alpha": torch.tensor(2.)}, str(path))
            adapter = dict(path=path, strength=0.25)
            with self.assertRaises(ValueError):
                merge_loras_into_bf16(model, [adapter, dict(path=path, strength=float("nan"))])
            layer.is_ostris_quantized = True
            with self.assertRaises(ValueError):
                merge_loras_into_bf16(model, [adapter])
            torch.testing.assert_close(layer.weight, original)
            layer.is_ostris_quantized = False
            info = merge_loras_into_bf16(model, [adapter, adapter], folder)
            self.assertEqual(info["modules_merged"], 1)
            self.assertTrue(Path(info["record"]).is_file())
            original[2:4] += 1
            torch.testing.assert_close(layer.weight, original)
