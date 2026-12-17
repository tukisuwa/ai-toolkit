"""Run from repository root with python -m unittest testing.test_moss_canvas."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from extensions_built_in.diffusion_models.moss_image import MossImageModel
from extensions_built_in.diffusion_models.moss_image.src.canvas_pair import canvas_pair_layout
from extensions_built_in.diffusion_models.moss_image.src.frozen_lora import install_frozen_loras
from extensions_built_in.diffusion_models.moss_image.src.canvas_set import canvas_set_layout, canvas_fixed_layout
from extensions_built_in.diffusion_models.moss_image.src.transformer import MossImageParams, MossImageTransformer
from toolkit.models.v2.vae.flux2_kl import AutoEncoder


class CanvasTest(unittest.TestCase):
    def test_frozen_qkv_without_weight_materialization(self):
        class PackedLinear(torch.nn.Linear):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.in_features, self.out_features = 2, 6
                self.register_buffer("packed", torch.zeros(6, 2, dtype=torch.int8))

            @property
            def weight(self):
                raise AssertionError("unexpected dequantization")

            def forward(self, x):
                return x @ self.packed.float().T

        model = torch.nn.Module()
        model.dtype = torch.float32
        model.proj = torch.nn.ModuleDict({"qkv": PackedLinear()})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.safetensors"
            save_file({"proj.k.lora_A.weight": torch.ones(1, 2),
                       "proj.k.lora_B.weight": torch.ones(2, 1)}, str(path))
            install_frozen_loras(model, [{"path": path}], directory)
        x = torch.ones(1, 2, requires_grad=True)
        y = model.proj["qkv"](x)
        torch.testing.assert_close(y, torch.tensor([[0., 0., 2., 2., 0., 0.]]))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.))
        self.assertEqual(list(model.state_dict()), ["proj.qkv.packed"])

    def test_training_dispatch(self):
        model = MossImageTransformer(MossImageParams(
            dim=32, ffn_dim=64, num_heads=2, num_layers=1, text_dim=16, freq_dim=16, latent_channels=4
        ))
        cpu = torch.device("cpu")
        state = SimpleNamespace(
            model=model, transformer=model, device_torch=cpu, torch_dtype=torch.float32,
            is_edit=False, kv_cache=False, spatial_reference=False, canvas_pair={"a_text": "left"},
            canvas_a_embeds=torch.randn(1, 16), canvas_set=None,
        )
        caption = SimpleNamespace(text_embeds=[torch.randn(2, 16)])
        timestep = torch.tensor([500.])
        entry = dict(texts=["a", "b", "c"], canvases=["bg", "source", "fg"], r=[0, 1, 2])
        state.canvas_set_entries = {"test": entry}
        state.canvas_set_embeds = {t: torch.randn(2, 16) for t in entry["texts"]}
        for group in (None, {"text_to_image": True}, {"fixed": "source"}):
            if group:
                state.canvas_pair = None
                state.canvas_set = group
            clean = torch.randn(1, 4, 2, 6 if group else 4)
            noise = torch.randn_like(clean)
            batch = SimpleNamespace(latents=clean, file_items=[SimpleNamespace(path="test.png")])
            pred = MossImageModel.get_noise_prediction(state, (clean + noise) / 2, timestep, caption, batch)
            self.assertEqual(pred.shape, clean.shape)
            if group and "fixed" in group:
                torch.testing.assert_close(pred[..., 2:4], (noise - clean)[..., 2:4])
            model.zero_grad()
            (pred - noise + clean).square().mean().backward()
            self.assertTrue(model.final_linear_video.weight.grad.abs().sum() > 0)

    def test_individual_rgba_encode(self):
        panels = []
        def encode(x):
            panels.append(x)
            return x
        cpu = torch.device("cpu")
        vae = SimpleNamespace(device=cpu, dtype=torch.float32, params=SimpleNamespace(in_channels=4),
                              to=lambda device: None, encode=encode)
        state = SimpleNamespace(vae=vae, canvas_set={"individual_encode": True})
        x = torch.randn(4, 16, 48)
        y = MossImageModel.encode_images(state, [x], cpu, torch.float32)
        self.assertEqual(len(panels), 3)
        torch.testing.assert_close(x, y[0])
        rgb = MossImageModel.encode_images(state, [x[:3]], cpu, torch.float32)
        self.assertTrue((rgb[:, 3] == 1).all())

    def test_pair_equivalence(self):
        for layout in ("aligned", "continuous"):
            spec = dict(lengths=[1, 2], layout=layout, r=[0, 2], right_r=2)
            pair = canvas_pair_layout(2, 4, 3, spec, "cpu")
            group = canvas_set_layout(2, 4, 3, spec, "cpu")
            for left, right in zip(pair, group):
                torch.testing.assert_close(left, right)

    def test_fixed_mask(self):
        spec = dict(lengths=[1, 1, 1], r=[0, 1, 2], fixed=1)
        coords, mask, text = canvas_fixed_layout(2, 4, 3, spec, "cpu")
        self.assertEqual(coords[:, 0].tolist(), [0, 0, 2, 2] * 2 + [0, 1, 2] + [1] * 4)
        self.assertEqual(mask[0, 0, -1, 8:11].tolist(), [False, True, False])
        self.assertTrue(torch.equal(text[0, 0], torch.eye(3, dtype=torch.bool)))
        self.assertFalse(mask[0, 0, 9, -1])
        spec["text_to_image"] = True
        self.assertTrue(canvas_fixed_layout(2, 4, 3, spec, "cpu")[1][0, 0, 9, -1])

    def test_backward(self):
        model = MossImageTransformer(MossImageParams(
            dim=32, ffn_dim=64, num_heads=2, num_layers=1, text_dim=16, freq_dim=16, latent_channels=4
        ))
        model.enable_gradient_checkpointing()
        for kwargs in (
            {},
            dict(canvas_pair=dict(lengths=[1, 2])),
            dict(canvas_set=dict(lengths=[1, 2], r=[0, 1])),
            dict(canvas_fixed=dict(lengths=[1, 1, 1], r=[0, 1, 2], fixed=1),
                 ref_latents=[[torch.randn(4, 2, 2)]]),
            dict(canvas_fixed=dict(lengths=[1, 1, 1], r=[0, 1, 2], fixed=0,
                                   fixed_size=1, fixed_shift_w=2.5),
                 ref_latents=[[torch.randn(4, 1, 1)]]),
        ):
            x = torch.randn(1, 4, 2, 4, requires_grad=True)
            y = model(x, torch.tensor([500.]), torch.randn(1, 3, 16), None, **kwargs)
            self.assertEqual(y.shape, x.shape)
            y.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0)

    def test_vae_channels(self):
        for channels in (3, 4):
            for size in (96, 128):
                params = AutoEncoder.aitk_config_from_state_dict({
                    "encoder.conv_in.weight": torch.empty(8, channels, 3, 3),
                    "decoder.conv_out.weight": torch.empty(channels, 8, 3, 3),
                    "decoder.up.0.block.0.conv1.bias": torch.empty(size),
                })
                self.assertEqual((params.in_channels, params.out_ch), (channels, channels))
