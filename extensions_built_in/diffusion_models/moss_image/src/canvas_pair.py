"""Training counterpart of RoPE Lab's MossCanvasPrompts (two virtual canvases, joint denoising).

The latent grid (h, w) holds canvas A in its left half and canvas B in its right half.
The text is A's tokens followed by B's tokens. Same coordinates and attention as the
ComfyUI node with sharing_spatial='all', cross_bias 0, no hinge:
  - image coordinates: centered h; w local to each half plus the layout origin;
    r = right_r for B's images and text
  - text f: arange(own length) - own length; text w: own canvas origin
  - image queries read every image key and only their own canvas's text
  - text queries read only their own canvas's text (also in the text refiner)
"""
import torch


def canvas_pair_layout(h, w, text_len, pair, device):
    left_len, right_len = (int(x) for x in pair['lengths'])
    layout, right_r = pair.get('layout', 'aligned'), float(pair.get('right_r', 1.0))
    if left_len + right_len != text_len or left_len <= 0 or right_len <= 0:
        raise ValueError('canvas_pair lengths must split the text into A and B')
    if w % 2:
        raise ValueError('Two equal canvases require an even token-grid width')
    panel_w = w // 2
    if layout == 'continuous':
        origins = (-panel_w / 2, panel_w / 2)
    elif layout == 'aligned':
        origins = (0.0, 0.0)
    else:
        raise ValueError(f'Unknown canvas layout: {layout}')
    n = h * w
    coords = torch.zeros(n + text_len, 4, device=device)
    local_x = torch.arange(panel_w, device=device, dtype=torch.float32) - (panel_w - 1) / 2
    coords[:n, 2] = (torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2).repeat_interleave(w)
    coords[:n, 3] = torch.cat((local_x + origins[0], local_x + origins[1])).repeat(h)
    right_image = (torch.arange(w, device=device) >= panel_w).repeat(h)
    coords[:n, 0] = right_image * right_r
    coords[n:n + left_len, 1] = torch.arange(left_len, device=device, dtype=torch.float32) - left_len
    coords[n + left_len:, 1] = torch.arange(right_len, device=device, dtype=torch.float32) - right_len
    coords[n:n + left_len, 3] = origins[0]
    coords[n + left_len:, 3] = origins[1]
    coords[n + left_len:, 0] = right_r
    right_text = torch.arange(text_len, device=device) >= left_len
    allowed = torch.zeros(n + text_len, n + text_len, dtype=torch.bool, device=device)
    allowed[:n, :n] = True
    allowed[:n, n:] = right_image[:, None] == right_text[None, :]
    text_allowed = right_text[:, None] == right_text[None, :]
    allowed[n:, n:] = text_allowed
    return coords, allowed[None, None], text_allowed[None, None]
