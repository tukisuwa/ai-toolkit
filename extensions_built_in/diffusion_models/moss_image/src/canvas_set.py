"""Training counterpart of RoPE Lab's MossMultiCanvasPrompts (2-5 virtual canvases, joint denoising).

The latent width is split into equal canvases; canvas i reads only text segment i.
Coordinates: centered h, w local to each canvas plus the layout origin (aligned: all 0),
r = r[i] for canvas i's images and text, text f = arange(own length) - own length.
Attention: image queries read every image key and their own canvas's text; text reads only its own text
(also in the text refiner). With 2 canvases and r = (0, right_r) this equals canvas_pair.
"""
import torch


def canvas_set_layout(h, w, text_len, spec, device):
    lengths = [int(x) for x in spec['lengths']]
    r_values = [float(x) for x in spec['r']]
    layout = spec.get('layout', 'aligned')
    count = len(lengths)
    if not 2 <= count <= 5 or len(r_values) != count:
        raise ValueError('canvas_set needs 2-5 canvases with one r each')
    if sum(lengths) != text_len or min(lengths) <= 0:
        raise ValueError('canvas_set lengths must split the text')
    if w % count:
        raise ValueError(f'{count} equal canvases need a token width divisible by {count}')
    panel_w = w // count
    if layout == 'aligned':
        origins = [0.0] * count
    elif layout == 'continuous':
        origins = [(i - (count - 1) / 2) * panel_w for i in range(count)]
    else:
        raise ValueError(f'Unknown canvas layout: {layout}')
    n = h * w
    coords = torch.zeros(n + text_len, 4, device=device)
    local_x = torch.arange(panel_w, device=device, dtype=torch.float32) - (panel_w - 1) / 2
    panel = (torch.arange(w, device=device) // panel_w).repeat(h)
    coords[:n, 2] = (torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2).repeat_interleave(w)
    coords[:n, 3] = torch.cat([local_x + o for o in origins]).repeat(h)
    coords[:n, 0] = torch.tensor(r_values, device=device)[panel]
    text = torch.cat([torch.full((length,), i, device=device) for i, length in enumerate(lengths)])
    start = n
    for length, origin, r in zip(lengths, origins, r_values):
        coords[start:start + length, 1] = torch.arange(length, device=device, dtype=torch.float32) - length
        coords[start:start + length, 3] = origin
        coords[start:start + length, 0] = r
        start += length
    allowed = torch.zeros(n + text_len, n + text_len, dtype=torch.bool, device=device)
    allowed[:n, :n] = True
    allowed[:n, n:] = panel[:, None] == text[None, :]
    if spec.get('text_to_image', False):
        allowed[n:, :n] = text[:, None] == panel[None, :]
    text_allowed = text[:, None] == text[None, :]
    allowed[n:, n:] = text_allowed
    return coords, allowed[None, None], text_allowed[None, None]


def canvas_fixed_layout(h, w, text_len, spec, device):
    """One canvas of a canvas set is a clean reference (t=0 tokens after the text), the rest are the live latent.

    spec: canvas_set spec plus fixed = index of the clean canvas. The live latent (h, w) holds the other canvases
    in order. Coordinates and attention are canvas_set_layout's for the full set, with the tokens reordered to
    [live images, text, fixed canvas], so the only difference from joint denoising is the fixed canvas's clock.
    spec fixed_shift_w (default 0) moves only the fixed canvas's image tokens along w (token units), as the
    RoPE Lab node's fixed_shift_w. spec fixed_size n (optional): the reference latent was resized to n x n; its
    tokens get a centered n x n grid (h centered on 0, w centered on fixed_shift_w) and the fixed canvas's r and
    attention, as the node's fixed_size.
    """
    count, fixed = len(spec['lengths']), int(spec['fixed'])
    if not 0 <= fixed < count or w % (count - 1):
        raise ValueError('canvas_fixed needs a valid fixed index and a live width divisible by the live canvas count')
    panel_w = w // (count - 1)
    full_w = panel_w * count
    coords, allowed, text_allowed = canvas_set_layout(h, full_w, text_len, spec, device)
    live_panels = torch.tensor([p for p in range(count) if p != fixed], device=device)
    rows = torch.arange(h, device=device)[:, None] * full_w
    x = torch.arange(w, device=device)
    live = (rows + live_panels[x // panel_w][None] * panel_w + (x % panel_w)[None]).flatten()
    ref = (rows + fixed * panel_w + torch.arange(panel_w, device=device)[None]).flatten()
    size = spec.get('fixed_size')
    if size is not None:
        size = int(size)
        ref = ref[:1].repeat(size * size)   # every reference token has the fixed canvas's attention pattern
    order = torch.cat((live, h * full_w + torch.arange(text_len, device=device), ref))
    coords = coords[order]
    if size is not None:
        grid = torch.arange(size, device=device, dtype=torch.float32) - (size - 1) / 2
        coords[-ref.numel():, 2] = grid.repeat_interleave(size)
        coords[-ref.numel():, 3] = grid.repeat(size)
    coords[-ref.numel():, 3] += float(spec.get('fixed_shift_w', 0))
    return coords, allowed[..., order][..., order, :], text_allowed
