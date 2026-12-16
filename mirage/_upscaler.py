from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from ._weights import get_weight


class _SRVGGNet(nn.Module):
    def __init__(self, num_feat: int = 64, num_conv: int = 32, upscale: int = 4) -> None:
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(3, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def _load_params(path) -> dict:
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if key in sd:
            return sd[key]
    return sd


def load_esrgan(device: torch.device) -> nn.Module:
    sd_a = _load_params(get_weight("realesr-general-x4v3.pth"))
    sd_b = _load_params(get_weight("realesr-general-wdn-x4v3.pth"))
    blended = {k: 0.5 * sd_a[k] + 0.5 * sd_b[k] for k in sd_a}

    model = _SRVGGNet()
    model.load_state_dict(blended)
    model.eval().to(device)
    if device.type == "cuda":
        model = model.half()
        try:
            model = torch.compile(model)
        except Exception:
            pass
    return model


@torch.no_grad()
def upscale(img: Image.Image, model: nn.Module, device: torch.device,
            tile: int = 400, tile_pad: int = 10) -> Image.Image:
    scale = 4
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    arr = np.array(img).astype(np.float32) / 255.0
    h, w = arr.shape[:2]

    pad_h, pad_w = (-h % scale), (-w % scale)
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    ph, pw = arr.shape[:2]

    out = np.zeros((ph * scale, pw * scale, 3), dtype=np.float32)

    ys = list(range(0, ph, tile)) or [0]
    xs = list(range(0, pw, tile)) or [0]

    for y in ys:
        for x in xs:
            x0, y0 = max(0, x - tile_pad), max(0, y - tile_pad)
            x1, y1 = min(pw, x + tile + tile_pad), min(ph, y + tile + tile_pad)

            t = torch.from_numpy(arr[y0:y1, x0:x1].transpose(2, 0, 1)[None]).to(device=device, dtype=dtype)
            tile_out = model(t).squeeze(0).permute(1, 2, 0).float().cpu().numpy()

            cx0 = (x - x0) * scale
            cy0 = (y - y0) * scale
            cw = min(tile, pw - x) * scale
            ch = min(tile, ph - y) * scale

            out[y * scale: y * scale + ch,
                x * scale: x * scale + cw] = tile_out[cy0: cy0 + ch, cx0: cx0 + cw]

    out = np.clip(out[:h * scale, :w * scale] * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(out)
