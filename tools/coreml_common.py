"""Shared definitions for the Core ML conversion and parity tools.

These constants are the contract between the Python reference pipeline and the
Swift app (MirageKit): canvas shapes the UNet accepts, and the fixed ESRGAN tile.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from mirage.pipeline import canvas_size

# Aspect ratios we enumerate for the UNet (landscape; portrait is the transpose).
ASPECTS = {"16:9": (16, 9), "16:10": (16, 10), "3:2": (3, 2), "4:3": (4, 3),
           "21:9": (21, 9), "32:9": (32, 9), "1:1": (1, 1)}


def unet_shapes() -> list[tuple[int, int]]:
    """(h, w) canvases the Core ML UNet accepts, landscape and portrait."""
    shapes: set[tuple[int, int]] = set()
    for aw, ah in ASPECTS.values():
        w, h = canvas_size(aw * 240, ah * 240)
        shapes.add((h, w))
        shapes.add((w, h))
    return sorted(shapes)


# ESRGAN runs on fixed-size tiles so Core ML can use the Neural Engine.
# Each tile = TILE_CORE pixels of content + TILE_PAD context on every side.
TILE_CORE = 224
TILE_PAD = 16
TILE = TILE_CORE + 2 * TILE_PAD   # 256 → 1024 output
SCALE = 4


class UNetWrapper(nn.Module):
    """(sample[1,3,H,W], timestep[1]) → predicted noise. Plain tensors for tracing."""

    def __init__(self, unet: nn.Module) -> None:
        super().__init__()
        self.unet = unet

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return self.unet(sample, timestep, return_dict=False)[0]


def tiled_upscale(arr: np.ndarray, run_tile) -> np.ndarray:
    """Reference fixed-tile 4× upscale; MirageKit mirrors this exactly.

    arr: float32 HxWx3 in [0, 1]. run_tile: (1,3,TILE,TILE) array → (1,3,TILE*4,TILE*4).
    The image is reflect-padded by TILE_PAD and up to a multiple of TILE_CORE, so
    every tile has full context and the same shape.
    """
    h, w = arr.shape[:2]
    ph = -h % TILE_CORE
    pw = -w % TILE_CORE
    padded = np.pad(arr, ((TILE_PAD, TILE_PAD + ph), (TILE_PAD, TILE_PAD + pw), (0, 0)),
                    mode="reflect")
    out = np.zeros(((h + ph) * SCALE, (w + pw) * SCALE, 3), dtype=np.float32)
    for y in range(0, h + ph, TILE_CORE):
        for x in range(0, w + pw, TILE_CORE):
            tile = padded[y:y + TILE, x:x + TILE].transpose(2, 0, 1)[None]
            res = run_tile(np.ascontiguousarray(tile))[0].transpose(1, 2, 0)
            p = TILE_PAD * SCALE
            c = TILE_CORE * SCALE
            out[y * SCALE:y * SCALE + c, x * SCALE:x * SCALE + c] = res[p:p + c, p:p + c]
    return np.clip(out[:h * SCALE, :w * SCALE], 0, 1)
