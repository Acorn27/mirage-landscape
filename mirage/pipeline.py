from __future__ import annotations

import datetime
from pathlib import Path

import torch
from PIL import Image

from ._device import best_device, inference_dtype
from ._upscaler import load_esrgan, upscale

_MODEL_ID = "crab27/ddpm-landscape"
_BASE = 256        # short side of the diffusion canvas (the model's training size)
_MULTIPLE = 32     # UNet has 5 downsampling stages → dims must be multiples of 32
_MAX_RATIO = 3.0   # beyond this the unconditional model loses global coherence


def canvas_size(width: int, height: int) -> tuple[int, int]:
    """Diffusion canvas (w, h) matching the target aspect ratio, short side = 256.

    The UNet is fully convolutional, so it samples coherently on non-square
    canvases. Sampling at the target's aspect avoids stretching or heavy cropping.
    """
    ratio = min(max(width, height) / min(width, height), _MAX_RATIO)
    long = int(round(_BASE * ratio / _MULTIPLE)) * _MULTIPLE
    return (long, _BASE) if width >= height else (_BASE, long)


def cover_resize(img: Image.Image, width: int, height: int) -> Image.Image:
    """Centre-crop to the target aspect ratio, then Lanczos-resize to (width, height)."""
    src_w, src_h = img.size
    scale = max(width / src_w, height / src_h)
    crop_w, crop_h = round(width / scale), round(height / scale)
    left, top = (src_w - crop_w) // 2, (src_h - crop_h) // 2
    img = img.crop((left, top, left + crop_w, top + crop_h))
    if img.size != (width, height):
        img = img.resize((width, height), Image.LANCZOS)
    return img


@torch.no_grad()
def _sample(unet, scheduler, size: tuple[int, int], steps: int,
            generator: torch.Generator | None, device: torch.device) -> Image.Image:
    w, h = size
    x = torch.randn((1, unet.config.in_channels, h, w), generator=generator)
    x = x.to(device=device, dtype=unet.dtype)
    scheduler.set_timesteps(steps)
    for t in scheduler.timesteps:
        x = scheduler.step(unet(x, t).sample, t, x).prev_sample
    arr = (x / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
    return Image.fromarray((arr * 255).round().astype("uint8"))


def generate(
    output_dir: str | Path = ".",
    count: int = 1,
    steps: int = 20,
    upscale_4x: bool = True,
    width: int = 3840,
    height: int = 2160,
    seed: int | None = None,
    device: torch.device | None = None,
) -> list[Path]:
    from diffusers import DDPMPipeline, DPMSolverMultistepScheduler

    if device is None:
        device = best_device()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = DDPMPipeline.from_pretrained(_MODEL_ID, torch_dtype=inference_dtype(device)).to(device)
    unet = pipe.unet
    scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    esrgan = load_esrgan(device) if upscale_4x else None
    canvas = canvas_size(width, height)

    paths: list[Path] = []
    for i in range(count):
        generator = torch.Generator().manual_seed(seed + i) if seed is not None else None
        img = _sample(unet, scheduler, canvas, steps, generator, device)

        if esrgan is not None:
            img = upscale(img, esrgan, device)
            # A second 4× pass beats a large Lanczos enlargement for 4K/5K targets.
            if img.width < width or img.height < height:
                img = upscale(img, esrgan, device)
            img = cover_resize(img, width, height)

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{i + 1:03d}" if count > 1 else ""
        path = output_dir / f"landscape_{ts}{suffix}.png"
        img.save(path)
        paths.append(path)

    return paths
