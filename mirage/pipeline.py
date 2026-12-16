from __future__ import annotations

import datetime
from pathlib import Path

import torch
from PIL import Image

from ._device import best_device, inference_dtype
from ._upscaler import load_esrgan, upscale

_MODEL_ID = "crab27/ddpm-landscape"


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
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()

    esrgan = load_esrgan(device) if upscale_4x else None

    paths: list[Path] = []
    for i in range(count):
        generator = torch.Generator().manual_seed(seed + i) if seed is not None else None
        img: Image.Image = pipe(num_inference_steps=steps, generator=generator).images[0]

        if esrgan is not None:
            img = upscale(img, esrgan, device)

        if (width, height) != img.size:
            img = img.resize((width, height), Image.LANCZOS)

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{i + 1:03d}" if count > 1 else ""
        path = output_dir / f"landscape_{ts}{suffix}.png"
        img.save(path)
        paths.append(path)

    return paths
