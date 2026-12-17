"""Export reference data from the Python pipeline for MirageKit's Swift tests.

    uv run --group convert python -m tools.export_fixtures

Small fixtures (committed): macos/MirageKit/Tests/MirageKitTests/Fixtures/reference.json
    canvas sizes, cover crops, scheduler timesteps/sigmas and a scheduler trajectory
    driven by fixed fake model outputs.
Large fixtures (gitignored): build/fixtures/
    noise_448x256.f32        initial noise (float32, CHW)
    torch_448x256.rgb        PyTorch fp32 (CPU) 20-step result for that noise
    torch_up_1792x1024.rgb   PyTorch ESRGAN 4× of torch_448x256
    cover_1280x720.rgb       PIL cover_resize of torch_up to 1280×720
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mirage._upscaler import load_esrgan, upscale
from mirage.pipeline import canvas_size, cover_resize

MODEL_ID = "crab27/ddpm-landscape"
SMALL = Path("macos/MirageKit/Tests/MirageKitTests/Fixtures/reference.json")
LARGE = Path("build/fixtures")


def small_fixtures(scheduler_cls, config) -> dict:
    targets = [(3840, 2160), (2560, 1600), (3456, 2234), (2880, 1864), (5120, 2880), (1920, 1200),
               (3440, 1440), (5120, 1440), (6016, 3384), (2048, 1536), (1080, 1920), (1440, 2560),
               (1000, 1000), (7680, 2160), (1366, 768)]
    canvas = [{"w": w, "h": h, "cw": canvas_size(w, h)[0], "ch": canvas_size(w, h)[1]} for w, h in targets]

    covers = []
    for (sw, sh), (tw, th) in [((1792, 1024), (3840, 2160)), ((7168, 4096), (3840, 2160)),
                               ((6656, 4096), (3456, 2234)), ((1024, 1792), (1080, 1920)),
                               ((1024, 1024), (2560, 1600))]:
        src = Image.new("RGB", (sw, sh))
        # Re-derive the crop box cover_resize uses.
        scale = max(tw / sw, th / sh)
        cw, ch = round(tw / scale), round(th / scale)
        covers.append({"sw": sw, "sh": sh, "tw": tw, "th": th,
                       "x": (sw - cw) // 2, "y": (sh - ch) // 2, "cw": cw, "ch": ch})
        assert cover_resize(src, tw, th).size == (tw, th)

    sched_tables = {}
    for steps in (10, 20, 30):
        s = scheduler_cls.from_config(config)
        s.set_timesteps(steps)
        sched_tables[str(steps)] = {"timesteps": s.timesteps.tolist(), "sigmas": s.sigmas.tolist()}

    # Trajectory with fake model outputs: exercises first-order, second-order and final steps.
    rng = np.random.default_rng(0)
    steps = 20
    sample0 = rng.standard_normal(48).astype(np.float32)
    eps = rng.standard_normal((steps, 48)).astype(np.float32)
    s = scheduler_cls.from_config(config)
    s.set_timesteps(steps)
    x = torch.from_numpy(sample0.reshape(1, 3, 4, 4))
    after = []
    for i, t in enumerate(s.timesteps):
        x = s.step(torch.from_numpy(eps[i].reshape(1, 3, 4, 4)), t, x).prev_sample
        after.append(x.flatten().tolist())

    return {"canvas": canvas, "cover": covers, "scheduler": sched_tables,
            "trajectory": {"steps": steps, "sample0": sample0.tolist(), "eps": eps.tolist(),
                           "after_each_step": after}}


def main() -> None:
    from diffusers import DDPMPipeline, DPMSolverMultistepScheduler

    pipe = DDPMPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    config = pipe.scheduler.config

    SMALL.parent.mkdir(parents=True, exist_ok=True)
    SMALL.write_text(json.dumps(small_fixtures(DPMSolverMultistepScheduler, config)))
    print(f"wrote {SMALL}")

    LARGE.mkdir(parents=True, exist_ok=True)
    h, w = 256, 448
    noise = torch.randn((1, 3, h, w), generator=torch.Generator().manual_seed(0))
    noise.numpy().astype("<f4").tofile(LARGE / f"noise_{w}x{h}.f32")

    sched = DPMSolverMultistepScheduler.from_config(config)
    sched.set_timesteps(20)
    x = noise.clone()
    with torch.no_grad():
        for t in sched.timesteps:
            x = sched.step(pipe.unet(x, t).sample, t, x).prev_sample
    img = ((x[0] / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    img.tofile(LARGE / f"torch_{w}x{h}.rgb")

    up = upscale(Image.fromarray(img), load_esrgan(torch.device("cpu")), torch.device("cpu"))
    np.asarray(up).tofile(LARGE / f"torch_up_{up.width}x{up.height}.rgb")
    np.asarray(cover_resize(up, 1280, 720)).tofile(LARGE / "cover_1280x720.rgb")
    print(f"wrote {LARGE}/")


if __name__ == "__main__":
    main()
