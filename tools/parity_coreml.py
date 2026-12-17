"""Check Core ML models against the PyTorch reference, and benchmark compute units.

    uv run --group convert python -m tools.parity_coreml [-m build/coreml] [--bench]

Parity: identical initial noise → full DPM-Solver++ trajectory with the PyTorch UNet
(fp32, CPU) vs the Core ML UNet; PSNR of the final 8-bit images must exceed 35 dB.
ESRGAN: Core ML fixed-tile upscale vs PyTorch upscale of the same image.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from mirage._upscaler import load_esrgan, upscale
from tools.coreml_common import TILE, tiled_upscale

MODEL_ID = "crab27/ddpm-landscape"
THRESHOLD_DB = 35.0
UNITS = {"ALL": ct.ComputeUnit.ALL, "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
         "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU, "CPU_ONLY": ct.ComputeUnit.CPU_ONLY}


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def to_u8(x: np.ndarray) -> np.ndarray:
    """[1,3,H,W] in [-1,1] → HxWx3 uint8."""
    return ((np.clip(x[0] / 2 + 0.5, 0, 1).transpose(1, 2, 0)) * 255).round().astype(np.uint8)


def run_trajectory(predict, scheduler, noise: torch.Tensor, steps: int) -> np.ndarray:
    x = noise.clone()
    scheduler.set_timesteps(steps)
    for t in scheduler.timesteps:
        eps = predict(x, t)
        x = scheduler.step(eps, t, x).prev_sample
    return x.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--models", default="build/coreml")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--bench", action="store_true", help="benchmark compute units")
    ap.add_argument("--save", default=None, help="dir to save comparison PNGs")
    args = ap.parse_args()

    from diffusers import DDPMPipeline, DPMSolverMultistepScheduler
    from PIL import Image

    models = Path(args.models)
    pipe = DDPMPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    unet = pipe.unet.eval()
    sched = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    ml_unet = ct.models.MLModel(str(models / "MirageUNet.mlpackage"), compute_units=ct.ComputeUnit.ALL)
    ml_esr = ct.models.MLModel(str(models / "MirageESRGAN.mlpackage"), compute_units=ct.ComputeUnit.ALL)

    @torch.no_grad()
    def torch_predict(x, t):
        return unet(x, t).sample

    def ml_predict(x, t):
        out = ml_unet.predict({"sample": x.numpy().astype(np.float32),
                               "timestep": np.array([float(t)], dtype=np.float32)})
        return torch.from_numpy(out["noise_pred"]).float()

    failures = 0
    print(f"UNet parity ({args.steps} steps, threshold {THRESHOLD_DB} dB):")
    ref_image = None
    for h, w in [(256, 448), (256, 416), (448, 256), (256, 256)]:
        for seed in (0, 1, 2):
            noise = torch.randn((1, 3, h, w), generator=torch.Generator().manual_seed(seed))
            a = to_u8(run_trajectory(torch_predict, sched, noise, args.steps))
            b = to_u8(run_trajectory(ml_predict, sched, noise, args.steps))
            db = psnr(a, b)
            ok = db >= THRESHOLD_DB
            failures += not ok
            print(f"  {w}x{h} seed {seed}: {db:6.2f} dB {'ok' if ok else 'FAIL'}")
            if args.save:
                Path(args.save).mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.concatenate([a, b], axis=1)).save(
                    f"{args.save}/unet_{w}x{h}_s{seed}.png")
            if ref_image is None:
                ref_image = a

    print("ESRGAN parity:")
    esr = load_esrgan(torch.device("cpu"))
    src = ref_image.astype(np.float32) / 255.0
    torch_up = np.array(upscale(Image.fromarray(ref_image), esr, torch.device("cpu")))
    ml_up = (tiled_upscale(src, lambda t: ml_esr.predict({"image": t})["upscaled"]) * 255).round().astype(np.uint8)
    db = psnr(torch_up, ml_up)
    ok = db >= THRESHOLD_DB
    failures += not ok
    print(f"  {ref_image.shape[1]}x{ref_image.shape[0]} → {ml_up.shape[1]}x{ml_up.shape[0]}: "
          f"{db:6.2f} dB {'ok' if ok else 'FAIL'}")

    if args.bench:
        print("Benchmark (median of 10, after warm-up):")
        x = {"sample": np.random.randn(1, 3, 256, 448).astype(np.float32),
             "timestep": np.array([500.0], dtype=np.float32)}
        tile = {"image": np.random.rand(1, 3, TILE, TILE).astype(np.float32)}
        for name, unit in UNITS.items():
            row = []
            for pkg, inp in (("MirageUNet", x), ("MirageESRGAN", tile)):
                t0 = time.perf_counter()
                m = ct.models.MLModel(str(models / f"{pkg}.mlpackage"), compute_units=unit)
                load = time.perf_counter() - t0
                m.predict(inp)
                ts = []
                for _ in range(10):
                    t0 = time.perf_counter(); m.predict(inp); ts.append(time.perf_counter() - t0)
                row.append(f"{pkg[6:]} {np.median(ts) * 1000:7.1f} ms (load {load:4.1f}s)")
            print(f"  {name:12s} " + "   ".join(row))

    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
