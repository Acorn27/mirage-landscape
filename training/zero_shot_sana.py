"""Zero-shot landscapes from base SANA-600M (the M0 baseline), on MPS/CUDA.

    uv run python training/zero_shot_sana.py -o OUT [--sizes 1344x768,1024x576] [--steps 20]

Writes one PNG per prompt × size plus timings. Prompts mirror the planned mood
vocabulary (templated captions), so the baseline matches how the app will prompt.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

MODEL = "Efficient-Large-Model/Sana_600M_1024px_diffusers"

PROMPTS = [
    "a landscape photograph",
    "a photograph of a misty alpine lake at sunrise, autumn",
    "a photograph of snowy mountain peaks under a clear blue sky, winter",
    "a photograph of a rocky coastline with crashing waves at sunset",
    "a photograph of rolling green hills and a winding river, summer, golden hour",
    "a photograph of a vast desert with sand dunes at dusk",
    "a photograph of a dense pine forest in fog, morning",
    "a photograph of a starry night sky over a mountain valley",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--sizes", default="1344x768,1024x576")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from diffusers import FlowMatchEulerDiscreteScheduler, SanaPipeline

    dev = "mps" if torch.backends.mps.is_available() else "cuda"
    pipe = SanaPipeline.from_pretrained(MODEL, variant=None, torch_dtype=torch.bfloat16)
    # The repo's DPM-Solver config gives blown-out, posterised images with diffusers 0.37;
    # plain flow-matching Euler (shift 3, as SANA trains) is clean. See docs/model-plan.md.
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    pipe.vae.to(torch.float32)          # DC-AE decode in fp32 (bf16 can band)
    pipe.to(dev)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    timings = []
    for size in args.sizes.split(","):
        w, h = (int(v) for v in size.split("x"))
        for i, prompt in enumerate(PROMPTS):
            g = torch.Generator("cpu").manual_seed(args.seed + i)
            t0 = time.perf_counter()
            img = pipe(prompt, width=w, height=h, num_inference_steps=args.steps,
                       guidance_scale=args.cfg, generator=g,
                       use_resolution_binning=False).images[0]
            dt = time.perf_counter() - t0
            img.save(out / f"{w}x{h}_{i:02d}.png")
            timings.append({"size": size, "prompt": prompt, "seconds": round(dt, 2)})
            print(f"{size} [{i}] {dt:5.1f}s  {prompt}", flush=True)
    (out / "timings.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
