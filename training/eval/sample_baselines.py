"""Generate many samples from the two M0 baselines, for FID/KID and the other metrics.

    uv run --group training python -m training.eval.sample_baselines ddpm -o OUT -n 2000
    uv run --group training python -m training.eval.sample_baselines sana -o OUT -n 2000

ddpm: the current model (crab27/ddpm-landscape), DPM-Solver++ 20 steps, on its native
      16:9 canvas (448x256), no upscaling.
sana: base SANA-600M, blind caption "a landscape photograph", guidance 2.0 (the best
      setting in M0), flow-matching Euler 20 steps (shift 3), 1024x576.
      --lora build/runs/RUN/ckpt/step_N loads a train_lora checkpoint (rank and alpha from the
      run's config.json); use --cfg 1 for the blind, guidance-free target.

Seeds run 0..n-1 and existing files are skipped, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

SANA_MODEL = "Efficient-Large-Model/Sana_600M_1024px_diffusers"
BLIND_CAPTION = "a landscape photograph"


def _todo(out: Path, n: int) -> list[int]:
    return [i for i in range(n) if not (out / f"{i:05d}.png").exists()]


def run_ddpm(out: Path, n: int, steps: int) -> None:
    from diffusers import DDPMPipeline, DPMSolverMultistepScheduler

    from mirage._device import best_device, inference_dtype
    from mirage.pipeline import _MODEL_ID, _sample, canvas_size

    dev = best_device()
    pipe = DDPMPipeline.from_pretrained(_MODEL_ID, torch_dtype=inference_dtype(dev)).to(dev)
    sched = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    canvas = canvas_size(1024, 576)
    todo = _todo(out, n)
    t0 = time.perf_counter()
    for k, i in enumerate(todo):
        img = _sample(pipe.unet, sched, canvas, steps, torch.Generator().manual_seed(i), dev)
        img.save(out / f"{i:05d}.png")
        if k % 50 == 0:
            print(f"ddpm {k + 1}/{len(todo)}  {(time.perf_counter() - t0) / (k + 1):.2f}s/img", flush=True)


def load_lora(transformer, ckpt: Path) -> None:
    import json

    from peft import LoraConfig, set_peft_model_state_dict
    from safetensors.torch import load_file

    from training.train_lora import TARGETS
    cfg = json.loads((ckpt.parent.parent / "config.json").read_text())
    transformer.add_adapter(LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], target_modules=TARGETS))
    res = set_peft_model_state_dict(transformer, load_file(ckpt / "adapter.safetensors"))
    if getattr(res, "unexpected_keys", None):
        raise SystemExit(f"unexpected LoRA keys: {res.unexpected_keys[:5]}")
    print(f"loaded LoRA {ckpt} (r={cfg['rank']}, alpha={cfg['alpha']})", flush=True)


def run_sana(out: Path, n: int, steps: int, cfg: float, batch: int, size: str,
             lora: Path | None = None) -> None:
    from diffusers import FlowMatchEulerDiscreteScheduler, SanaPipeline

    w, h = (int(v) for v in size.split("x"))
    dev = "mps" if torch.backends.mps.is_available() else "cuda"
    pipe = SanaPipeline.from_pretrained(SANA_MODEL, torch_dtype=torch.bfloat16)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    if lora:
        load_lora(pipe.transformer, lora)
        pipe.transformer.to(torch.bfloat16)
    pipe.vae.to(torch.float32)
    pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    todo = _todo(out, n)
    t0 = time.perf_counter()
    for k in range(0, len(todo), batch):
        seeds = todo[k:k + batch]
        gens = [torch.Generator("cpu").manual_seed(s) for s in seeds]
        imgs = pipe([BLIND_CAPTION] * len(seeds), width=w, height=h, num_inference_steps=steps,
                    guidance_scale=cfg, generator=gens, use_resolution_binning=False).images
        for s, img in zip(seeds, imgs):
            img.save(out / f"{s:05d}.png")
        done = k + len(seeds)
        if (k // batch) % 10 == 0:
            print(f"sana {done}/{len(todo)}  {(time.perf_counter() - t0) / done:.2f}s/img", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["ddpm", "sana"])
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("-n", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--size", default="1024x576")
    ap.add_argument("--lora", type=Path, help="train_lora checkpoint dir (sana only)")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.model == "ddpm":
        run_ddpm(out, args.n, args.steps)
    else:
        run_sana(out, args.n, args.steps, args.cfg, args.batch, args.size, args.lora)
    print("SAMPLES_DONE", flush=True)


if __name__ == "__main__":
    main()
