"""Measure SANA-600M training-step speed and memory on this machine (MPS / CUDA).

    uv run python training/bench_train_speed.py [--steps 10] [--modes lora,full]

Uses random latents and caption embeddings, so no dataset, autoencoder or text
encoder is needed. Each configuration runs a real forward + backward (+ optimizer
step for full fine-tuning) with the flow-matching loss SANA trains with.

"lora" approximates LoRA cost: base weights frozen, so backward computes activation
gradients only (the tiny adapter matmuls are ignored).
"""
from __future__ import annotations

import argparse
import gc
import time

import torch
import torch.nn.functional as F

MODEL = "Efficient-Large-Model/Sana_600M_1024px_diffusers"
CAPTION_TOKENS = 300          # SANA's max caption length (conservative; moods are shorter)
CAPTION_DIM = 2304            # Gemma-2-2B hidden size


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def mem_gb(dev: torch.device) -> float:
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return float("nan")


def run(mode: str, w: int, h: int, batch: int, steps: int, dev: torch.device,
        checkpointing: bool) -> dict:
    from diffusers import SanaTransformer2DModel

    model = SanaTransformer2DModel.from_pretrained(MODEL, subfolder="transformer",
                                                   torch_dtype=torch.float32).to(dev)
    if checkpointing:
        model.enable_gradient_checkpointing()
    model.train()

    opt = None
    if mode == "full":
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    else:
        model.requires_grad_(False)

    lat = (batch, 32, h // 32, w // 32)
    tokens = (h // 32) * (w // 32)

    def step():
        x0 = torch.randn(lat, device=dev)
        noise = torch.randn(lat, device=dev)
        t = torch.rand(batch, device=dev)
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * noise
        if mode == "lora":
            xt.requires_grad_(True)  # force a backward pass through the frozen network
        cap = torch.randn(batch, CAPTION_TOKENS, CAPTION_DIM, device=dev)
        mask = torch.ones(batch, CAPTION_TOKENS, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            v = model(xt, encoder_hidden_states=cap, encoder_attention_mask=mask,
                      timestep=t * 1000, return_dict=False)[0]
        loss = F.mse_loss(v.float(), noise - x0)
        loss.backward()
        if opt is not None:
            opt.step()
            opt.zero_grad(set_to_none=True)

    for _ in range(2):  # warm-up (kernel compilation)
        step()
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    sync(dev)
    dt = (time.perf_counter() - t0) / steps

    params = sum(p.numel() for p in model.parameters())
    # ~2 FLOPs per param per token forward; backward ×2 (full) or ×1 (activations only).
    mult = 6 if mode == "full" else 4
    tflops = mult * params * tokens * batch / dt / 1e12
    out = {"mode": mode, "size": f"{w}x{h}", "tokens": tokens, "batch": batch,
           "s_per_step": dt, "img_per_s": batch / dt, "eff_tflops": tflops, "mem_gb": mem_gb(dev)}

    del model, opt
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--modes", default="lora,full")
    ap.add_argument("--configs", default="512x288:8,512x512:8,1024x576:4,1024x1024:2",
                    help="comma list of WxH:batch")
    ap.add_argument("--no-checkpointing", action="store_true")
    args = ap.parse_args()

    dev = device()
    print(f"device {dev}, torch {torch.__version__}, gradient checkpointing "
          f"{'off' if args.no_checkpointing else 'on'}")
    print(f"{'mode':5} {'size':>10} {'tok':>5} {'bs':>3} {'s/step':>7} {'img/s':>7} {'TFLOP/s':>8} {'mem GB':>7}")
    for mode in args.modes.split(","):
        for cfg in args.configs.split(","):
            size, bs = cfg.split(":")
            w, h = (int(v) for v in size.split("x"))
            try:
                r = run(mode, w, h, int(bs), args.steps, dev, not args.no_checkpointing)
                print(f"{r['mode']:5} {r['size']:>10} {r['tokens']:>5} {r['batch']:>3} "
                      f"{r['s_per_step']:7.2f} {r['img_per_s']:7.2f} {r['eff_tflops']:8.1f} {r['mem_gb']:7.1f}",
                      flush=True)
            except RuntimeError as e:
                print(f"{mode:5} {size:>10} bs {bs}: FAILED ({str(e).splitlines()[0][:80]})", flush=True)
                gc.collect()
                if dev.type == "mps":
                    torch.mps.empty_cache()


if __name__ == "__main__":
    main()
