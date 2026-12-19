"""LoRA fine-tune of SANA-600M on the curated LHQ set (M2), on MPS or CUDA.

    uv run --group training python -m training.train_lora --run NAME [--steps 20000]

Data: build/lhq/latents/*.npy (DC-AE latents, image + flip, per aspect bucket; see
training/data/precompute.py), build/lhq/selection.jsonl (tags) and build/lhq/captions.pt
(Gemma embeddings). Images still being encoded are picked up at each epoch.

Recipe:
- LoRA (peft) on attn1/attn2 q, k, v, out and the GLUMBConv 1x1 convs; base frozen in fp32,
  forward in bf16 autocast (the setup measured in training/bench_train_speed.py).
- Flow matching as SANA trains: x_t = (1 - s) x0 + s n, target n - x0, s = logit-normal
  pushed through the shift-3 time shift, timestep = 1000 s.
- One aspect bucket per batch; batch size from a token budget (~4k tokens ≈ 4 images at 1 MP).
- Captions: 10 % empty (keeps classifier-free guidance usable), 45 % the default caption
  "a landscape photograph" (the blind, unconditional mode), 45 % default + mood tags.
- Every --sample-every steps: fixed seeds, default caption, guidance 1 and 2, 1344x768,
  20 Euler steps, saved as one sheet. Checkpoints (adapter + optimizer) every --save-every;
  --resume continues from the latest.

Outputs: build/runs/NAME/{config.json, log.jsonl, samples/step_N.jpg, ckpt/step_N/}
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SANA = "Efficient-Large-Model/Sana_600M_1024px_diffusers"
LHQ = Path("build/lhq")
RUNS = Path("build/runs")
DEFAULT_CAPTION = "a landscape photograph"
TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "conv_inverted", "conv_point"]
SHIFT = 3.0


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


# --- data ---------------------------------------------------------------------------------

def footprint_gb() -> float | None:
    """Process phys_footprint (what Activity Monitor shows; includes swapped/compressed pages)."""
    import ctypes, os, sys
    if sys.platform != "darwin":
        return None
    buf = (ctypes.c_uint64 * 32)()
    if ctypes.CDLL("libproc.dylib").proc_pid_rusage(os.getpid(), 2, buf) != 0:  # RUSAGE_INFO_V2
        return None
    return buf[9] / 2**30  # uuid (2 words), then user, system, idle, intr, pageins, wired, resident, footprint


CAP_LEN = 16  # longest precomputed caption is 13 tokens


class Captions:
    def __init__(self) -> None:
        d = torch.load(LHQ / "captions.pt")
        self.emb: dict[str, torch.Tensor] = d["captions"]
        if "" not in self.emb:
            raise SystemExit('captions.pt has no empty caption: rerun training.data.precompute captions')

    def batch(self, caps: list[str], dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        embs = [self.emb[c] for c in caps]
        # Fixed length: on MPS every new tensor shape compiles and caches new graphs (outside
        # driver_allocated_memory), so varying caption lengths x buckets grew the process to 37 GB.
        n = max(CAP_LEN, max(e.shape[0] for e in embs))
        x = torch.zeros(len(embs), n, embs[0].shape[1], dtype=torch.float32)
        m = torch.zeros(len(embs), n)
        for i, e in enumerate(embs):
            x[i, :e.shape[0]] = e.float()
            m[i, :e.shape[0]] = 1
        return x.to(dev), m.to(dev)


def caption(tags: list[str]) -> str:
    return DEFAULT_CAPTION if not tags else f"{DEFAULT_CAPTION}, {', '.join(tags)}"


class Latents:
    """Per-bucket shuffled batches over the latents encoded so far."""

    def __init__(self, token_budget: int, p_empty: float, p_default: float, seed: int,
                 run_len: int = 16) -> None:
        self.run_len = run_len
        self.tags = {r["idx"]: r["tags"] for r in map(json.loads, (LHQ / "selection.jsonl").open())}
        self.token_budget, self.p_empty, self.p_default = token_budget, p_empty, p_default
        self.rng = random.Random(seed)
        self.epoch = 0

    def scan(self) -> dict[tuple[int, int], list[int]]:
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for r in map(json.loads, (LHQ / "latents" / "index.jsonl").open()):
            if r["idx"] in self.tags and (LHQ / "latents" / f"{r['idx']:07d}.npy").exists():
                buckets[tuple(r["bucket"])].append(r["idx"])
        return buckets

    def batch_size(self, bucket: tuple[int, int]) -> int:
        return max(1, self.token_budget // ((bucket[0] // 32) * (bucket[1] // 32)))

    def __iter__(self):
        while True:
            buckets = self.scan()
            plan = []
            for b, idxs in buckets.items():
                idxs = idxs[:]
                self.rng.shuffle(idxs)
                bs = self.batch_size(b)
                batches = [(b, idxs[i:i + bs]) for i in range(0, len(idxs) - bs + 1, bs)]
                plan += [batches[i:i + self.run_len] for i in range(0, len(batches), self.run_len)]
            # Shuffle runs of same-bucket batches, not single batches: MPS caches buffers per
            # shape, and a new bucket every step grew the process past 34 GB within 50 steps.
            self.rng.shuffle(plan)
            plan = [x for run in plan for x in run]
            n_img = sum(len(v) for v in buckets.values())
            print(f"epoch {self.epoch}: {n_img} images, {len(buckets)} buckets, {len(plan)} batches",
                  flush=True)
            for b, idxs in plan:
                yield b, self.load(idxs)
            self.epoch += 1

    def load(self, idxs: list[int]) -> tuple[torch.Tensor, list[str]]:
        lat, caps = [], []
        for i in idxs:
            z = np.load(LHQ / "latents" / f"{i:07d}.npy", mmap_mode="r")
            lat.append(torch.from_numpy(np.array(z[self.rng.randrange(2)], dtype=np.float32)))
            r = self.rng.random()
            if r < self.p_empty:
                caps.append("")
            elif r < self.p_empty + self.p_default:
                caps.append(DEFAULT_CAPTION)
            else:
                caps.append(caption(self.tags[i]))
        return torch.stack(lat), caps


# --- model --------------------------------------------------------------------------------

def load_model(rank: int, alpha: int, dev: torch.device, checkpointing: bool):
    from diffusers import SanaTransformer2DModel
    from peft import LoraConfig

    model = SanaTransformer2DModel.from_pretrained(SANA, subfolder="transformer",
                                                   torch_dtype=torch.float32)
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian",
                                 target_modules=TARGETS))
    if checkpointing:
        model.enable_gradient_checkpointing()
    return model.to(dev)


def lora_params(model) -> list[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def save(model, opt, step: int, out: Path) -> None:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    d = out / "ckpt" / f"step_{step:06d}"
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().cpu() for k, v in get_peft_model_state_dict(model).items()},
              d / "adapter.safetensors")
    torch.save({"opt": opt.state_dict(), "step": step}, d / "state.pt")


def latest_ckpt(out: Path) -> Path | None:
    cks = sorted((out / "ckpt").glob("step_*"))
    return cks[-1] if cks else None


def load_ckpt(model, opt, d: Path) -> int:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(d / "adapter.safetensors"))
    st = torch.load(d / "state.pt", map_location="cpu")
    opt.load_state_dict(st["opt"])
    return int(st["step"])


# --- sampling -----------------------------------------------------------------------------

@torch.no_grad()
def sample_sheet(model, vae, caps: Captions, dev: torch.device, path: Path,
                 seeds: list[int], cfgs: list[float], size=(1344, 768), steps: int = 20) -> None:
    from diffusers import FlowMatchEulerDiscreteScheduler
    from PIL import Image

    w, h = size
    was_training = model.training
    model.eval()
    sched = FlowMatchEulerDiscreteScheduler(shift=SHIFT)
    cond, cmask = caps.batch([DEFAULT_CAPTION, ""], dev)
    tiles = []
    for cfg in cfgs:
        for s in seeds:
            g = torch.Generator("cpu").manual_seed(s)
            x = torch.randn(1, 32, h // 32, w // 32, generator=g).to(dev)
            sched.set_timesteps(steps, device=dev)
            for t in sched.timesteps:
                with torch.autocast(dev.type, dtype=torch.bfloat16):
                    if cfg == 1.0:
                        v = model(x, encoder_hidden_states=cond[:1], encoder_attention_mask=cmask[:1],
                                  timestep=t.expand(1), return_dict=False)[0]
                    else:
                        vv = model(x.expand(2, -1, -1, -1), encoder_hidden_states=cond,
                                   encoder_attention_mask=cmask, timestep=t.expand(2),
                                   return_dict=False)[0]
                        v = vv[1:] + cfg * (vv[:1] - vv[1:])
                x = sched.step(v.float(), t, x).prev_sample
            img = vae.decode(x / vae.config.scaling_factor).sample[0].clamp(-1, 1)
            arr = ((img.permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).round().astype("uint8")
            tiles.append(Image.fromarray(arr).resize((w // 3, h // 3), Image.LANCZOS))
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (tw * len(seeds), th * len(cfgs)))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % len(seeds)) * tw, (k // len(seeds)) * th))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=88)
    if was_training:
        model.train()


# --- train --------------------------------------------------------------------------------

def sample_sigmas(n: int, dev: torch.device) -> torch.Tensor:
    u = torch.sigmoid(torch.randn(n, device=dev))
    return SHIFT * u / (1 + (SHIFT - 1) * u)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--token-budget", type=int, default=4096)
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--p-empty", type=float, default=0.1)
    ap.add_argument("--p-default", type=float, default=0.45)
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--empty-cache-every", type=int, default=50,
                    help="MPS: free cached buffers; one shape per bucket otherwise piles up")
    ap.add_argument("--max-footprint-gb", type=float, default=26.0,
                    help="save and stop instead of swapping (36 GB Mac)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    dev = device()
    out = RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    torch.manual_seed(a.seed)

    from diffusers import AutoencoderDC
    model = load_model(a.rank, a.alpha, dev, a.checkpointing)
    model.train()
    params = lora_params(model)
    print(f"LoRA params: {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    vae = AutoencoderDC.from_pretrained(SANA, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    caps = Captions()
    seeds, cfgs = [0, 1, 2, 3, 4, 5], [1.0, 2.0]

    step = 0
    if a.resume and (ck := latest_ckpt(out)):
        step = load_ckpt(model, opt, ck)
        for _ in range(step):
            sched.step()
        print(f"resumed from {ck} at step {step}", flush=True)
    if step == 0:
        sample_sheet(model, vae, caps, dev, out / "samples" / "step_000000.jpg", seeds, cfgs)

    ds = Latents(a.token_budget, a.p_empty, a.p_default, a.seed + step)
    data = iter(ds)
    log = (out / "log.jsonl").open("a")
    t0, seen, losses = time.perf_counter(), 0, []
    prev_bucket = None
    while step < a.steps:
        bucket, (x0, cap_list) = next(data)
        if dev.type == "mps" and bucket != prev_bucket:
            torch.mps.empty_cache()  # free the previous bucket's buffers before this shape allocates
        prev_bucket = bucket
        x0 = x0.to(dev)
        enc, mask = caps.batch(cap_list, dev)
        n = x0.shape[0]
        noise = torch.randn_like(x0)
        s = sample_sigmas(n, dev)
        xt = (1 - s[:, None, None, None]) * x0 + s[:, None, None, None] * noise
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            v = model(xt, encoder_hidden_states=enc, encoder_attention_mask=mask,
                      timestep=s * 1000, return_dict=False)[0]
        loss = F.mse_loss(v.float(), noise - x0)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        seen += n
        losses.append(loss.item())
        if not math.isfinite(losses[-1]):
            raise SystemExit(f"non-finite loss at step {step}")
        if dev.type == "mps" and step % a.empty_cache_every == 0:
            torch.mps.empty_cache()
        if step % 10 == 0 and (fp := footprint_gb()) and fp > a.max_footprint_gb:
            save(model, opt, step, out)
            raise SystemExit(f"step {step}: process footprint {fp:.1f} GB > {a.max_footprint_gb} GB: saved and stopped")
        if step % a.log_every == 0:
            sync(dev)
            dt = time.perf_counter() - t0
            rec = {"step": step, "loss": float(np.mean(losses)), "grad_norm": float(gn),
                   "lr": sched.get_last_lr()[0], "img_per_s": seen / dt, "epoch": ds.epoch,
                   "mem_gb": torch.mps.driver_allocated_memory() / 2**30 if dev.type == "mps" else None,
                   "footprint_gb": footprint_gb()}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                  flush=True)
            t0, seen, losses = time.perf_counter(), 0, []
        if step % a.save_every == 0 or step == a.steps:
            save(model, opt, step, out)
        if step % a.sample_every == 0 or step == a.steps:
            sample_sheet(model, vae, caps, dev, out / "samples" / f"step_{step:06d}.jpg", seeds, cfgs)
            t0, seen, losses = time.perf_counter(), 0, []
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
