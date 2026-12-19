"""Precompute training features for the curated set (build/lhq/selection.jsonl).

    uv run --group training python -m training.data.precompute latents [--limit N]
    uv run --group training python -m training.data.precompute captions

latents   Each image is assigned SANA's nearest ~1 MP aspect bucket (ASPECT_RATIO_1024_BIN),
          cover-resized and centre-cropped to it, and encoded with the DC-AE encoder (fp32),
          together with its horizontal flip. Saved as build/lhq/latents/NNNNNNN.npy,
          fp16 [2, 32, H/32, W/32], already multiplied by the VAE scaling factor.
          Resumable; latents/index.jsonl records idx and bucket.
captions  The default caption plus one per unique tag combination in the selection, encoded
          exactly as SanaPipeline does at inference (Gemma-2-2B, complex human instruction,
          300 tokens). Saved trimmed to their real length in build/lhq/captions.pt.
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("build/lhq")
SANA = "Efficient-Large-Model/Sana_600M_1024px_diffusers"
DEFAULT_CAPTION = "a landscape photograph"
TAG_ORDER = ["time", "biome", "weather", "season"]


def caption(tags: list[str]) -> str:
    return DEFAULT_CAPTION if not tags else f"{DEFAULT_CAPTION}, {', '.join(tags)}"


def bucket(w: int, h: int) -> tuple[int, int]:
    from diffusers.pipelines.pixart_alpha.pipeline_pixart_alpha import ASPECT_RATIO_1024_BIN
    r = h / w
    key = min(ASPECT_RATIO_1024_BIN, key=lambda k: abs(float(k) - r))
    bh, bw = ASPECT_RATIO_1024_BIN[key]
    return int(bw), int(bh)


def cover(img: Image.Image, w: int, h: int) -> Image.Image:
    s = max(w / img.width, h / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    l, t = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((l, t, l + w, t + h))


def selection() -> list[dict]:
    return [json.loads(line) for line in (ROOT / "selection.jsonl").open()]


@torch.no_grad()
def latents(limit: int | None) -> None:
    from diffusers import AutoencoderDC
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    vae = AutoencoderDC.from_pretrained(SANA, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    sf = vae.config.scaling_factor
    out = ROOT / "latents"
    out.mkdir(exist_ok=True)
    rows = selection()[:limit]
    todo = [r for r in rows if not (out / f"{r['idx']:07d}.npy").exists()]
    print(f"{len(rows) - len(todo)} done, {len(todo)} to encode", flush=True)
    # One bucket at a time, emptying the MPS cache between buckets: the caching allocator keeps
    # buffers for every shape it has seen, and across ~30 buckets it grew to 38 GB and swapped.
    todo.sort(key=lambda r: bucket(*r["size"]))
    t0, last = time.perf_counter(), None
    with (out / "index.jsonl").open("a") as index:
        for k, r in enumerate(todo):
            img = Image.open(ROOT / "images" / f"{r['idx']:07d}.jpg").convert("RGB")
            w, h = bucket(*img.size)
            if (w, h) != last and dev.type == "mps":
                torch.mps.empty_cache()
                last = (w, h)
            x = torch.from_numpy(np.array(cover(img, w, h))).permute(2, 0, 1).float() / 127.5 - 1
            x = torch.stack([x, x.flip(-1)]).to(dev)
            z = (vae.encode(x).latent * sf).half().cpu().numpy()
            np.save(out / f"{r['idx']:07d}.npy", z)
            index.write(json.dumps({"idx": r["idx"], "bucket": [w, h]}) + "\n")
            index.flush()  # an interrupted run must not lose index lines for saved latents
            if k % 200 == 0:
                print(f"latents {k + 1}/{len(todo)}  {(time.perf_counter() - t0) / (k + 1):.2f}s/img",
                      flush=True)


@torch.no_grad()
def captions() -> None:
    from diffusers import SanaPipeline
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pipe = SanaPipeline.from_pretrained(SANA, transformer=None, vae=None, torch_dtype=torch.bfloat16).to(dev)
    chi = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
    caps = sorted({caption(r["tags"]) for r in selection()} | {DEFAULT_CAPTION, ""})  # "" = CFG uncond
    print(f"{len(caps)} unique captions", flush=True)
    store = {}
    for k in range(0, len(caps), 16):
        part = caps[k:k + 16]
        emb, mask, *_ = pipe.encode_prompt(part, do_classifier_free_guidance=False, device=dev,
                                       complex_human_instruction=chi)
        for c, e, m in zip(part, emb, mask):
            n = int(m.sum())
            store[c] = e[:n].to(torch.bfloat16).cpu()
    torch.save({"captions": store, "max_len": 300}, ROOT / "captions.pt")
    lens = [v.shape[0] for v in store.values()]
    print(f"wrote {ROOT / 'captions.pt'}: {len(store)} captions, tokens {min(lens)}-{max(lens)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["latents", "captions"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    latents(a.limit) if a.cmd == "latents" else captions()


if __name__ == "__main__":
    main()
