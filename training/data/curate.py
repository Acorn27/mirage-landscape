"""Curate the fine-tuning set from the ingested LHQ images (build/lhq, see lhq_ingest.py).

    # per-image features; incremental, rerun as more archives land
    uv run --group training python -m training.data.curate features

    # apply the filters, write the selection + a report and spot-check sheets
    uv run --group training python -m training.data.curate select [--target 30000]

Features per kept image (build/lhq/features.npz):
    clip      CLIP ViT-L/14 image embedding (normalised), for dedup, aesthetic and zero-shot
    aesthetic LAION improved-aesthetic-predictor score
    detail    mean |Laplacian| at 256 px (training.eval.degenerate)
    zs_*      zero-shot CLIP probabilities: unwanted content, and the mood tags

Filters (select):
    licence (already applied at ingest), native short side >= 1024, held-out FID reference
    images, Mask R-CNN score from LHQ metadata, zero-shot people / vehicles / buildings /
    text-watermark / non-photo, near-duplicates (CLIP cosine >= 0.97; at 0.95 they are
    different photos of the same place,
    keep the higher aesthetic), then a per-biome aesthetic floor that keeps each biome's share and lands near --target.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("build/lhq")
FEATS = ROOT / "features.npz"
REF_DIR = Path("build/eval-data/lhq256/ref2k")
CLIP_ID = "openai/clip-vit-large-patch14"

# Zero-shot classes: each group is a softmax over its prompts (several prompts per class are
# averaged). "ok" classes give the softmax something to prefer when nothing is wrong.
UNWANTED = {
    "person": ["a photo of a person", "a photo of people", "a selfie of a hiker"],
    "vehicle": ["a photo of a car", "a photo of a boat", "a photo of a road with cars"],
    "building": ["a photo of a building", "a photo of a city", "a photo of houses"],
    "text": ["a photo with a watermark", "a photo with text on it", "a photo with a logo"],
    "nonphoto": ["a painting", "a digital illustration", "a 3d render", "a black and white photo"],
    "ok": ["a landscape photograph", "a photo of nature", "a scenic photo of the outdoors"],
}
MOODS = {
    "time": {
        "sunrise": ["a landscape at sunrise", "a landscape at dawn"],
        "golden hour": ["a landscape at golden hour", "a landscape at sunset"],
        "daytime": ["a landscape in daylight", "a landscape at midday"],
        "dusk": ["a landscape at dusk", "a landscape at blue hour"],
        "night": ["a landscape at night", "a starry night sky over a landscape"],
    },
    "biome": {
        "mountains": ["a photo of mountains", "a photo of mountain peaks"],
        "forest": ["a photo of a forest", "a photo of woods"],
        "coast": ["a photo of a coastline", "a photo of the sea", "a photo of a beach"],
        "lake": ["a photo of a lake", "a photo of a river"],
        "desert": ["a photo of a desert", "a photo of sand dunes"],
        "fields": ["a photo of fields", "a photo of grassland", "a photo of meadows"],
        "snow": ["a photo of a snowy landscape", "a photo of a glacier"],
        "canyon": ["a photo of a canyon", "a photo of rock formations"],
        "waterfall": ["a photo of a waterfall"],
    },
    "weather": {
        "clear": ["a landscape under a clear sky"],
        "cloudy": ["a landscape under a cloudy sky", "a landscape with dramatic clouds"],
        "misty": ["a misty landscape", "a foggy landscape"],
        "stormy": ["a stormy landscape", "a landscape in the rain"],
    },
    "season": {
        "spring": ["a landscape in spring", "a landscape with blossoms"],
        "summer": ["a landscape in summer", "a lush green landscape"],
        "autumn": ["a landscape in autumn", "a landscape with autumn colours"],
        "winter": ["a landscape in winter"],
    },
}
TAG_MIN_PROB = 0.5
OCR_MIN_CONF = 0.5   # Vision text with at least this confidence and 3+ characters drops the image
OCR_MIN_CHARS = 3
GRAY_MAX_SAT = 0.03  # mean HSV saturation below this: monochrome (0.08 still catches colour fog and snow)


def manifest() -> list[dict]:
    return [r for r in map(json.loads, (ROOT / "manifest.jsonl").open()) if r["kept"]]


def heldout_idx() -> set[int]:
    """LHQ indices of the FID reference images (positions in shards 00000 and 00010)."""
    out = set()
    for p in REF_DIR.glob("*.png"):
        i = int(p.stem)
        out.add(i if i < 4286 else 42860 + (i - 4286))
    return out


class ZeroShot:
    def __init__(self) -> None:
        from transformers import CLIPModel, CLIPProcessor
        self.dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.model = CLIPModel.from_pretrained(CLIP_ID).to(self.dev).eval()
        self.scale = self.model.logit_scale.exp().item()

    @torch.no_grad()
    def text(self, prompts: list[str]) -> torch.Tensor:
        t = self.proc(text=prompts, return_tensors="pt", padding=True).to(self.dev)
        return torch.nn.functional.normalize(self.model.get_text_features(**t).pooler_output, dim=-1)

    def classes(self, groups: dict[str, list[str]]) -> tuple[list[str], torch.Tensor]:
        names = list(groups)
        return names, torch.stack([torch.nn.functional.normalize(self.text(groups[n]).mean(0), dim=0)
                                   for n in names])

    @torch.no_grad()
    def images(self, imgs: list[Image.Image]) -> np.ndarray:
        px = self.proc(images=imgs, return_tensors="pt")["pixel_values"].to(self.dev)
        e = self.model.get_image_features(pixel_values=px).pooler_output
        return torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy()

    def probs(self, emb: np.ndarray, cls: torch.Tensor) -> np.ndarray:
        logits = torch.from_numpy(emb).to(self.dev) @ cls.T * self.scale
        return logits.softmax(-1).float().cpu().numpy()


def features(batch: int) -> None:
    from training.eval.degenerate import detail_score
    from training.eval.metrics import aesthetic_head

    rows = manifest()
    old = dict(np.load(FEATS)) if FEATS.exists() else None
    have = set(old["idx"].tolist()) if old is not None else set()
    todo = [r for r in rows if r["idx"] not in have]
    print(f"{len(have)} done, {len(todo)} to embed", flush=True)
    if not todo:
        return
    zs, head = ZeroShot(), aesthetic_head()
    idx, clip, detail = [], [], []
    for k in range(0, len(todo), batch):
        part = todo[k:k + batch]
        imgs = [Image.open(ROOT / "images" / f"{r['idx']:07d}.jpg").convert("RGB") for r in part]
        clip.append(zs.images(imgs))
        detail += [detail_score(im) for im in imgs]
        idx += [r["idx"] for r in part]
        if (k // batch) % 20 == 0:
            print(f"features {k + len(part)}/{len(todo)}", flush=True)
    clip = np.concatenate(clip)
    with torch.no_grad():
        aes = head(torch.from_numpy(clip)).squeeze(1).numpy()
    new = {"idx": np.array(idx), "clip": clip.astype(np.float16), "aesthetic": aes,
           "detail": np.array(detail, dtype=np.float32)}
    if old is not None:
        new = {k: np.concatenate([old[k], new[k]]) for k in new}
    zero_shot_columns(new, zs)
    np.savez(FEATS, **new)
    print(f"wrote {FEATS}: {len(new['idx'])} images", flush=True)


def zero_shot_columns(f: dict, zs: ZeroShot) -> None:
    emb = f["clip"].astype(np.float32)
    names, cls = zs.classes(UNWANTED)
    p = zs.probs(emb, cls)
    for j, n in enumerate(names):
        f[f"zs_{n}"] = p[:, j]
    for group, classes in MOODS.items():
        names, cls = zs.classes(classes)
        f[f"mood_{group}"] = zs.probs(emb, cls)


def _saturation(paths: list[str]) -> list[float]:
    out = []
    for p in paths:
        im = Image.open(p)
        im.draft("RGB", (256, 256))
        hsv = np.asarray(im.convert("RGB").resize((128, 128)).convert("HSV"), dtype=np.float32)
        out.append(float(hsv[..., 1].mean() / 255))
    return out


def saturation(idx: np.ndarray) -> np.ndarray:
    """Mean HSV saturation per image (cached); catches black-and-white and sepia photos."""
    from concurrent.futures import ProcessPoolExecutor
    cache = ROOT / "saturation.npz"
    have = dict(np.load(cache)) if cache.exists() else {"idx": np.array([], int), "sat": np.array([])}
    known = dict(zip(have["idx"].tolist(), have["sat"].tolist()))
    todo = [int(i) for i in idx if int(i) not in known]
    if todo:
        paths = [str(ROOT / "images" / f"{i:07d}.jpg") for i in todo]
        chunks = [paths[k:k + 500] for k in range(0, len(paths), 500)]
        with ProcessPoolExecutor(10) as ex:
            vals = [v for part in ex.map(_saturation, chunks) for v in part]
        known.update(zip(todo, vals))
        np.savez(cache, idx=np.array(list(known)), sat=np.array(list(known.values())))
    return np.array([known[int(i)] for i in idx])


def dedup_drop(clip: np.ndarray, aes: np.ndarray, thr: float) -> np.ndarray:
    """Mask of images that have a higher-aesthetic near-duplicate (cosine >= thr)."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    order = np.argsort(-aes)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    e = torch.from_numpy(clip.astype(np.float32)).to(dev)
    r = torch.from_numpy(rank).to(dev)
    drop = np.zeros(len(clip), bool)
    for s in range(0, len(clip), 2048):
        sim = e[s:s + 2048] @ e.T
        better = r[None, :] < r[s:s + 2048, None]
        drop[s:s + 2048] = ((sim >= thr) & better).any(1).cpu().numpy()
    return drop


def tags_for(f: dict, i: int) -> list[str]:
    out = []
    for group, classes in MOODS.items():
        p = f[f"mood_{group}"][i]
        j = int(p.argmax())
        if p[j] >= TAG_MIN_PROB:
            out.append(list(classes)[j])
    return out


def select(target: int, unwanted_max: float, text_max: float, mrcnn_max: float, dup: float) -> None:
    f = dict(np.load(FEATS))
    meta = json.load((ROOT / "metadata.json").open())
    rows = {r["idx"]: r for r in manifest()}
    idx = f["idx"]
    n = len(idx)
    held = heldout_idx()
    reasons: dict[str, np.ndarray] = {
        "heldout_fid_ref": np.array([i in held for i in idx]),
        "short_side_lt_1024": np.array([min(rows[i]["native"]) < 1024 for i in idx]),
        # no "degenerate" filter here: on real photos it removes sunsets, fog and night skies
        "maskrcnn": np.array([(meta[i]["maskrcnn_score"] or 0) > mrcnn_max for i in idx]),
    }
    for c in ["person", "vehicle", "building", "nonphoto"]:
        reasons[f"zs_{c}"] = f[f"zs_{c}"] > unwanted_max
    reasons["grayscale"] = saturation(idx) < GRAY_MAX_SAT
    # zero-shot "text" fires on plain seascapes below ~0.6; above it, it is signs and watermarks
    reasons["zs_text"] = f["zs_text"] > text_max
    ocr_path = ROOT / "ocr.jsonl"
    if ocr_path.exists():
        hits = {r["idx"] for r in map(json.loads, ocr_path.open())
                if any(c >= OCR_MIN_CONF and len(t.strip()) >= OCR_MIN_CHARS for t, c in r["texts"])}
        reasons["ocr_text"] = np.array([i in hits for i in idx])
    else:
        print("warning: no ocr.jsonl, run training.data.ocr first", flush=True)
    alive = ~np.any(np.stack(list(reasons.values())), 0)
    d = np.zeros(n, bool)
    d[alive] = dedup_drop(f["clip"][alive], f["aesthetic"][alive], dup)
    reasons["near_duplicate"] = d
    alive &= ~d
    # Aesthetic floor per biome: a single global floor over-picks mountains and waterfalls
    # (x1.4-1.5) and under-picks coast, fields and forest (x0.6-0.7), pulling the set away
    # from LHQ's spread. Each biome keeps its share of the candidates, best-first.
    biome = f["mood_biome"].argmax(1)
    keep = np.zeros(n, bool)
    floors = {}
    total = alive.sum()
    for b, name in enumerate(MOODS["biome"]):
        cand = np.flatnonzero(alive & (biome == b))
        quota = min(len(cand), round(target * len(cand) / total))
        best = cand[np.argsort(-f["aesthetic"][cand])[:quota]]
        keep[best] = True
        floors[name] = round(float(f["aesthetic"][best].min()), 3) if quota else None
    reasons["aesthetic_floor"] = alive & ~keep
    alive &= keep
    floor = floors

    sel = [{"idx": int(idx[i]), "size": rows[int(idx[i])]["stored"],
            "aesthetic": round(float(f["aesthetic"][i]), 3), "tags": tags_for(f, i),
            "license": rows[int(idx[i])]["license"].split(" [")[0]}
           for i in np.flatnonzero(alive)]
    (ROOT / "selection.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sel))

    first = {}
    claimed = np.zeros(n, bool)
    for k, m in reasons.items():  # first reason that removed each image
        first[k] = int((m & ~claimed).sum())
        claimed |= m
    report = {"ingested": n, "selected": len(sel), "aesthetic_floor_by_biome": floor,
              "removed_by_first_reason": first,
              "aesthetic_mean_selected": float(f["aesthetic"][alive].mean()),
              "tag_counts": _count_tags(sel)}
    (ROOT / "selection_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    _sheets(f, reasons, alive)


def _count_tags(sel: list[dict]) -> dict[str, int]:
    from collections import Counter
    c = Counter(t for s in sel for t in s["tags"])
    c["(no tags)"] = sum(1 for s in sel if not s["tags"])
    return dict(c.most_common())


def _sheets(f: dict, reasons: dict, alive: np.ndarray, k: int = 24) -> None:
    """Random examples of each rejection reason and of the selection, for a hand spot-check."""
    out = ROOT / "sheets"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for name, m in list(reasons.items()) + [("selected", alive)]:
        pick = np.flatnonzero(m)
        if len(pick) == 0:
            continue
        pick = rng.choice(pick, min(k, len(pick)), replace=False)
        sheet = Image.new("RGB", (6 * 320, ((len(pick) + 5) // 6) * 180))
        for j, i in enumerate(pick):
            im = Image.open(ROOT / "images" / f"{int(f['idx'][i]):07d}.jpg").convert("RGB")
            w, h = im.size
            s = max(320 / w, 180 / h)
            im = im.resize((round(w * s), round(h * s)))
            l, t = (im.width - 320) // 2, (im.height - 180) // 2
            sheet.paste(im.crop((l, t, l + 320, t + 180)), ((j % 6) * 320, (j // 6) * 180))
        sheet.save(out / f"{name}.jpg", quality=85)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    fe = sub.add_parser("features")
    fe.add_argument("--batch", type=int, default=32)
    se = sub.add_parser("select")
    se.add_argument("--target", type=int, default=30000)
    se.add_argument("--unwanted-max", type=float, default=0.5)
    se.add_argument("--text-max", type=float, default=0.6)
    se.add_argument("--mrcnn-max", type=float, default=0.5)
    se.add_argument("--dup", type=float, default=0.97)
    a = ap.parse_args()
    if a.cmd == "features":
        features(a.batch)
    else:
        select(a.target, a.unwanted_max, a.text_max, a.mrcnn_max, a.dup)


if __name__ == "__main__":
    main()
