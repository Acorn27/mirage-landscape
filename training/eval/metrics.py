"""M0/M2 quality metrics: FID/KID, LAION aesthetic score, LPIPS diversity, memorisation.

    # once: unpack a 2k reference set from the downloaded LHQ256 shards
    uv run --group training python -m training.eval.metrics make-ref

    # score sample folders (each PNG/JPEG, any size or aspect)
    uv run --group training python -m training.eval.metrics score ddpm=DIR sana=DIR \
        [-o report.json]

Images are compared as centre square crops at 256 px, the LHQ256 reference resolution
(clean-fid then resizes to 299 for Inception). That resolution favours 256 px models a
little: SANA's extra detail is thrown away before scoring. The aesthetic score uses the
whole image.

Weights (downloaded once, see docs/model-plan.md):
    ~/.cache/mirage/eval/inception-2015-12-05.pt            clean-fid Inception
    ~/.cache/mirage/eval/sac+logos+ava1-l14-linearMSE.pth   LAION aesthetic head
    ~/.cache/mirage/eval/sscd_disc_mixup.torchscript.pt     SSCD copy detector
    HF openai/clip-vit-large-patch14                        CLIP for aesthetic + NN

Memorisation: each sample's nearest neighbour in the reference pool (all downloaded LHQ
images, not only the 2k) by SSCD and CLIP cosine similarity. SSCD >= 0.75 is the copy
threshold from the SSCD paper; the current DDPM was trained on all of LHQ, so its hits
are real hits, but the pool is only ~10% of LHQ.
"""
from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

EVAL_DIR = Path.home() / ".cache/mirage/eval"
DATA = Path("build/eval-data")
LHQ_SHARDS = DATA / "lhq256/data"
REF_DIR = DATA / "lhq256/ref2k"
PREP_DIR = DATA / "prep"
CLIP_ID = "openai/clip-vit-large-patch14"
SSCD_COPY = 0.75
EXT = ("png", "jpg", "jpeg", "webp")


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def list_images(d: Path) -> list[Path]:
    return sorted(p for e in EXT for p in d.glob(f"*.{e}"))


def square(img: Image.Image, size: int = 256) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    img = img.convert("RGB").crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((size, size), Image.LANCZOS) if s != size else img


def lhq_images():
    import pyarrow.parquet as pq
    for f in sorted(LHQ_SHARDS.glob("*.parquet")):
        for row in pq.read_table(f, columns=["image"]).column("image").to_pylist():
            yield Image.open(io.BytesIO(row["bytes"])).convert("RGB")


# --- reference set --------------------------------------------------------------------

def make_ref(n: int, seed: int) -> None:
    imgs = list(lhq_images())
    idx = sorted(random.Random(seed).sample(range(len(imgs)), n))
    REF_DIR.mkdir(parents=True, exist_ok=True)
    for i in idx:
        square(imgs[i]).save(REF_DIR / f"{i:05d}.png")
    print(f"wrote {n} of {len(imgs)} LHQ images to {REF_DIR}")


def prep(name: str, d: Path) -> Path:
    """Square 256 crops of a sample folder, cached under build/eval-data/prep/NAME-COUNT.

    The count is part of the key so a 200-image subset never reuses a 2000-image cache.
    """
    imgs = list_images(d)
    out = PREP_DIR / f"{name}-{len(imgs)}"
    out.mkdir(parents=True, exist_ok=True)
    for p in imgs:
        q = out / (p.stem + ".png")
        if not q.exists():
            square(Image.open(p)).save(q)
    return out


# --- FID / KID ------------------------------------------------------------------------

def inception_features(d: Path) -> np.ndarray:
    from cleanfid.fid import get_folder_features
    from cleanfid.inception_torchscript import InceptionV3W
    dev = torch.device("cpu")  # the TorchScript graph is CPU/CUDA only
    model = InceptionV3W(str(EVAL_DIR), download=False, resize_inside=False).to(dev).eval()
    return get_folder_features(str(d), model, num_workers=0, batch_size=64, device=dev,
                               mode="clean", verbose=False)


def fid(f1: np.ndarray, f2: np.ndarray) -> float:
    # clean-fid's frechet_distance passes sqrtm(disp=), which current SciPy removed.
    from scipy import linalg
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def kid(f1: np.ndarray, f2: np.ndarray, subsets: int = 100, size: int = 1000,
        seed: int = 0) -> tuple[float, float]:
    """Unbiased polynomial-kernel MMD (KID), mean and std over random subsets, x1000."""
    rng = np.random.default_rng(seed)
    n = f1.shape[1]
    m = min(f1.shape[0], f2.shape[0], size)
    vals = []
    for _ in range(subsets):
        x = f2[rng.choice(f2.shape[0], m, replace=False)]
        y = f1[rng.choice(f1.shape[0], m, replace=False)]
        a = (x @ x.T / n + 1) ** 3 + (y @ y.T / n + 1) ** 3
        b = (x @ y.T / n + 1) ** 3
        vals.append(((a.sum() - np.diag(a).sum()) / (m - 1) - b.sum() * 2 / m) / m)
    return float(np.mean(vals) * 1000), float(np.std(vals) * 1000)


# --- CLIP, aesthetic, SSCD ------------------------------------------------------------

class Clip:
    def __init__(self) -> None:
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        self.dev = device()
        self.proc = CLIPImageProcessor.from_pretrained(CLIP_ID)
        self.model = CLIPVisionModelWithProjection.from_pretrained(CLIP_ID).to(self.dev).eval()

    @torch.no_grad()
    def embed(self, imgs) -> np.ndarray:
        out = []
        batch: list[Image.Image] = []

        def flush():
            px = self.proc(images=batch, return_tensors="pt")["pixel_values"].to(self.dev)
            e = self.model(pixel_values=px).image_embeds
            out.append(torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
            batch.clear()

        for im in imgs:
            batch.append(im)
            if len(batch) == 32:
                flush()
        if batch:
            flush()
        return np.concatenate(out)


def aesthetic_head() -> torch.nn.Module:
    """LAION improved-aesthetic-predictor MLP (on normalised CLIP ViT-L/14 embeddings)."""
    nn = torch.nn
    mlp = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128),
                        nn.Dropout(0.2), nn.Linear(128, 64), nn.Dropout(0.1),
                        nn.Linear(64, 16), nn.Linear(16, 1))
    sd = torch.load(EVAL_DIR / "sac+logos+ava1-l14-linearMSE.pth", map_location="cpu")
    mlp.load_state_dict({k.removeprefix("layers."): v for k, v in sd.items()})
    return mlp.eval()


class Sscd:
    def __init__(self) -> None:
        import torchvision.transforms as T
        self.dev = torch.device("cpu")
        self.model = torch.jit.load(str(EVAL_DIR / "sscd_disc_mixup.torchscript.pt")).eval()
        self.tf = T.Compose([T.Resize(288), T.CenterCrop(288), T.ToTensor(),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @torch.no_grad()
    def embed(self, imgs) -> np.ndarray:
        out, batch = [], []
        for im in imgs:
            batch.append(self.tf(im))
            if len(batch) == 64:
                out.append(self.model(torch.stack(batch)).numpy())
                batch = []
        if batch:
            out.append(self.model(torch.stack(batch)).numpy())
        e = np.concatenate(out)
        return e / np.linalg.norm(e, axis=1, keepdims=True)


# --- LPIPS diversity ------------------------------------------------------------------

@torch.no_grad()
def lpips_diversity(d: Path, pairs: int = 1000, seed: int = 0) -> float:
    import lpips
    import torchvision.transforms.functional as TF
    dev = device()
    net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    files = list_images(d)
    rng = random.Random(seed)
    tot = 0.0
    for _ in range(pairs // 50):
        a, b = [], []
        for _ in range(50):
            i, j = rng.sample(range(len(files)), 2)
            a.append(TF.to_tensor(Image.open(files[i]).convert("RGB")) * 2 - 1)
            b.append(TF.to_tensor(Image.open(files[j]).convert("RGB")) * 2 - 1)
        tot += net(torch.stack(a).to(dev), torch.stack(b).to(dev)).sum().item()
    return tot / (pairs // 50 * 50)


# --- score ----------------------------------------------------------------------------

def score(sets: dict[str, Path], out_json: Path | None) -> None:
    from training.eval.degenerate import detail_score

    report: dict[str, dict] = {}
    ref_feats = inception_features(REF_DIR)
    clip, sscd, head = Clip(), Sscd(), aesthetic_head()

    cache = DATA / "lhq256/pool_embeddings.npz"
    if cache.exists():
        z = np.load(cache)
        pool_clip, pool_sscd = z["clip"], z["sscd"]
    else:
        print("embedding LHQ pool for memorisation (once) ...", flush=True)
        pool = list(lhq_images())
        pool_clip, pool_sscd = clip.embed(pool), sscd.embed(pool)
        np.savez(cache, clip=pool_clip, sscd=pool_sscd)
    ref_clip = clip.embed(Image.open(p).convert("RGB") for p in list_images(REF_DIR))
    with torch.no_grad():
        ref_aes = head(torch.from_numpy(ref_clip)).squeeze(1).numpy()
    report["lhq_ref"] = {"n": len(ref_feats), "aesthetic": float(ref_aes.mean()),
                         "lpips_diversity": lpips_diversity(REF_DIR)}
    print("lhq_ref", report["lhq_ref"], flush=True)

    for name, d in sets.items():
        files = list_images(d)
        sq = prep(name, d)
        feats = inception_features(sq)
        k_mean, k_std = kid(feats, ref_feats)
        full = [Image.open(p).convert("RGB") for p in files]
        e_clip = clip.embed(full)
        with torch.no_grad():
            aes = head(torch.from_numpy(e_clip)).squeeze(1).numpy()
        e_sscd = sscd.embed(full)
        nn_sscd = (e_sscd @ pool_sscd.T).max(1)
        nn_clip = (e_clip @ pool_clip.T).max(1)
        detail = np.array([detail_score(im) for im in full])
        r = {
            "n": len(files),
            "fid": fid(feats, ref_feats),
            "kid_x1000": k_mean, "kid_std_x1000": k_std,
            "aesthetic": float(aes.mean()), "aesthetic_p10": float(np.percentile(aes, 10)),
            "lpips_diversity": lpips_diversity(sq),
            "degenerate_rate": float((detail < 4.0).mean()),
            "sscd_nn_max": float(nn_sscd.max()), "sscd_nn_p99": float(np.percentile(nn_sscd, 99)),
            "sscd_copies": int((nn_sscd >= SSCD_COPY).sum()),
            "sscd_copy_files": [files[i].name for i in np.flatnonzero(nn_sscd >= SSCD_COPY)],
            "clip_nn_max": float(nn_clip.max()), "clip_nn_mean": float(nn_clip.mean()),
        }
        report[name] = r
        print(name, {k: v for k, v in r.items() if k != "sscd_copy_files"}, flush=True)

    if out_json:
        out_json.write_text(json.dumps(report, indent=2))
        print("wrote", out_json)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("make-ref")
    r.add_argument("-n", type=int, default=2000)
    r.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("sets", nargs="+", help="NAME=DIR")
    s.add_argument("-o", "--output", type=Path)
    a = ap.parse_args()
    if a.cmd == "make-ref":
        make_ref(a.n, a.seed)
    else:
        score({k: Path(v) for k, v in (x.split("=", 1) for x in a.sets)}, a.output)


if __name__ == "__main__":
    main()
