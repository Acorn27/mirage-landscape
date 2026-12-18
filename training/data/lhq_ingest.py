"""Download full-resolution LHQ one archive at a time, keep the commercially usable images.

    uv run --group training python -m training.data.lhq_ingest all       # all 4 archives
    uv run --group training python -m training.data.lhq_ingest all --only 0

For each of the 4 Yandex Disk archives (~41.5 GB each): download (resumable), read the PNGs
straight out of the zip, drop CC BY-NC images (see docs/model-plan.md, Data), store the rest
as JPEG q95 with the short side capped at 1024 px (aspect kept), append to the manifest,
then delete the archive. Peak disk use is one archive plus the kept set (~45 GB in all).

Outputs (build/lhq/, gitignored):
    metadata.json           LHQ metadata (licence, author, url per image)
    images/NNNNNNN.jpg      kept images
    manifest.jsonl          one line per LHQ index: licence, kept, native and stored size
    archives/               temporary, emptied after each archive
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path("build/lhq")
ARCHIVES = [
    ("00000-22500.zip", "https://disk.yandex.ru/d/5NNZHCqTjvOulw"),
    ("22500-45000.zip", "https://disk.yandex.ru/d/DMd5V-fcqAlxAg"),
    ("45000-67500.zip", "https://disk.yandex.ru/d/zBLgIqB6hROS9g"),
    ("67500-90000.zip", "https://disk.yandex.ru/d/hXcF8seffmAzxQ"),
]
API = "https://cloud-api.yandex.net/v1/disk/public/resources"
SHORT_SIDE = 1024
QUALITY = 95


def usable(licence: str) -> bool:
    return "noncommercial" not in licence.lower()


def remote_size(public_key: str) -> int:
    out = subprocess.run(["curl", "-s", "-G", API, "--data-urlencode", f"public_key={public_key}"],
                         capture_output=True, text=True, check=True).stdout
    return int(json.loads(out)["size"])


def download(name: str, public_key: str) -> Path:
    dst = ROOT / "archives" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(public_key)
    for attempt in range(50):
        if dst.exists() and dst.stat().st_size == size:
            return dst
        # direct links expire, so fetch a fresh one on every attempt and resume (-C -)
        href = json.loads(subprocess.run(
            ["curl", "-s", "-G", f"{API}/download", "--data-urlencode", f"public_key={public_key}"],
            capture_output=True, text=True, check=True).stdout)["href"]
        print(f"[{name}] download attempt {attempt + 1}, have "
              f"{dst.stat().st_size / 1e9 if dst.exists() else 0:.1f} / {size / 1e9:.1f} GB", flush=True)
        subprocess.run(["curl", "-sSL", "-C", "-", "--retry", "5", "--speed-limit", "10000",
                        "--speed-time", "120", "-o", str(dst), href])
        time.sleep(5)
    raise RuntimeError(f"{name}: download did not complete")


def _process(args: tuple[str, list[tuple[str, int]]]) -> list[dict]:
    from PIL import Image
    zpath, members = args
    out = []
    with zipfile.ZipFile(zpath) as z:
        for member, idx in members:
            with z.open(member) as f:
                im = Image.open(f)
                im.load()
            w, h = im.size
            im = im.convert("RGB")
            s = min(w, h)
            if s > SHORT_SIDE:
                k = SHORT_SIDE / s
                im = im.resize((round(w * k), round(h * k)), Image.LANCZOS)
            im.save(ROOT / "images" / f"{idx:07d}.jpg", quality=QUALITY)
            out.append({"idx": idx, "native": [w, h], "stored": list(im.size)})
    return out


def process(zpath: Path, meta: list[dict], workers: int) -> None:
    (ROOT / "images").mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "manifest.jsonl"
    done = set()
    if manifest.exists():
        done = {json.loads(line)["idx"] for line in manifest.open()}
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".png")]
    todo, skipped = [], []
    for n in names:
        idx = int(Path(n).stem)
        if idx in done:
            continue
        (todo if usable(meta[idx]["license"]) else skipped).append((n, idx))
    with manifest.open("a") as mf:
        for _, idx in skipped:
            mf.write(json.dumps({"idx": idx, "kept": False, "license": meta[idx]["license"]}) + "\n")
        chunks = [(str(zpath), todo[i:i + 200]) for i in range(0, len(todo), 200)]
        t0, n = time.perf_counter(), 0
        with ProcessPoolExecutor(workers) as ex:
            for rows in ex.map(_process, chunks):
                for r in rows:
                    m = meta[r["idx"]]
                    r.update(kept=True, license=m["license"], source=m["source_database"],
                             author=m["author"], url=m["url"])
                    mf.write(json.dumps(r) + "\n")
                mf.flush()
                n += len(rows)
                print(f"[{zpath.name}] {n}/{len(todo)} kept, "
                      f"{n / (time.perf_counter() - t0):.1f} img/s", flush=True)
    print(f"[{zpath.name}] done: {len(todo)} kept, {len(skipped)} dropped (NC)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all"])
    ap.add_argument("--only", type=int, nargs="*", help="archive numbers 0-3")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    meta = json.load((ROOT / "metadata.json").open())
    for i, (name, key) in enumerate(ARCHIVES):
        if a.only is not None and i not in a.only:
            continue
        marker = ROOT / "archives" / f"{name}.done"
        if marker.exists():
            print(f"[{name}] already processed", flush=True)
            continue
        zpath = download(name, key)
        process(zpath, meta, a.workers)
        zpath.unlink()
        marker.touch()
    print("LHQ_INGEST_DONE", flush=True)


if __name__ == "__main__":
    main()
