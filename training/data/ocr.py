"""Find text and watermarks in the ingested LHQ images with Apple's Vision framework (macOS).

    uv run --group training python -m training.data.ocr [--workers 8]

CLIP zero-shot catches big signs and logos but misses small corner watermarks ("NAME |
PHOTOGRAPHY"), which a generator would learn to reproduce. Vision's text recognizer runs
locally and is fast. Writes build/lhq/ocr.jsonl: idx, the recognised strings with confidence
and their total box area (fraction of the image). Incremental. curate.py select drops
images with any confident text (see OCR_* there).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path("build/lhq")
OUT = ROOT / "ocr.jsonl"


def _ocr(paths: list[str]) -> list[dict]:
    import Quartz
    import Vision
    from Foundation import NSURL

    out = []
    for p in paths:
        url = NSURL.fileURLWithPath_(p)
        src = Quartz.CGImageSourceCreateWithURL(url, None)
        img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(False)
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(img, None)
        handler.performRequests_error_([req], None)
        texts, area = [], 0.0
        for obs in req.results() or []:
            cand = obs.topCandidates_(1)
            if not cand:
                continue
            c = cand[0]
            b = obs.boundingBox()
            texts.append([str(c.string()), round(float(c.confidence()), 3)])
            area += float(b.size.width * b.size.height)
        out.append({"idx": int(Path(p).stem), "texts": texts, "area": round(area, 5)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    done = {json.loads(line)["idx"] for line in OUT.open()} if OUT.exists() else set()
    todo = [str(p) for p in sorted((ROOT / "images").glob("*.jpg")) if int(p.stem) not in done]
    print(f"{len(done)} done, {len(todo)} to scan", flush=True)
    chunks = [todo[i:i + 100] for i in range(0, len(todo), 100)]
    n = 0
    with OUT.open("a") as f, ProcessPoolExecutor(a.workers) as ex:
        for rows in ex.map(_ocr, chunks):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            n += len(rows)
            if n % 2000 < 100:
                print(f"ocr {n}/{len(todo)}", flush=True)
    print("OCR_DONE", flush=True)


if __name__ == "__main__":
    main()
