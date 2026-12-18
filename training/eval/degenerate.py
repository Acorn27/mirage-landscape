"""Degenerate-sample detector: flags near-flat images (plain gradients, fog-only frames).

    uv run python -m training.eval.degenerate DIR [DIR ...] [--threshold 4.0]

Score = mean absolute Laplacian of the 256-px grayscale image (detail energy). A plain
gradient scores ≈ 0; real landscapes typically score well above 5. The threshold is
calibrated on the M0 baselines and stored in docs/model-plan.md once measured.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".heic", ".webp"}


def detail_score(img: Image.Image) -> float:
    g = np.asarray(img.convert("L").resize((256, 256), Image.BILINEAR), dtype=np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(np.abs(lap).mean())


def score_dir(d: Path) -> dict[str, float]:
    return {p.name: detail_score(Image.open(p)) for p in sorted(d.iterdir()) if p.suffix.lower() in EXTS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--threshold", type=float, default=4.0)
    ap.add_argument("--json", type=Path, help="write per-image scores here")
    args = ap.parse_args()
    report = {}
    for d in args.dirs:
        scores = score_dir(d)
        vals = np.array(list(scores.values()))
        flagged = sorted(k for k, v in scores.items() if v < args.threshold)
        report[str(d)] = {"n": len(vals), "scores": scores, "flagged": flagged}
        print(f"{d}: n={len(vals)} median {np.median(vals):.2f} p5 {np.percentile(vals, 5):.2f} "
              f"min {vals.min():.2f} | degenerate (<{args.threshold}) {len(flagged)} "
              f"({100 * len(flagged) / max(1, len(vals)):.1f} %)")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
