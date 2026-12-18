"""Blind A/B review page: pairs images from two directories, randomises sides, records picks.

    uv run python -m training.eval.review_page A_DIR B_DIR -o review.html [--label-a v1 --label-b v2] [--n 40]

Images are embedded (downscaled JPEG, base64) so the HTML file is self-contained and
can be opened anywhere. Pick with ← / → (or click); "Download results" saves a JSON
with every choice and the tally, which `--tally results.json` summarises.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
from pathlib import Path

from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def embed(path: Path, max_w: int) -> str:
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Mirage A/B review</title>
<style>
  body { font: 15px -apple-system, system-ui, sans-serif; margin: 0; background: #111; color: #eee; }
  header { padding: 12px 20px; display: flex; gap: 16px; align-items: center; }
  main { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 0 20px; }
  figure { margin: 0; cursor: pointer; border: 3px solid transparent; border-radius: 8px; overflow: hidden; }
  figure:hover { border-color: #4a8cff; }
  img { width: 100%; display: block; }
  figcaption { text-align: center; padding: 6px; color: #aaa; }
  button { font: inherit; padding: 6px 14px; border-radius: 6px; border: 0; background: #4a8cff; color: white; cursor: pointer; }
  #done { padding: 40px; text-align: center; display: none; }
</style></head><body>
<header><strong>Which wallpaper is better?</strong><span id="progress"></span>
<span style="flex:1"></span><button onclick="download()">Download results</button></header>
<main id="pair">
  <figure onclick="pick(0)"><img id="L"><figcaption>← left</figcaption></figure>
  <figure onclick="pick(1)"><img id="R"><figcaption>right →</figcaption></figure>
</main>
<div id="done"><h2>All done</h2><p id="tally"></p><button onclick="download()">Download results</button></div>
<script>
const PAIRS = __PAIRS__;
const LABELS = __LABELS__;
let i = 0; const picks = [];
function show() {
  if (i >= PAIRS.length) { finish(); return; }
  const p = PAIRS[i];
  document.getElementById('L').src = p.flip ? p.b : p.a;
  document.getElementById('R').src = p.flip ? p.a : p.b;
  document.getElementById('progress').textContent = `${i + 1} / ${PAIRS.length}`;
}
function pick(side) {
  const p = PAIRS[i];
  const choseA = (side === 0) !== p.flip;
  picks.push({ pair: p.id, winner: choseA ? LABELS.a : LABELS.b });
  i++; show();
}
function tally() {
  const t = {}; for (const p of picks) t[p.winner] = (t[p.winner] || 0) + 1; return t;
}
function finish() {
  document.getElementById('pair').style.display = 'none';
  document.getElementById('done').style.display = 'block';
  const t = tally(), n = picks.length;
  document.getElementById('tally').textContent =
    Object.entries(t).map(([k, v]) => `${k}: ${v} (${Math.round(100 * v / n)}%)`).join(' · ');
}
function download() {
  const blob = new Blob([JSON.stringify({ labels: LABELS, picks, tally: tally() }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'ab-results.json'; a.click();
}
document.addEventListener('keydown', e => { if (e.key === 'ArrowLeft') pick(0); if (e.key === 'ArrowRight') pick(1); });
show();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path, nargs="?")
    ap.add_argument("b", type=Path, nargs="?")
    ap.add_argument("-o", "--output", type=Path, default=Path("review.html"))
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-width", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tally", type=Path, help="summarise a downloaded results JSON instead")
    args = ap.parse_args()

    if args.tally:
        r = json.loads(args.tally.read_text())
        n = len(r["picks"])
        for k, v in sorted(r["tally"].items(), key=lambda kv: -kv[1]):
            print(f"{k}: {v}/{n} ({100 * v / n:.0f} %)")
        return

    files_a = sorted(p for p in args.a.iterdir() if p.suffix.lower() in EXTS)
    files_b = sorted(p for p in args.b.iterdir() if p.suffix.lower() in EXTS)
    rnd = random.Random(args.seed)
    rnd.shuffle(files_a)
    rnd.shuffle(files_b)
    n = min(args.n, len(files_a), len(files_b))
    pairs = [{"id": i, "a": embed(files_a[i], args.max_width), "b": embed(files_b[i], args.max_width),
              "flip": rnd.random() < 0.5} for i in range(n)]
    html = PAGE.replace("__PAIRS__", json.dumps(pairs)).replace(
        "__LABELS__", json.dumps({"a": args.label_a, "b": args.label_b}))
    args.output.write_text(html)
    print(f"wrote {args.output} with {n} pairs ({args.label_a} vs {args.label_b})")


if __name__ == "__main__":
    main()
