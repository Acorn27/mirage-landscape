"""Write ATTRIBUTION.md for the images in the fine-tuning set (build/lhq/selection.jsonl).

    uv run --group training python -m training.data.attribution [-o ATTRIBUTION.md]

CC BY images legally need author credit, a licence link and a note that they were modified
(resized, cropped, encoded). Unsplash and public-domain images don't, but they are credited
too. The file ships with the app (see docs/model-plan.md, licence checklist).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("build/lhq")
LICENCE_URL = {
    "Attribution License": "https://creativecommons.org/licenses/by/2.0/",
    "Unsplash License": "https://unsplash.com/license",
    "Public Domain Mark": "https://creativecommons.org/publicdomain/mark/1.0/",
    "Public Domain Dedication (CC0)": "https://creativecommons.org/publicdomain/zero/1.0/",
    "United States Government Work": "http://www.usa.gov/copyright.shtml",
}
HEADER = """# Attribution

Mirage's landscape model is SANA-600M (NVIDIA, Apache-2.0), fine-tuned on {n:,} photographs
from the Landscapes HQ (LHQ) dataset (Skorokhodov, Sotnikov and Elhoseiny, "Aligning Latent
and Image Spaces to Connect the Unconnectable", ICCV 2021; https://github.com/universome/alis),
which is published under CC BY 2.0. Only images whose own licence allows commercial use were
used; Creative Commons NonCommercial images were excluded.

The photographs were resized, cropped and encoded into latent features for training; they are
not distributed with the app. Each photographer and licence is listed below.

| Licence | Images |
|---|---|
{table}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", type=Path, default=Path("ATTRIBUTION.md"))
    a = ap.parse_args()
    meta = json.load((ROOT / "metadata.json").open())
    sel = [json.loads(line) for line in (ROOT / "selection.jsonl").open()]
    by_lic: dict[str, list[dict]] = defaultdict(list)
    for s in sel:
        m = meta[s["idx"]]
        by_lic[m["license"].split(" [")[0]].append(m)
    order = sorted(by_lic, key=lambda k: -len(by_lic[k]))
    table = "\n".join(f"| [{k}]({LICENCE_URL.get(k, '')}) | {len(by_lic[k]):,} |" for k in order)
    parts = [HEADER.format(n=len(sel), table=table)]
    for k in order:
        parts.append(f"\n## {k}\n\nLicence: {LICENCE_URL.get(k, '')}\n")
        for m in sorted(by_lic[k], key=lambda m: m["filename"]):
            author = str(m["author"]).replace("|", "/").strip()
            parts.append(f"- {author}, {m['url']}")
    a.output.write_text("\n".join(parts) + "\n")
    print(f"wrote {a.output}: {len(sel)} images, " + ", ".join(f"{k}: {len(by_lic[k])}" for k in order))


if __name__ == "__main__":
    main()
