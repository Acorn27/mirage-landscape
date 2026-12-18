# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`mirage-landscape` is a pip-installable CLI that generates 4K AI landscape images using:
1. **DDPM** (`crab27/ddpm-landscape`) with DPMSolverMultistep scheduler, sampled on a canvas matching the target aspect (short side 256, long side a multiple of 32, max 3:1) — see `canvas_size()`
2. **Real-ESRGAN 4×** (SRVGGNetCompact, DNI-blended weights), plus a second 4× pass when the target is still larger
3. **Centre-crop + Lanczos** to the exact target resolution (default 3840×2160) — see `cover_resize()`

A native macOS menu-bar app (SwiftUI + Core ML) is built on top of this pipeline: see `docs/macos-app-plan.md`. The image model is being replaced by a fine-tuned SANA-600M: see `docs/model-plan.md`. The Python pipeline is the reference the Core ML port is checked against.

`basicsr`, `realesrgan`, and `opencv` are intentionally absent — `SRVGGNetCompact` is inlined in `_upscaler.py` and Pillow handles all image I/O.

## Commands

```bash
uv sync                              # install deps (creates .venv)
uv run mirage                        # generate one 4K image in ./
uv run mirage -n 3 -o ~/Desktop     # three images to Desktop
uv run mirage --no-upscale           # fast 256×256 output, skip ESRGAN
uv run mirage --steps 10 --seed 42  # faster, reproducible
uv run mirage --resolution 1920x1080

# Core ML conversion for the macOS app (output in build/coreml/, gitignored)
uv run --group convert python -m tools.convert_coreml
uv run --group convert python -m tools.parity_coreml --bench   # ~13 min; must exit 0

# Swift package for the macOS app (needs build/coreml + build/fixtures for parity tests)
uv run --group convert python -m tools.export_fixtures
cd macos/MirageKit && swift test -c release

# macOS menu-bar app (needs build/coreml; Xcode selected via xcode-select)
cd macos && xcodebuild -project Mirage.xcodeproj -scheme Mirage -configuration Release -derivedDataPath ../build/xcode build
build/xcode/Build/Products/Release/Mirage.app/Contents/MacOS/Mirage --self-test   # generates, never sets wallpaper

# Standard pip install
pip install .
mirage --help
```

ESRGAN weights (~5 MB each) download on first run to `~/.cache/mirage/weights/` and are cached for all future runs.

## Package layout

| File | Role |
|---|---|
| `mirage/cli.py` | `click` CLI entry point (`mirage` command) |
| `mirage/pipeline.py` | `generate()` — custom DDPM sampling loop → upscale → cover-resize → save |
| `mirage/_upscaler.py` | `SRVGGNetCompact` definition + tiled `upscale()` |
| `mirage/_weights.py` | Weight download/cache to `~/.cache/mirage/weights/` |
| `mirage/_device.py` | Auto-selects CUDA → MPS → CPU |
| `macos/MirageKit/` | Swift port of the pipeline on Core ML (`WallpaperGenerator`), plus `mirage-kit` CLI |
| `macos/Mirage/` | SwiftUI menu-bar app (`Mirage.xcodeproj`, synchronized folder — new files are picked up automatically) |
| `tools/` | Core ML conversion + parity checks; `coreml_common.py` holds the shape/tile contract shared with the Swift app |

## Device behaviour

- **CUDA**: fp16 for both DDPM and ESRGAN
- **MPS / CPU**: fp32 (MPS fp16 has incomplete op coverage)
