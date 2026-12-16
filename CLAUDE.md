# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`mirage-landscape` is a pip-installable CLI that generates 4K AI landscape images using:
1. **DDPM** (`crab27/ddpm-landscape`) with DPMSolverMultistep scheduler → 256×256 PIL image
2. **Real-ESRGAN 4×** (SRVGGNetCompact, DNI-blended weights) → 1024×1024
3. **Lanczos resize** → target resolution (default 3840×2160)

`basicsr`, `realesrgan`, and `opencv` are intentionally absent — `SRVGGNetCompact` is inlined in `_upscaler.py` and Pillow handles all image I/O.

## Commands

```bash
uv sync                              # install deps (creates .venv)
uv run mirage                        # generate one 4K image in ./
uv run mirage -n 3 -o ~/Desktop     # three images to Desktop
uv run mirage --no-upscale           # fast 256×256 output, skip ESRGAN
uv run mirage --steps 10 --seed 42  # faster, reproducible
uv run mirage --resolution 1920x1080

# Standard pip install
pip install .
mirage --help
```

ESRGAN weights (~32 MB each) download on first run to `~/.cache/mirage/weights/` and are cached for all future runs.

## Package layout

| File | Role |
|---|---|
| `mirage/cli.py` | `click` CLI entry point (`mirage` command) |
| `mirage/pipeline.py` | `generate()` — orchestrates DDPM → upscale → resize → save |
| `mirage/_upscaler.py` | `SRVGGNetCompact` definition + tiled `upscale()` |
| `mirage/_weights.py` | Weight download/cache to `~/.cache/mirage/weights/` |
| `mirage/_device.py` | Auto-selects CUDA → MPS → CPU |

## Device behaviour

- **CUDA**: fp16 for both DDPM and ESRGAN
- **MPS / CPU**: fp32 (MPS fp16 has incomplete op coverage)
