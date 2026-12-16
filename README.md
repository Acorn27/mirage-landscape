# mirage-landscape

[![PyPI](https://img.shields.io/pypi/v/mirage-landscape)](https://pypi.org/project/mirage-landscape/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

A command-line tool for local landscape image generation. Under the hood it runs a fine-tuned DDPM for generation and Real-ESRGAN for upscaling — fully offline after the first run, no prompts or API keys required.

Available on PyPI at [pypi.org/project/mirage-landscape](https://pypi.org/project/mirage-landscape/).

![generated landscapes](assets/preview.png)

---

## How it works

**mirage-landscape** chains two models:

1. **[crab27/ddpm-landscape](https://huggingface.co/crab27/ddpm-landscape)** — an in-house unconditional DDPM fine-tuned from `google/ddpm-church-256` on the [Landscapes HQ dataset](https://github.com/universome/alis) over 50 epochs. It generates a 256×256 landscape image in 20 denoising steps using DPM-Solver++.
2. **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** (`realesr-general-x4v3`) by Xintao Wang et al. — a SRVGGNet-based upscaler that takes the 256×256 output to 1024×1024 using DNI-blended weights for a balance of sharpness and denoising.
3. A final **Lanczos resize** to the target resolution (default 3840×2160).

Both model weights download automatically on first run and are cached locally — no internet needed after that.

---

## Install

```bash
pip install mirage-landscape
```
---

## Usage

```bash
# One 4K image in the current directory
mirage

# Multiple images to a specific folder
mirage -n 5 -o ~/Pictures/landscapes

# Skip upscaling for a quick 256×256 preview
mirage --no-upscale

# Custom resolution
mirage --resolution 2560x1440

# Reproducible output
mirage --seed 42

# Fewer steps = faster, slightly lower quality
mirage --steps 10

# Force a specific device
mirage --device cuda
mirage --device mps
mirage --device cpu
```

### All options

| Option | Default | Description |
|---|---|---|
| `-o`, `--output` | `.` | Output directory |
| `-n`, `--count` | `1` | Number of images |
| `--steps` | `20` | Denoising steps |
| `--no-upscale` | off | Skip Real-ESRGAN (outputs 256×256) |
| `--resolution` | `3840x2160` | Output resolution as `WxH` |
| `--seed` | random | Fix seed for reproducibility |
| `--device` | auto | Force `cuda`, `mps`, or `cpu` |

### Python API

```python
from mirage import generate

paths = generate(output_dir="~/Pictures", count=3, seed=42)
```

---

## Requirements

- Python 3.10+
- ~3 GB disk for model weights (downloaded once, cached in `~/.cache/mirage/`)
- CUDA GPU recommended; Apple Silicon (MPS) and CPU also supported

---

## Acknowledgements

- **[crab27/ddpm-landscape](https://huggingface.co/crab27/ddpm-landscape)** is a fine-tune of `google/ddpm-church-256` (Ho et al., 2020 — [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)) trained on the Landscapes HQ dataset by Skorokhodov et al. ([ALIS](https://github.com/universome/alis)).
- **Real-ESRGAN** by Xintao Wang et al. — *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data* ([arXiv:2107.10833](https://arxiv.org/abs/2107.10833), [GitHub](https://github.com/xinntao/Real-ESRGAN)). The `realesr-general-x4v3` weights are used under their permissive license.
- **[Diffusers](https://github.com/huggingface/diffusers)** by Hugging Face for the pipeline and scheduler infrastructure.

---

## License

MIT
