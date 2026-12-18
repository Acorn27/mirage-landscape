# Mirage model v2 — fallback plan: training from scratch

> Superseded by [model-plan.md](model-plan.md) (fine-tune SANA-600M). Kept as the fallback if SANA's licence questions go the wrong way.

Replace the 256 px pixel-space DDPM (`crab27/ddpm-landscape`) with our own **latent
flow-matching transformer**, trained on landscapes in native screen aspect ratios,
**on 1–2 H100s**, and fast enough to run on-device in the macOS app.

App work (Phase 4: rotation, queue, gallery) is paused until this lands.

## Why

The current model limits quality more than any other part of the pipeline:
- **256 px source**: 16× upscaling invents the detail, which gives a smeared, oil-paint texture.
- **2020-era DDPM**: weak global structure, adapted from `google/ddpm-church-256`.
- **Occasional degenerate samples** (flat gradients).
- **Licensing**: trained on all of LHQ, which includes CC BY-NC images (see Data).

## Constraint: 1–2 H100s

Budget **≤ ~250 H100-hours** in total, including false starts and evaluation. That's about
5 days on 2 GPUs or about 10 days on 1, inside `lichou`'s 12-day limit. Every design choice
below is about **tokens per image** and **images seen**, which together set the compute cost:

    training FLOPs ≈ 6 × params × tokens per image × images seen   (+ ~20 % attention)

Three levers keep this small:

1. **Fewer tokens per image** — a high-compression autoencoder, and low-resolution-first training.
2. **A smaller model** — ~200M parameters is plenty for one narrow domain.
3. **Fewer images seen** — ~25M in total. That's the FFHQ/StyleGAN scale for a ~70k-image
   dataset; seeing more mostly buys memorisation. **Patch masking** and **REPA** make each
   image seen count for more.

## Success criteria

Measured by the M0 harness against the current model:

| Metric | Target |
|---|---|
| FID / KID vs held-out landscapes (2k images, 512 px) | clearly below baseline (baseline measured in M0) |
| LAION aesthetic score (mean) | ≥ baseline + 0.5 |
| Degenerate (near-flat) rate | < 0.5 % |
| Blind A/B preference vs current pipeline at 4K | ≥ 75 % prefer v2 |
| Memorisation | no sample within near-duplicate distance of a training image (CLIP + SSCD nearest neighbour) |
| 4K wallpaper on M5 Max (Core ML) | ≤ 3 s end to end |
| Model download | ≤ ~400 MB |

## Architecture

| Part | Choice | Why |
|---|---|---|
| Autoencoder (frozen) | **M0 decides between two:** **DC-AE f32c32** (32× downsampling, 32 channels; the SANA autoencoder) or the **FLUX.1-schnell AE** (8× downsampling, 16 channels, Apache-2.0) | DC-AE gives **16× fewer tokens** at the same resolution, which is what makes ~1 MP affordable on 1–2 GPUs. FLUX AE reconstructs fine detail better and its licence is clear. M0 compares reconstruction (PSNR/LPIPS on landscapes), Core ML decode speed and licence |
| Denoiser | **DiT/SiT-style transformer**, adaLN-zero, **2-D RoPE**, ~**200M params** (depth 16, width 1024, 16 heads) | RoPE lets one model serve every aspect bucket; transformers convert cleanly to Core ML; 200M is enough for one domain and small on the Mac |
| Objective | **Rectified flow** (velocity prediction), logit-normal timesteps, resolution-dependent shift (SD3 recipe) | Simple and strong; samples well in few steps |
| Efficiency | **REPA** (align block 4 with frozen DINOv2-B) + **patch masking** (drop 50–75 % of tokens through a lightweight patch-mixer, MicroDiT-style), unmasked fine-tune at the end of each stage | Each is reported to cut compute by several times; together they are the core of the low-budget recipe |
| Conditioning | Unconditional by default, plus optional **mood tags** (time of day, biome, weather, season) with 10 % dropout for CFG | Gives the app a "mood" picker without prompts; costs almost nothing |
| Sampler | Euler/Heun, ~16–20 steps | The small model and short token sequences make 20 steps fast on a Mac; distillation is optional |

### Tokens per image

| Output size | DC-AE f32, patch 1 | FLUX AE f8, patch 2 |
|---|---|---|
| 512×288 | 16×9 = **144** | 32×18 = 576 |
| 768×432 | 24×13.5 → 24×14 = **336** | 48×27 = 1,296 |
| 1024×576 | 32×18 = **576** | 64×36 = 2,304 |

- **With DC-AE**, the plan trains up to 1024×576 (~0.6 MP), then one ESRGAN 4× pass → 4096×2304 → 4K.
- **With FLUX AE**, the plan caps training at 768×432. ESRGAN 4× then gives 3072×1728, and
  Lanczos takes it the last 1.25× to 4K. That's still a large improvement over 256 px plus two passes.

## Compute budget

Throughput assumption: ~300 TFLOP/s effective per H100 in bf16 (~30 % of peak). S1 measures
the real figure and the table is re-estimated then. For a 200M model, one image costs
~1.4 GFLOPs per token, so at 576 tokens that's ~0.8 TFLOPs, or **~370 images/s per GPU**
unmasked. 50 % masking makes it ~650/s.

DC-AE route; ~75k training images ⇒ 25M images seen ≈ 330 epochs, with crops and flips as augmentation.

| Stage | Size | Tokens | Images seen | Masking | GPU-hours at assumed throughput |
|---|---|---|---|---|---|
| S1 | 256×144-class buckets | ~36 | 12M | 75 % | ~0.2 (realistically ~1: short sequences use the GPU poorly) |
| S2 | 512×288-class | ~144 | 8M | 50 % | ~0.8 |
| S3 | 1024×576-class | ~576 | 4M | 50 % → unmasked last 10 % | ~1.7 |
| S4 | 1024×576, aesthetic top-30 % | ~576 | 1M | none | ~0.8 |
| | | | **25M** | | **~4–5** |

Allow 3–5× for real-world losses (data loading, evaluation, imperfect masking savings,
small micro-batches): **~10–25 GPU-hours for the DC-AE route**, i.e. under a day on 2 H100s.
The **FLUX-AE route at 768×432** is ~9 GPU-hours ideal → **~30–45** realistic.

This is far inside the ~250-hour budget, and the headroom is deliberate:
- hyper-parameter sweeps in S1 (cheap: minutes per run);
- one full restart;
- **scaling the model to ~450M** (≈ 2.3× the cost) if 200M plateaus on quality;
- the FLUX-AE fallback, and optional distillation.

Practicalities for 1–2 GPUs:
- **Effective batch 256–512 via gradient accumulation**; per-GPU micro-batch as large as memory allows.
- bf16, `torch.compile`, flash attention (SDPA), EMA 0.9999, AdamW (8-bit if memory-bound),
  gradient checkpointing only at S3 if needed; DDP across 2 GPUs (no FSDP).
- **No autoencoder in the training loop**: every latent is precomputed once in M1.
- Checkpoint every ~30 min and resume automatically, so preemptible `defq` also works.
- Sample grids every N steps; FID-5k at stage ends; stop early on plateau.
- Repo: a new `training/` package (own dependency group): `data/`, `model/`, `train.py`,
  `sample.py`, `eval/`, `slurm/` (1-GPU and 2-GPU sbatch templates).

## Data

**LHQ** (ALIS, Skorokhodov et al. 2021): 90,000 images, 64,669 from Unsplash and
25,331 from Flickr. Download from Yandex Disk via `download_lhq.py`.

- **Licence filter (blocker for shipping)**: each image's licence is in `metadata.json`.
  Keep Unsplash License, CC BY, CC0, Public Domain Mark and US Government Work. **Drop CC BY-NC.**
  Write `ATTRIBUTION.md` covering the CC BY images and ship it with the app. Expected yield:
  ~65–80k images (count it in M1).
- **Use the full-resolution LHQ (PNG, 155 GB)**, not LHQ1024: LHQ1024 is centre-cropped to
  square, which throws away exactly the wide framing we want for 16:9 and 21:9 buckets.
- Filters: near-duplicate removal (CLIP embeddings), LAION aesthetic score floor,
  OCR/watermark rejection, leftover people/vehicles (detector), minimum short side.
- Labels: zero-shot CLIP/SigLIP tags for the mood vocabulary; spot-check 200 by hand.
- **Aspect buckets** at each stage size: 1:1, 4:3, 3:2, 16:10, 16:9, 21:9, plus portrait
  9:16 and 10:16. Each image goes to the bucket nearest its native aspect, plus random crops
  into wider buckets. Horizontal flips are allowed.
- **Precomputed latents**: with DC-AE at 1024×576, 32×18×32 fp16 = 37 KB per latent →
  ~11 GB for ~75k images × 2 flips × ~2 crops. That fits comfortably on node `/scratch`
  (keep a persistent copy). The encoding job takes a few GPU-hours.
- Possible extra data if quality underfits: Unsplash Lite (check its terms first).

## Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | **Eval harness, baseline and autoencoder choice** | `training/eval/`: clean-fid FID/KID, aesthetic score, degenerate rate, LPIPS diversity, nearest-neighbour memorisation check, side-by-side A/B review page; current model measured. DC-AE vs FLUX AE compared on landscape reconstruction, Core ML decode time at the target size, and licence → **one AE chosen**. Runs on the Mac (MPS) |
| M1 | **Data** | Licence-filtered, cleaned, tagged LHQ; bucket manifest; latents encoded; `ATTRIBUTION.md` |
| M2 | **S1 (throughput run) and S2** | Measured images/s replaces the estimates; 512-class samples beat baseline FID at matched resolution; grids look right across buckets |
| M3 | **S3–S4** | Final-resolution model meets the FID, aesthetic and degenerate-rate targets; no memorisation hits |
| M4 | **Core ML and MirageKit** | DiT (enumerated bucket shapes) + AE decoder + one ESRGAN 4× pass → 4K; parity ≥ 35 dB; flow-matching Euler loop in Swift; 6–8-bit palettisation; ≤ 3 s for 4K on M5 Max; A/B ≥ 75 % |
| M5 | *Optional:* few-step distillation | Only if M4 misses the speed target |

Then Phase 4 of `docs/macos-app-plan.md` resumes, with a mood picker added.

## Risks

- **Cluster access**: on 2026-12-16 the login node refused the `gpu_cluster` key (pi3b jump is
  fine). This must be fixed before M1's encoding job and M2 can start. M0 doesn't need the cluster.
- **DC-AE detail**: weights are MIT per their Hugging Face metadata (checked 2026-12-17;
  the code repo is Apache-2.0). Its 32× compression may soften fine texture (grass, rock); M0's
  reconstruction test decides, and the FLUX AE is the fallback.
- **Small data, many epochs**: ~330 epochs over ~75k images invites memorisation. The NN check
  runs at every stage end; if hits appear, stop earlier, augment harder, or add data.
- **Throughput assumption**: the 30 %-of-peak figure is a guess. S1 measures it within hours,
  before most of the budget is spent.
- **Licences**: LHQ's own pages conflict on scope; FLUX AE licence is implied by the repo,
  not stated on the card. Settle both before shipping weights.

## Open decisions

1. Mood conditioning in v2, or unconditional only? (Plan assumes **yes**: it costs little.)
2. Ship the current model meanwhile, given its LHQ-NC training data?
