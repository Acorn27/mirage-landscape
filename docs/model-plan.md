# Mirage model v2 — plan (fine-tune SANA-600M)

Replace the 256 px pixel-space DDPM (`crab27/ddpm-landscape`) with a **fine-tuned
SANA-600M** (NVIDIA, Apache-2.0): a 1024 px, multi-aspect latent diffusion transformer on the
DC-AE autoencoder. The fine-tune turns it into a **blind landscape generator: unconditional,
guidance-free, one model call per step**, with no text anywhere in the app. The work has to fit
1–2 H100s or the Mac Studio, and the result has to run on-device in the macOS app.

App work (Phase 4: rotation, queue, gallery) is paused until this lands.

## Why

The current model limits quality more than any other part of the pipeline:
- **256 px source**: 16× upscaling invents the detail, which gives a smeared, oil-paint texture.
- **2020-era DDPM**: weak global structure, adapted from `google/ddpm-church-256`.
- **Occasional degenerate samples** (flat gradients).
- **Licensing**: trained on all of LHQ, which includes CC BY-NC images (see Data).

**Why fine-tune instead of training from scratch:** SANA already knows composition, light and
texture from web-scale pretraining. A short fine-tune specialises it to photographic
wallpaper landscapes, with far fewer tries than training from scratch on ~75k images. It
is also almost exactly the architecture the from-scratch plan was heading for (a light
DiT on DC-AE f32, multi-aspect, flow matching). From-scratch remains the fallback:
[model-plan-from-scratch.md](model-plan-from-scratch.md).

## Base model

| Part | What | Licence (checked 2026-12-17) |
|---|---|---|
| Transformer | `Efficient-Large-Model/Sana_600M_1024px` — linear-attention DiT, ~600M params, trained with aspect-ratio buckets at ~1 MP, flow matching | Apache-2.0 (weights and code) |
| Autoencoder | DC-AE f32c32 (32× downsampling, 32 channels) | MIT (HF metadata) |
| Text encoder | Gemma-2-2B-IT, **used only offline** (see Conditioning) | Gemma Terms of Use — *not yet read* |

Tokens: 1024×576 → 32×18 = **576**; 1024×1024 → 1,024. Short sequences plus linear
attention are what make both 1–2-GPU training and Mac inference cheap.

## Goal: blind, guidance-free generation

Text conditioning is only a training-time tool here. The app never prompts.

1. **Default mode: unconditional.** Fine-tune on one fixed caption, *"a landscape
   photograph"*, so that caption's embedding becomes the model's "unconditional" input. Its
   Gemma embedding (with SANA's complex human instruction prefix, trimmed to its real length)
   is computed once offline and shipped as a constant of a few KB. Any learned replacement
   for it is trained along with the model.
2. **No classifier-free guidance at inference.** Guidance doubles the cost of every step. Two
   routes, decided after measuring zero-shot quality at guidance 1 vs 4.5:
   - **Guidance distillation**: train the student to output the guided velocity in a single
     call (teacher = base SANA with CFG on our captions).
   - Or **fine-tune so guidance 1 looks good**: training on one narrow domain often makes
     guidance unnecessary.
3. **Optional moods for variety.** Training captions can still carry tags from a fixed
   vocabulary (time of day, biome, weather, season), dropped to the default caption ~50 % of
   the time. The app may then pick a random mood per wallpaper, or offer a mood picker, but
   the default path is the single constant embedding.
4. **Few-step later (M5)**: if 20 Euler steps miss the speed target, distil further
   (or start from SANA-Sprint 0.6B, which does 1–4 steps).

*Open question:* whether shipping one Gemma-derived embedding brings in any Gemma terms. If
it does, replace it with a learned embedding (initialised from it) trained during the fine-tune.

## Success criteria

| Metric | Target |
|---|---|
| FID / KID vs held-out landscapes (2k images, 512 px) | below both baselines: the current model and **zero-shot base SANA** |
| LAION aesthetic score (mean) | ≥ current model + 0.5, and ≥ zero-shot SANA |
| Degenerate rate; people / text / watermark rate | < 0.5 %; < 1 % |
| Blind A/B preference at 4K | ≥ 75 % vs current pipeline; ≥ 60 % vs zero-shot SANA |
| Memorisation | no sample within near-duplicate distance of a training image (CLIP + SSCD nearest neighbour) |
| 4K wallpaper on M5 Max (Core ML) | ≤ 3 s end to end |
| Model download (transformer + decoder, palettised) | ≤ ~600 MB |

## Data

**LHQ** (ALIS, Skorokhodov et al. 2021): 90,000 images, 64,669 from Unsplash and 25,331
from Flickr; full-resolution PNG set (155 GB) from Yandex Disk via `download_lhq.py`.

- **Licence filter (blocker for shipping)**: each image's licence is in `metadata.json`.
  Keep Unsplash License, CC BY, CC0, Public Domain Mark and US Government Work. **Drop CC BY-NC.**
  Write `ATTRIBUTION.md` covering the CC BY images and ship it with the app.
- **Use the full-resolution LHQ**, not LHQ1024: LHQ1024 is centre-cropped to square, which
  throws away exactly the wide framing we want.
- **Curate a fine-tuning set of ~20–40k**: near-duplicate removal (CLIP), LAION aesthetic
  floor, OCR/watermark rejection, people/vehicle detector, minimum short side ≥ 1024.
- **Tags** via zero-shot CLIP/SigLIP for the optional mood vocabulary; spot-check 200 by hand.
- **Buckets** use SANA's own ~1 MP aspect-ratio table, so wide and portrait wallpapers train natively.
- **Precomputed features**:
  - DC-AE latents: ~37 KB each at 1024×576, ~3 GB for 40k images × 2 flips.
  - Gemma embeddings, one per unique caption: a few hundred templates.
  Both live on node `/scratch` with a persistent copy.

## Fine-tuning recipe (1–2 H100)

- **Code**: NVlabs/Sana training scripts (Apache-2.0) at a pinned commit, with our config. They
  already handle multi-aspect buckets, flow-matching loss and precomputed features.
  `diffusers`' SANA LoRA script is the lighter alternative.
- **Full fine-tune** of the transformer. Weights + AdamW states ≈ 10 GB, so it fits easily on one H100.
  - bf16, gradient checkpointing if needed, EMA, LR ~1e-5–5e-5 with warm-up.
  - Effective batch 64–128 via accumulation.
  - The autoencoder and text encoder stay frozen and out of the loop.
- **LoRA** (rank 32–128) as a cheaper or safer variant, if full fine-tuning drifts or overfits.
- **Guard against forgetting and memorising**: few epochs (~1–3M images seen), evaluate every
  ~2k steps, keep the best checkpoint by FID + aesthetic + nearest-neighbour check.
- Checkpoints every ~30 min with automatic resume, so preemptible `defq` also works.

### Compute estimate

~600M params ≈ 4.3 GFLOPs per token for a training step; at 576 tokens that's ≈ 2.5 TFLOPs
per image. At an assumed ~300 TFLOP/s effective per H100, that's **~120 images/s**.

| Run | Images seen | GPU-hours (ideal) | Realistic |
|---|---|---|---|
| Pilot (LR / throughput) | ~0.2M | ~0.5 | ~1–2 |
| Main fine-tune | ~2M | ~5 | ~10–20 |
| Feature precompute (latents + Gemma) | — | — | ~2–4 |
| Evaluation sampling | — | — | ~3–5 |
| **Total** | | | **~20–30 GPU-hours** ≈ 1–2 days on 1–2 H100 |

The pilot measures real throughput, and the table is re-estimated then.

## Fine-tuning on the Mac Studio (measured 2026-12-17)

M5 Max (32-core GPU, 36 GB), PyTorch 2.11 MPS, bf16 autocast, random inputs with 300-token
captions (`training/bench_train_speed.py`). "LoRA" is approximated as frozen base weights
(activation gradients only).

| Mode | Size | Batch | Checkpointing | img/s | Effective TFLOP/s | Memory |
|---|---|---|---|---|---|---|
| LoRA | 512×512 | 16 | off | **15.9** | 9.6 | 21.4 GB |
| LoRA | 1024×576 | 8 | off | **7.4** | 10.1 | 21.5 GB |
| LoRA | 1024×576 | 4 | on | 4.5 | 6.1 | 3.3 GB |
| LoRA | 1024×1024 | 2 | on | 2.4 | 5.9 | 3.3 GB |
| Full | 1024×576 | 4 | on | **2.2** | 4.4 | 11.6 GB |
| Full | 1024×1024 | 2 | on | 1.2 | 4.2 | 11.8 GB |

Larger runs without checkpointing (LoRA 1024×1024 batch 4, full fine-tune) **overflowed 36 GB into
swap and thrashed**. Keep training under ~22 GB.

What that allows:
- **LoRA at native 1024-class buckets, about 27k images/hour.** 300k images seen (e.g. 30k images ×
  10 epochs) is about **11 h**, so an overnight run. 500k is about 19 h.
- **Full fine-tune, about 7.7k images/hour.** 300k images is about 39 h; 1M is about 5 days.
  It's possible, but try LoRA first.
- Roughly **30× slower than one H100** (assumed ~300 TFLOP/s). Fine for LoRA; the cluster
  is for longer full fine-tunes.
- **Not yet measured:** data loading, real caption lengths (moods are ~30 tokens, so a bit faster),
  thermals over many hours. The first real run measures these.
- Disk: the 166 GB LHQ set was processed one archive at a time (see M1 results).

## M0 results (measured 2026-12-17, M5 Max)

**Sampler.** The DPM-Solver config shipped in the SANA repo (`flow_prediction`, flow sigmas,
shift 3) gives blown-out, posterised images with diffusers 0.37, in every precision and with the
eager Gemma path. Plain **flow-matching Euler, shift 3, 20 steps** is clean. All baselines and
the Core ML check use Euler; the app's Swift sampler will too.

**Zero-shot base SANA** (8 landscape prompts, guidance 4.5, PyTorch MPS bf16, incl. Gemma + decode):

| Size | Time / image | Look |
|---|---|---|
| 1344×768 (native ~1 MP) | 4.1 s | Clean, photographic, good composition |
| 1024×576 | 2.4 s | Equally clean; no visible loss at wallpaper scale after upscaling |

Degenerate rate (mean-|Laplacian| < 4 at 256 px): **current model 8.2 %** (4 of 49: cloud-only
frames), **base SANA 0 %** (0 of 31). The 4.0 threshold separates the cloud-only frames cleanly.

**Guidance, blind caption "a landscape photograph"** (5 seeds each, 1024×576):
- **1.0** (1.5 s): mostly landscapes, but some painterly textures and one off-domain frame.
- **2.0**: coherent and the most varied of the three.
- **4.5**: coherent but samey (grassland under heavy skies) and over-contrasted.

So guidance can't simply be dropped from base SANA. The fine-tune (or guidance distillation)
has to deliver the guidance-2 look at one call per step. The blind caption also collapses
towards grassland, so variety has to come from the training data (or optional moods).

**Core ML conversion** (`tools/convert_sana_coreml.py`, coremltools 9.0, macOS 15 target):

| Model | Precision | Size | Time (CPU+GPU) | Parity vs PyTorch fp32 |
|---|---|---|---|---|
| Transformer 1344×768 | fp16 (matmuls fp32) | 1.1 GB | **39 ms / call** | velocity 0.2–0.4 %; 20-step CFG image **49.2 dB** |
| Transformer 1344×768 | 6-bit palettised | **425 MB** | 39 ms / call | 26.4 dB: slight composition drift, equally clean |
| DC-AE decoder 1344×768 | fp32, 6 chunks | 608 MB | **632 ms** | 78.0 dB |

Fixes needed to get there:
- **Linear attention in fp16**: diffusers' `+ 1e-15` becomes 0 in fp16 (0/0 → NaN) and the token
  sums can overflow. A conversion-only processor divides the keys by the token count (it cancels
  in the ratio) and uses eps 1e-4: within 0.2 % of stock in PyTorch. Same fix in DC-AE's attention.
- **`movedim`** has no coremltools converter: lowered to `transpose`.
- **DC-AE decoder**: in fp16 its RMSNorm sums of squares overflow (activations reach ~4,000), and
  the GPU ignores fp32-only reductions, so the decoder stays fp32. As one graph it also crashes
  MPSGraph ("Failed to stich function") when an upsampling block feeds an EfficientViT block,
  so it is split into 6 chunks after each upsampling block.
- The Neural Engine is not usable: the transformer is 21 % off there and the decoder is broken.

**Projected on-device time at 1344×768**: 20 steps × 39 ms = 0.8 s guidance-free (1.6 s with CFG)
+ 0.63 s decode. The current app takes 1.6 s for a whole 4K image, so SANA lands around 1.5–2.5 s
before upscaling. The ESRGAN pass at this input size is not yet measured.

**Quality metrics** (`training/eval/metrics.py`, 2,000 samples per model from
`training/eval/sample_baselines.py`; reference: 2,000 random LHQ256 images from two of the 21
HF shards `larrygzlb1994/lhq_256`; all images scored as centre square crops at 256 px, the
aesthetic score on the whole image; raw numbers in `build/eval-data/m0_metrics.json`):

| | FID ↓ | KID×1000 ↓ | Aesthetic (mean / p10) ↑ | LPIPS diversity | Degenerate | SSCD copies (≥ 0.75) |
|---|---|---|---|---|---|---|
| LHQ reference | — | — | 5.35 / — | 0.75 | — | — |
| Current model (DDPM, 448×256) | **52.2** | **21.1 ± 0.8** | 5.41 / 4.86 | **0.67** | 7.3 % | 0 (max 0.40) |
| Base SANA, blind caption, guidance 2 | 156.1 | 158.6 ± 3.0 | **6.08 / 5.73** | 0.58 | **0.1 %** | 0 (max 0.35) |

How to read it:
- **Base SANA looks better but is far from LHQ**: aesthetic +0.67 over the current model (and above
  LHQ itself), almost no blank frames, but FID 3× worse and the lowest diversity. That is the
  blind caption's collapse onto one look (grassland under heavy skies), measured.
- **The current model's FID is flattering**: it was trained on all of LHQ, including these
  reference images, and is scored at its own resolution while SANA's detail is thrown away.
- So the fine-tune has a clear job: move SANA onto the LHQ distribution (FID, diversity) while
  keeping its aesthetic and clean-frame rate. Both metrics pull in a useful direction.
- **For M2**: keep the 2,000 reference images out of the fine-tuning set, so FID is against
  held-out images. The DDPM's 52 is then a hard bar (it saw them). A realistic target is
  FID ≤ 60 with aesthetic ≥ 5.9 and LPIPS diversity ≥ 0.67.
- No memorisation in either model (SSCD nearest neighbour ≤ 0.40 against 8,572 LHQ images, ~10 %
  of LHQ; the copy threshold is 0.75).
- Sampling cost on MPS in PyTorch: current model 2.7 s/image, SANA 2.5 s/image (batch 4, CFG).

**Open after M0**
- Blind A/B page (current model vs zero-shot SANA, 8 pairs) built with
  `training/eval/review_page.py`; not yet reviewed.
- Decoder in fp16 (~370 ms measured, but overflowing) needs the overflowing norms rewritten;
  weights could also be stored 8-bit with fp32 compute. Optional.
- Resolution: 1344×768 vs 1024×576 is a speed choice (2.4 vs 4.1 s in PyTorch); in Core ML the
  transformer at 1344×768 is already fast, so **1344×768 native is the default**.

## M1 results (2026-12-17)

**Ingest** (`training/data/lhq_ingest.py`): the 4 full-resolution archives (166 GB, Yandex Disk,
~15–23 MB/s, ~3 h) were read straight from the zips one at a time and deleted after. Kept
**79,971** commercially usable images (64,669 Unsplash, 14,099 CC BY, 1,203 public domain);
dropped all 10,029 CC BY-NC. Stored as JPEG q95, short side capped at 1024 (34 GB). Most LHQ
images are exactly 1024 on the short side; 2,238 are smaller and are dropped.

**Curation** (`training/data/curate.py`, `ocr.py`), from 79,971 to **30,000**:

| Removed by (first reason) | Images | Note |
|---|---|---|
| Held-out FID reference | 1,806 | the 2,000 M0 reference images (the rest were NC) |
| Short side < 1024 | 2,238 | |
| Monochrome (mean saturation < 0.03) | 1,835 | 0.08 would also remove colour fog and snow |
| Zero-shot CLIP person / vehicle / building / non-photo | 419 / 1,062 / 525 / 51 | "vehicle" is mostly empty roads |
| Zero-shot text (p > 0.6) | 317 | below ~0.6 it fires on plain seascapes |
| Apple Vision OCR (text ≥ 3 chars, conf ≥ 0.5) | 308 | corner watermarks, date stamps, signs |
| Near-duplicate (CLIP cosine ≥ 0.97) | 4,745 | at 0.95 they are different photos of the same place |
| Aesthetic floor, per biome | 36,665 | floors 5.24 (fields) to 5.62 (waterfall) |

- Mask R-CNN scores in LHQ never exceed 0.25 (already filtered by the authors): no effect.
- The "degenerate" check (mean |Laplacian| < 4) is for model outputs only: on real photos it
  removes sunsets, fog and night skies.
- A single global aesthetic floor skewed the set (mountains ×1.37, waterfalls ×1.5; coast ×0.64,
  fields ×0.62, forest ×0.74). The per-biome floor keeps each biome's share and costs only
  0.02 in mean aesthetic (5.73 vs 5.75).
- Selected set: mean LAION aesthetic 5.73 (LHQ overall 5.35); 27,482 Unsplash, 2,240 CC BY,
  278 public domain. `ATTRIBUTION.md` (repo root) lists all 30,000.

**Tags and captions**: zero-shot CLIP over the mood vocabulary (time / biome / weather / season,
tag kept if its group softmax ≥ 0.5). Caption = "a landscape photograph" + tags, e.g.
"a landscape photograph, golden hour, mountains, misty, autumn"; 857 unique captions, 4–13
Gemma tokens, encoded exactly as `SanaPipeline` does (complex human instruction, verified
bit-identical) into `build/lhq/captions.pt`. Tags are not hand spot-checked yet.

**Latents** (`training/data/precompute.py`): nearest SANA 1024 aspect bucket (cover-resize +
centre crop), DC-AE encoder in fp32 on MPS, image + horizontal flip, fp16
`[2, 32, H/32, W/32]` × scaling factor. 1.15 s per image (bf16 is slower here and 2 % off),
so ~9.5 h for 30k; ~2.3 GB. Reconstruction 24.4 dB PSNR (normal for f32 DC-AE).

All of it is rerunnable with `training/data/run_m1.sh` (each step is incremental).

## Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | **Eval harness, baselines, Mac feasibility** — done (A/B review pending), see M0 results | `training/eval/`: clean-fid FID/KID, aesthetic score, degenerate and people/text rates, LPIPS diversity, nearest-neighbour memorisation check, side-by-side A/B review page. Two baselines measured: the current model, and **zero-shot base SANA** with landscape prompts. **Base SANA transformer + DC-AE decoder converted to Core ML on the M5 Max**: speed at 1024×576, parity, size after palettisation. This de-risks the Mac side before any training. Runs on this Mac (MPS) |
| M1 | **Data** — done except latents (running) and the tag spot-check, see M1 results | Licence-filtered, curated, tagged set; captions; DC-AE latents and Gemma embeddings precomputed; `ATTRIBUTION.md` |
| M2 | **Fine-tune** | Pilot run, then main run; best checkpoint beats both baselines on FID, aesthetic and A/B; no memorisation hits |
| M3 | **Guidance-free** | Guidance distilled (or guidance 1 shown good enough); unconditional embedding packaged; optional mood embeddings |
| M4 | **Core ML and MirageKit** | SANA transformer (enumerated bucket shapes) + DC-AE decoder + one ESRGAN 4× pass → 4K. Flow-matching scheduler in Swift; parity ≥ 35 dB; palettised; ≤ 3 s for 4K on M5 Max |
| M2b | **Morph prototype** (for app morph transitions, see `docs/macos-app-plan.md`) | After M2, on the chosen checkpoint: 48-frame slerp morph between two seeds (plus one with mood-embedding lerp), guidance 1, saved as MP4; check smoothness and where it jumps. No GPU use while M2 trains |
| M5 | *Optional:* few-step | Only if M4 misses the speed target: distil the fine-tuned model, or try fine-tuning **SANA-Sprint 0.6B** (Apache-2.0, 1–4 steps) |

Then Phase 4 of `docs/macos-app-plan.md` resumes, with a mood picker added.

## Licence and release checklist

- [ ] Apache-2.0 compliance for SANA: ship the licence and NVIDIA's notices, and state that the weights were modified.
- [ ] Resolve the cards' **"intended for research purposes only"** statement (it conflicts with
      the Apache-2.0 tag): ask NVIDIA or get legal review before any commercial release.
- [ ] Read the Gemma Terms of Use and Prohibited Use Policy; decide whether shipping precomputed
      embeddings is fine or whether learned embeddings are needed.
- [ ] DC-AE: include the MIT notice.
- [ ] Training data: commercially usable LHQ subset only; `ATTRIBUTION.md` shipped.
- [ ] The current v1 model (trained on all of LHQ, including NC images): decide whether it may ship meanwhile.

## Risks

- **Cluster access**: on 2026-12-16 the login node refused the `gpu_cluster` key (pi3b jump is
  fine). No longer blocking: M0–M2 can run on the Mac Studio with LoRA (see above); the
  cluster is only needed for long full fine-tunes.
- **Core ML conversion of SANA**: done in M0 (fp16-safe attention, `movedim` lowering). The
  fine-tuned model must be converted the same way; the parity check guards it.
- **DC-AE decoder on Mac**: 632 ms in fp32 as 6 chunks, because of an MPSGraph fusion crash and
  fp16 overflow. A future macOS could change either, so the chunked fp32 path stays the tested
  one.
- **Zero-shot SANA is already good** at guidance 2–4.5: the fine-tune is mainly about making it
  blind and guidance-free without losing variety, plus photorealism and no people/text.
- **Over-specialising**: too long a fine-tune collapses diversity. LPIPS diversity is tracked
  per checkpoint.
- **Licences**: see the checklist; the "research only" line is the main open item.
