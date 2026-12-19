# Mirage for macOS — plan

> **Paused after Phase 3** while the image model is replaced by a fine-tuned SANA-600M: see [model-plan.md](model-plan.md).

A native menu-bar app that generates AI landscape wallpapers on-device and rotates them.

## Architecture (decided)

**SwiftUI menu-bar app + Core ML, no Python at runtime.**

- `crab27/ddpm-landscape` UNet (`UNet2DModel`, blocks 128-128-256-256-512-512) and the
  inlined SRVGGNet ESRGAN are converted to `.mlpackage` with `coremltools`.
- DPM-Solver++ scheduler: our own Swift port of diffusers 0.37 (`Scheduler.swift`), not
  `ml-stable-diffusion`'s: matching `leading` spacing exactly was simpler than adapting theirs.
- The Python package remains the reference implementation, conversion toolchain and CLI.

Target layout:

```
mirage/          Python reference pipeline + CLI (exists)
tools/           convert_coreml.py, parity checks
macos/
  MirageKit/     Swift package: scheduler, UNet, tiled ESRGAN, cover-resize, save
  Mirage/        Xcode app target (menu bar, settings, gallery)
```

## Reference pipeline (Phase 0 — done)

The Core ML port must reproduce this:

1. Sample on a canvas matching the target aspect: short side 256, long side rounded to a
   multiple of 32, ratio capped at 3:1 (`canvas_size`). The UNet is fully convolutional and
   stays coherent at e.g. 448×256 / 416×256.
2. ESRGAN 4×; if still smaller than target, a second 4× pass (sharper than Lanczos 3.75×,
   <1 s on M-series).
3. Centre-crop to exact aspect, Lanczos down to target (`cover_resize`).
4. MPS/CPU run fp32; CUDA fp16.

Measured on M5 Max (MPS, fp32): ~2–3 s sampling (20 steps), <1 s for both ESRGAN passes.

## Core ML results (Phase 1 — done)

```
uv run --group convert python -m tools.convert_coreml       # → build/coreml/ (~26 s)
uv run --group convert python -m tools.parity_coreml --bench # ~13 min (CPU fp32 reference)
```

- **Models** (fp16 mlprogram, macOS 14+): `MirageUNet.mlpackage` 217 MB with enumerated
  canvases (`tools/coreml_common.py: unet_shapes()`, landscape + portrait for 16:9, 16:10,
  3:2, 4:3, 21:9, 32:9, 1:1); `MirageESRGAN.mlpackage` 2.4 MB, fixed 256→1024 tile.
- **ESRGAN tiling contract**: 224 px core + 16 px reflect-padded context per side;
  `tiled_upscale()` in `tools/coreml_common.py` is the reference MirageKit must mirror.
- **Parity** (same noise, 20-step DPM-Solver++, final 8-bit image vs PyTorch fp32):
  UNet 36.2–40.7 dB across 448×256, 416×256, 256×448, 256×256 × 3 seeds;
  ESRGAN 41.7 dB. Visually identical.
- **Speed on M5 Max** (UNet one call at 448×256 / ESRGAN one tile):

  | Compute units | UNet | ESRGAN |
  |---|---|---|
  | CPU_AND_GPU | **61 ms** | 6.0 ms |
  | ALL | 2098 ms | **5.7 ms** |
  | CPU_AND_NE | 1959 ms | 14.8 ms |
  | CPU_ONLY | 442 ms | 64 ms |

  → MirageKit loads the **UNet with `.cpuAndGPU`** (~1.2 s for 20 steps) and ESRGAN with
  `.all`. The UNet runs badly on the Neural Engine (it probably falls back to the CPU
  part-way through); worth looking at later (split attention, fixed shapes) to save power.
- Converter patches coremltools 9.0's `int` cast for torch 2.11 / NumPy 2 (`_patch_int_cast`).

## MirageKit (Phase 2 — done)

`macos/MirageKit`: a SwiftPM package with no dependencies, macOS 14+.

| File | Role |
|---|---|
| `Scheduler.swift` | DPM-Solver++ 2M, matches diffusers' timesteps/sigmas exactly and its trajectory to 1e-6 relative |
| `Canvas.swift` | `canvas_size()` / cover-crop geometry |
| `Upscaler.swift` | fixed-tile ESRGAN stitching (mirror of `tiled_upscale()`) |
| `RGBAImage.swift` | 8-bit image, vImage Lanczos cover-resize, PNG/HEIC writing |
| `CoreMLSupport.swift` | compile-once model cache (`~/Library/Caches/Mirage/CompiledModels`), MLMultiArray I/O (handles fp16 + padded strides) |
| `GaussianNoise.swift` | seeded xoshiro256** + Box–Muller (seeds don't match PyTorch's) |
| `WallpaperGenerator.swift` | `actor`; `generate(width:height:seed:options:progress:)` |
| `MirageCLI` | `mirage-kit --models build/coreml -o out.png --seed 1` |

```
uv run --group convert python -m tools.export_fixtures   # Python reference data (~30 s)
cd macos/MirageKit && swift test -c release              # 13 tests, ~8 s
swift run -c release mirage-kit --models ../../build/coreml -o /tmp/w.png
```

- **Parity vs PyTorch**: UNet trajectory 46.0 dB, ESRGAN 41.6 dB, vImage vs PIL Lanczos 51.4 dB.
- **Speed (M5 Max)**: 4K in 1.6 s (denoise 1.16 s, 2× ESRGAN 0.37 s, resize 0.06 s), PNG
  save 0.3 s. Models load in 2.1 s the first time (compiling), then 0.18 s. The first run at a new
  canvas shape takes about 2 s extra while the GPU compiles for it, so the app should warm up its displays' shapes at launch.
- Builds with the Command Line Tools alone (`swift test`); the app needs Xcode selected
  (`sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`).

## Menu-bar app (Phase 3 — done)

`macos/Mirage.xcodeproj` (hand-written; Xcode 16+ synchronized `Mirage/` folder, local
`MirageKit` package). Menu-bar only (`LSUIElement`), not sandboxed, hardened runtime,
ad-hoc signed for now.

```
cd macos && xcodebuild -project Mirage.xcodeproj -scheme Mirage -configuration Release \
  -derivedDataPath ../build/xcode build
../build/xcode/Build/Products/Release/Mirage.app/Contents/MacOS/Mirage --self-test
open ../build/xcode/Build/Products/Release/Mirage.app
```

| File | Role |
|---|---|
| `MirageApp.swift` | `MenuBarExtra` (menu style) + `Settings` scene; `AppDelegate` owns the model |
| `AppModel.swift` | loads models, warms up display canvases, `generateNow()`, `--self-test` |
| `Display.swift` | each `NSScreen`'s native panel resolution (largest `CGDisplayMode`) |
| `WallpaperStore.swift` | `~/Library/Application Support/Mirage/Wallpapers`, unique names, prune to last N |
| `MenuContent.swift` | status · New Wallpaper ⌘N · Show in Finder · Copy Seed · Settings… · Quit |
| `SettingsView.swift` | quality (10/20/30 steps), same image on all displays, HEIC/PNG, keep N, launch at login |
| `Scripts/embed-models.sh` | build phase: `coremlcompiler` → `Resources/Models/*.mlmodelc` (app 220 MB) |

- One image per distinct display resolution; same seed across displays by default.
- `--self-test` generates for every connected display without touching the wallpaper and
  prints timings (1920×1080: 2.0 s after a 5 s load + warm-up).
- Known limits: `setDesktopImageURL` only changes the **current Space**; launch at login
  may refuse under ad-hoc signing (needs a real Developer ID, Phase 5).

## Features

- **Menu bar**: Generate now · Next wallpaper · Favourite · Open gallery · Preferences.
- **Per-display**: read each `NSScreen` pixel size × backing scale, generate to exact size,
  apply via `NSWorkspace.setDesktopImageURL(_:for:options:)`.
- **Rotation**: off / hourly / daily / on wake. Pre-generated queue so switching is instant.
  Generate at background QoS, only on AC or above a battery threshold.
- **Quality gate**: reject near-flat samples (low pixel variance) — unconditional DDPM
  occasionally produces a blank gradient.
- **Gallery**: history grid, favourites, seed shown per image (regenerate), delete, export.
- **Preferences**: quality preset (steps), launch at login (`SMAppService`), storage
  location, disk cap.
- **Polish**: app icon, first-run onboarding ("everything runs on this Mac"),
  notifications, light/dark.
- **Morph transitions** (planned, after Phase 5; needs the SANA model): instead of a hard
  switch, the wallpaper morphs from the current landscape into the next one. See below.

### Morph transitions (planned)

The SANA sampler is deterministic (noise → image), so interpolating between the starting
noise of image A and image B, and sampling each in-between point, gives a real morph (hills
rise into mountains, light shifts), not a crossfade. The mood embedding can be interpolated
at the same time.

- **Frames**: noise is interpolated with slerp (keeps the noise norm; plain lerp gives washed-out
  middle frames); embeddings with lerp. Every frame is a full generation, so a 10 s transition
  is too many generations to sample all of them. Plan: 12–24 true keyframes, denser where
  consecutive keyframes differ most (LPIPS between neighbours), then in-between frames from a
  frame-interpolation model (RIFE or similar, on Core ML).
- **Pre-rendered**: while the current wallpaper is shown, the next transition is rendered at
  background QoS (AC power or battery threshold, like the queue), upscaled, and encoded to a
  short HEVC clip. Playback is free; nothing is generated at switch time.
- **Display**: macOS has no public animated-wallpaper API, and calling `setDesktopImageURL` per
  frame is slow and flickers. A borderless, click-through window per screen at desktop level
  (below icons) plays the clip with `AVPlayer`; at the end the last frame is set as the real
  wallpaper and the window is hidden. Respect Low Power Mode and "Reduce motion" (fall back to
  a hard switch).
- **Settings**: transitions on/off, duration (5–30 s), mood drift on/off.
- **Prototype first** (Python, after M2): a 48-frame slerp morph between two seeds from the
  final checkpoint, saved as MP4, to judge smoothness before any Swift work.

## Phases

| # | Deliverable | Done when |
|---|---|---|
| 0 | Quality fixes in Python | ✅ aspect-matched canvas, 2× ESRGAN, cover crop, MPS fp32 |
| 1 | Core ML conversion | ✅ `tools/convert_coreml.py` + `tools/parity_coreml.py`; all shapes > 36 dB |
| 2 | `MirageKit` | ✅ `macos/MirageKit`; 4K in 1.6 s; 13 tests incl. PyTorch parity |
| 3 | Menu-bar MVP | ✅ `macos/Mirage.xcodeproj`; generates per display, Settings, launch at login |
| 4 | Rotation + gallery | Scheduler, queue, history, favourites, quality gate |
| 5 | Ship | Signing, notarization, DMG, Sparkle updates, README |
| 6 | Morph transitions | Pre-rendered keyframe morph + in-betweens, desktop-level player window, settings; prototype approved first |

## Risks / open questions

- Detail ceiling: 256px source. Double ESRGAN helps but 5K is still soft up close.
- Core ML with flexible input shapes (`RangeDim`/`EnumeratedShapes`) — may need one
  model per canvas shape; enumerate common aspects (16:9, 16:10, 3:2, 21:9, portrait).
- Bundle models in the app (~150 MB fp16) vs download on first run.
- Morph transitions: noise interpolation can jump abruptly between keyframes with few sampling
  steps (needs denser keyframes there); rendering cost per transition (keyframes × generation
  time) must be measured on Core ML; a desktop-level window must behave with Spaces, Mission
  Control, multiple displays and full-screen apps.
