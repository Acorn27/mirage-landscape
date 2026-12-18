"""M0 feasibility: SANA-600M transformer + DC-AE decoder on Core ML.

    uv run --group convert --group training python -m tools.convert_sana_coreml convert [--sizes 1344x768,1024x576]
    uv run --group convert --group training python -m tools.convert_sana_coreml check   [--size 1344x768]

convert: one fixed-shape fp16 mlpackage per latent size for the transformer
         (latent, timestep, 300-token caption + mask → velocity) and for the decoder
         (latent → RGB in [-1, 1]); also a 6-bit palettised transformer.
check:   parity vs PyTorch fp32 (single calls, a full 20-step CFG trajectory and the
         decoder), and timing per compute unit.
Outputs go to build/coreml-sana/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn

from tools.convert_coreml import _patch_int_cast  # noqa: F401  (registers the int-cast fix)



def _register_movedim() -> None:
    """coremltools 9.0 has no `movedim` converter (used by DC-AE's attention).
    It is a pure axis permutation, so lower it to `transpose`."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch import ops
    from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op

    @register_torch_op(override=True)
    def movedim(context, node):
        x, src, dst = ops._get_inputs(context, node, expected=3)
        rank = x.rank
        src = [int(v) % rank for v in np.atleast_1d(src.val)]
        dst = [int(v) % rank for v in np.atleast_1d(dst.val)]
        order = [d for d in range(rank) if d not in src]
        for d, s_ in sorted(zip(dst, src)):
            order.insert(d, s_)
        context.add(mb.transpose(x=x, perm=order, name=node.name), node.name)


_register_movedim()

MODEL = "Efficient-Large-Model/Sana_600M_1024px_diffusers"
OUT = Path("build/coreml-sana")
CAPTION_TOKENS = 300
CAPTION_DIM = 2304
PROMPT = "a photograph of a misty alpine lake at sunrise, autumn"


def parse_size(s: str) -> tuple[int, int]:
    w, h = (int(v) for v in s.split("x"))
    return w, h


class TransformerWrapper(nn.Module):
    def __init__(self, t: nn.Module) -> None:
        super().__init__()
        self.t = t

    def forward(self, latent, timestep, caption, caption_mask):
        return self.t(latent, encoder_hidden_states=caption, encoder_attention_mask=caption_mask,
                      timestep=timestep, return_dict=False)[0]


class _DecoderHead(nn.Module):
    def __init__(self, vae: nn.Module) -> None:
        super().__init__()
        self.d, self.scale = vae.decoder, float(vae.config.scaling_factor)

    def forward(self, h):
        h = h / self.scale
        if self.d.in_shortcut:
            x = h.repeat_interleave(self.d.in_shortcut_repeats, dim=1,
                                    output_size=h.shape[1] * self.d.in_shortcut_repeats)
            return self.d.conv_in(h) + x
        return self.d.conv_in(h)


class _DecoderTail(nn.Module):
    def __init__(self, vae: nn.Module) -> None:
        super().__init__()
        self.d = vae.decoder

    def forward(self, h):
        h = self.d.norm_out(h.movedim(1, -1)).movedim(-1, 1)
        return self.d.conv_out(self.d.conv_act(h))


def decoder_chunks(vae: nn.Module) -> list[nn.Module]:
    """DC-AE decoder split after every upsampling block.

    As one graph, the GPU (MPSGraph, macOS 27) aborts with "Failed to stich function" when
    an upsampling block is followed by a full EfficientViT block. Each piece alone is fine,
    so the decoder ships as consecutive chunks: latent → chunk0 → … → chunkN → image."""
    from diffusers.models.autoencoders.autoencoder_dc import DCUpBlock2d
    seq = [_DecoderHead(vae)] + [b for ub in reversed(vae.decoder.up_blocks) for b in ub] + [_DecoderTail(vae)]
    chunks: list[list[nn.Module]] = [[]]
    for m in seq:
        chunks[-1].append(m)
        if isinstance(m, DCUpBlock2d):
            chunks.append([])
    return [nn.Sequential(*c).eval() for c in chunks]


def decoder_paths(size: str) -> list[Path]:
    return sorted(OUT.glob(f"DCAEDecoder_{size}_*.mlpackage"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def coreml_decode(models, latent: np.ndarray) -> np.ndarray:
    h = latent.astype(np.float32)
    for m in models:
        h = m.predict({"x": h})["y"]
    return h


# fp16-safe linear attention, used for conversion only.
#
# diffusers computes SANA's ReLU linear attention as (V Kᵀ Q) / (1 Kᵀ Q + 1e-15). In an fp16
# Core ML program the 1e-15 constant becomes 0 (rows whose ReLU features are all zero then give
# 0/0 = NaN), and the token sums can overflow fp16. Dividing the keys by the token count N
# cancels in the ratio and keeps both sums O(1); 1e-4 is a representable eps. The function is
# otherwise identical (checked against the stock model in `check`).
SAFE_EPS = 1e-4


class SafeSanaLinearAttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None):
        import torch.nn.functional as F
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        query = query.transpose(1, 2).unflatten(1, (attn.heads, -1))                  # B H D N
        key = key.transpose(1, 2).unflatten(1, (attn.heads, -1)).transpose(2, 3)      # B H N D
        value = value.transpose(1, 2).unflatten(1, (attn.heads, -1))                  # B H D N
        query = F.relu(query)
        key = F.relu(key) / key.shape[2]
        value = F.pad(value, (0, 0, 0, 1), mode="constant", value=1.0)
        hidden_states = torch.matmul(torch.matmul(value, key), query)
        hidden_states = hidden_states[:, :, :-1] / (hidden_states[:, :, -1:] + SAFE_EPS)
        hidden_states = hidden_states.flatten(1, 2).transpose(1, 2)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


def _safe_dcae_linear_attention(self, query, key, value):
    # DC-AE's SanaMultiscaleLinearAttention.apply_linear_attention; tensors are B H D N.
    import torch.nn.functional as F
    value = F.pad(value, (0, 0, 0, 1), mode="constant", value=1)
    key = key / key.shape[-1]
    hidden_states = torch.matmul(torch.matmul(value, key.transpose(-1, -2)), query)
    return hidden_states[:, :, :-1] / (hidden_states[:, :, -1:] + SAFE_EPS)


def load_transformer(safe: bool = False):
    from diffusers import SanaTransformer2DModel
    from diffusers.models.attention_processor import SanaLinearAttnProcessor2_0
    m = SanaTransformer2DModel.from_pretrained(MODEL, subfolder="transformer",
                                               torch_dtype=torch.float32).eval()
    if safe:
        for mod in m.modules():
            if isinstance(getattr(mod, "processor", None), SanaLinearAttnProcessor2_0):
                mod.processor = SafeSanaLinearAttnProcessor()
    return m


def load_vae(safe: bool = False):
    from diffusers import AutoencoderDC
    from diffusers.models.attention_processor import SanaMultiscaleLinearAttention
    m = AutoencoderDC.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32).eval()
    if safe:
        for mod in m.modules():
            if isinstance(mod, SanaMultiscaleLinearAttention):
                mod.apply_linear_attention = _safe_dcae_linear_attention.__get__(mod)
    return m


def fp16_keep_attention_fp32():
    """fp16 everywhere except plain matmuls (the linear-attention token sums)."""
    return ct.transform.FP16ComputePrecision(op_selector=lambda op: op.op_type != "matmul")


def convert(sizes: list[str], palettize: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr = TransformerWrapper(load_transformer(safe=True))
    chunks = decoder_chunks(load_vae(safe=True))
    report = {}
    for s in sizes:
        w, h = parse_size(s)
        lh, lw = h // 32, w // 32
        ex = (torch.randn(1, 32, lh, lw), torch.tensor([500.0]),
              torch.randn(1, CAPTION_TOKENS, CAPTION_DIM), torch.ones(1, CAPTION_TOKENS))
        tr_path = OUT / f"SanaTransformer_{s}.mlpackage"
        t0 = time.time()
        if tr_path.exists():
            ml = ct.models.MLModel(str(tr_path), skip_model_load=True)
            print(f"transformer {s}: exists, reusing", flush=True)
        else:
          with torch.no_grad():
            traced = torch.jit.trace(tr, ex, check_trace=False)
          ml = ct.convert(
            traced,
            inputs=[ct.TensorType("latent", shape=(1, 32, lh, lw)),
                    ct.TensorType("timestep", shape=(1,)),
                    ct.TensorType("caption", shape=(1, CAPTION_TOKENS, CAPTION_DIM)),
                    ct.TensorType("caption_mask", shape=(1, CAPTION_TOKENS))],
            outputs=[ct.TensorType("velocity")],
            convert_to="mlprogram", compute_precision=fp16_keep_attention_fp32(),
            minimum_deployment_target=ct.target.macOS15)
          ml.save(str(tr_path))
          report[f"transformer_{s}_convert_s"] = round(time.time() - t0, 1)
          print(f"transformer {s}: converted in {report[f'transformer_{s}_convert_s']}s", flush=True)

        if palettize and not (OUT / f"SanaTransformer_{s}_pal6.mlpackage").exists():
            t0 = time.time()
            cfg = ct.optimize.coreml.OptimizationConfig(
                global_config=ct.optimize.coreml.OpPalettizerConfig(mode="kmeans", nbits=6))
            pal = ct.optimize.coreml.palettize_weights(ml, cfg)
            pal.save(str(OUT / f"SanaTransformer_{s}_pal6.mlpackage"))
            print(f"transformer {s}: palettised in {time.time() - t0:.0f}s", flush=True)

        if decoder_paths(s):
            continue
        # fp32: in fp16 the decoder's RMSNorm sums of squares overflow (activations reach ~4e3)
        # and keeping only the reductions in fp32 is not honoured on the GPU. 893 ms at 1344x768.
        t0 = time.time()
        x = torch.randn(1, 32, lh, lw)
        for i, chunk in enumerate(chunks):
            with torch.no_grad():
                traced = torch.jit.trace(chunk, (x,), check_trace=False)
                y = chunk(x)
            ml = ct.convert(traced, inputs=[ct.TensorType("x", shape=tuple(x.shape))],
                            outputs=[ct.TensorType("y")], convert_to="mlprogram",
                            compute_precision=ct.precision.FLOAT32,
                            minimum_deployment_target=ct.target.macOS15)
            ml.save(str(OUT / f"DCAEDecoder_{s}_{i}.mlpackage"))
            x = y
        print(f"decoder {s}: {len(chunks)} chunks converted in {time.time() - t0:.0f}s", flush=True)
    (OUT / "convert_report.json").write_text(json.dumps(report, indent=2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def to_u8(img: np.ndarray) -> np.ndarray:
    return ((np.clip(img[0], -1, 1) / 2 + 0.5).transpose(1, 2, 0) * 255).round().astype(np.uint8)


def caption_embeddings(device: str) -> dict[str, np.ndarray]:
    """Gemma embeddings (with SANA's CHI prefix) for PROMPT and the empty negative."""
    cache = OUT / "caption_embeddings.npz"
    if cache.exists():
        return dict(np.load(cache))
    from diffusers import SanaPipeline
    pipe = SanaPipeline.from_pretrained(MODEL, transformer=None, vae=None, torch_dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        pe, pm, ne, nm = pipe.encode_prompt(PROMPT, do_classifier_free_guidance=True, negative_prompt="",
                                            device=device, max_sequence_length=CAPTION_TOKENS)
    d = {k: v.float().cpu().numpy() for k, v in
         {"cond": pe, "cond_mask": pm, "uncond": ne, "uncond_mask": nm}.items()}
    np.savez(cache, **d)
    del pipe
    return d


def check(size: str, steps: int, cfg: float, units: list[str]) -> None:
    from diffusers import FlowMatchEulerDiscreteScheduler

    w, h = parse_size(size)
    lh, lw = h // 32, w // 32
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    emb = caption_embeddings(dev)
    print(f"caption tokens used: cond {int(emb['cond_mask'].sum())}, uncond {int(emb['uncond_mask'].sum())}")

    tr = load_transformer()
    ml_tr = ct.models.MLModel(str(OUT / f"SanaTransformer_{size}.mlpackage"),
                              compute_units=ct.ComputeUnit.CPU_AND_GPU)

    def torch_v(x, t, which):
        with torch.no_grad():
            return tr(torch.from_numpy(x), encoder_hidden_states=torch.from_numpy(emb[which]),
                      encoder_attention_mask=torch.from_numpy(emb[which + "_mask"]),
                      timestep=torch.tensor([float(t)]), return_dict=False)[0].numpy()

    def ml_v(model, x, t, which):
        return model.predict({"latent": x.astype(np.float32), "timestep": np.array([float(t)], np.float32),
                              "caption": emb[which].astype(np.float32),
                              "caption_mask": emb[which + "_mask"].astype(np.float32)})["velocity"]

    rng = np.random.default_rng(0)
    print("single-call velocity error (relative L2):")
    for t in (999, 500, 50):
        x = rng.standard_normal((1, 32, lh, lw)).astype(np.float32)
        a, b = torch_v(x, t, "cond"), ml_v(ml_tr, x, t, "cond")
        print(f"  t={t}: {np.linalg.norm(a - b) / np.linalg.norm(a):.4f}")

    # Full trajectory with flow-matching Euler (shift 3), CFG. (The repo's DPM-Solver
    # config produces blown-out images with diffusers 0.37.)
    def trajectory(pred) -> np.ndarray:
        sched = FlowMatchEulerDiscreteScheduler(shift=3.0)
        sched.set_timesteps(steps)
        x = torch.from_numpy(rng_traj.standard_normal((1, 32, lh, lw)).astype(np.float32))
        for t in sched.timesteps:
            vc = pred(x.numpy(), t.item(), "cond")
            vu = pred(x.numpy(), t.item(), "uncond")
            v = torch.from_numpy(vu + cfg * (vc - vu))
            x = sched.step(v, t, x).prev_sample
        return x.numpy()

    vae = load_vae()
    def decode(lat):
        with torch.no_grad():
            return vae.decode(torch.from_numpy(lat) / vae.config.scaling_factor, return_dict=False)[0].numpy()

    rng_traj = np.random.default_rng(1)
    t0 = time.time(); lat_ref = trajectory(torch_v); t_ref = time.time() - t0
    rng_traj = np.random.default_rng(1)
    t0 = time.time(); lat_ml = trajectory(lambda x, t, k: ml_v(ml_tr, x, t, k)); t_ml = time.time() - t0
    img_ref, img_ml = to_u8(decode(lat_ref)), to_u8(decode(lat_ml))
    from PIL import Image
    Image.fromarray(img_ref).save(OUT / f"check_{size}_torch.png")
    Image.fromarray(img_ml).save(OUT / f"check_{size}_coreml.png")
    print(f"20-step CFG trajectory, decoded with PyTorch: PSNR {psnr(img_ref, img_ml):.2f} dB "
          f"(torch CPU {t_ref:.0f}s, Core ML {t_ml:.1f}s)")

    pal_path = OUT / f"SanaTransformer_{size}_pal6.mlpackage"
    if pal_path.exists():
        ml_pal = ct.models.MLModel(str(pal_path), compute_units=ct.ComputeUnit.CPU_AND_GPU)
        rng_traj = np.random.default_rng(1)
        lat_pal = trajectory(lambda x, t, k: ml_v(ml_pal, x, t, k))
        img_pal = to_u8(decode(lat_pal))
        print(f"6-bit palettised trajectory: PSNR vs fp32 {psnr(img_ref, img_pal):.2f} dB")
        from PIL import Image
        Image.fromarray(img_pal).save(OUT / f"check_{size}_pal6.png")

    dec_models = [ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_GPU) for p in decoder_paths(size)]
    img_dec = to_u8(coreml_decode(dec_models, lat_ref))
    print(f"DC-AE decoder ({len(dec_models)} chunks): PSNR vs PyTorch fp32 {psnr(img_ref, img_dec):.2f} dB")

    print("timing (median of 5 after warm-up):")
    x = rng.standard_normal((1, 32, lh, lw)).astype(np.float32)
    for name in units:
        unit = getattr(ct.ComputeUnit, name)
        row = []
        for label, path in (
            ("transformer", f"SanaTransformer_{size}.mlpackage"),
            ("transformer-pal6", f"SanaTransformer_{size}_pal6.mlpackage"),
            ("decoder", None),
        ):
            if path is not None and not (OUT / path).exists():
                continue
            if path is None and name == "CPU_AND_NE":
                continue            # fp32 decoder: the Neural Engine cannot run it
            t0 = time.time()
            if path is None:
                ms = [ct.models.MLModel(str(p), compute_units=unit) for p in decoder_paths(size)]
                call = lambda ms=ms: coreml_decode(ms, lat_ref)
            else:
                m = ct.models.MLModel(str(OUT / path), compute_units=unit)
                call = lambda m=m: ml_v(m, x, 500, "cond")
            load = time.time() - t0
            call()
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); call(); ts.append(time.perf_counter() - t0)
            row.append(f"{label} {np.median(ts) * 1000:7.0f} ms (load {load:4.1f}s)")
        print(f"  {name:12s} " + "  ".join(row), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--sizes", default="1344x768,1024x576")
    c.add_argument("--no-palettize", action="store_true")
    k = sub.add_parser("check")
    k.add_argument("--size", default="1344x768")
    k.add_argument("--steps", type=int, default=20)
    k.add_argument("--cfg", type=float, default=4.5)
    k.add_argument("--units", default="CPU_AND_GPU,ALL,CPU_AND_NE")
    args = ap.parse_args()
    if args.cmd == "convert":
        convert(args.sizes.split(","), not args.no_palettize)
    else:
        check(args.size, args.steps, args.cfg, args.units.split(","))


if __name__ == "__main__":
    main()
