"""Convert the mirage UNet and ESRGAN to Core ML .mlpackage files.

    uv run --group convert python -m tools.convert_coreml [-o build/coreml] [--precision fp16|fp32]

Outputs:
    MirageUNet.mlpackage    sample[1,3,H,W] (enumerated canvases) + timestep[1] → noise
    MirageESRGAN.mlpackage  image[1,3,256,256] in [0,1] → image[1,3,1024,1024]
    scheduler_config.json   DDPM scheduler config (MirageKit builds DPM-Solver++ from it)
    manifest.json           shapes, tile geometry, precision
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import coremltools as ct
import torch

from mirage._upscaler import load_esrgan
from tools.coreml_common import SCALE, TILE, TILE_CORE, TILE_PAD, UNetWrapper, unet_shapes

MODEL_ID = "crab27/ddpm-landscape"


def _patch_int_cast() -> None:
    """coremltools 9.0 + torch ≥2.8: `int` on a folded 1-element array calls
    int(ndarray), which NumPy 2 rejects. Re-register the op using .item()."""
    import numpy as np
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch import ops
    from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op

    @register_torch_op(torch_alias=["int"], override=True)
    def _int(context, node):
        x = ops._get_inputs(context, node, expected=1)[0]
        if x.can_be_folded_to_const():
            res = mb.const(val=np.int32(np.asarray(x.val).item()), name=node.name)
        else:
            if len(x.shape) > 0:
                x = mb.squeeze(x=x, name=node.name + "_item")
            res = mb.cast(x=x, dtype="int32", name=node.name)
        context.add(res, node.name)


_patch_int_cast()


def convert_unet(out: Path, precision: ct.precision) -> list[tuple[int, int]]:
    from diffusers import DDPMPipeline

    pipe = DDPMPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model = UNetWrapper(pipe.unet).eval()
    shapes = unet_shapes()
    h0, w0 = 256, 448
    example = (torch.randn(1, 3, h0, w0), torch.tensor([500.0]))
    with torch.no_grad():
        traced = torch.jit.trace(model, example)

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType("sample", shape=ct.EnumeratedShapes(
                shapes=[(1, 3, h, w) for h, w in shapes], default=(1, 3, h0, w0))),
            ct.TensorType("timestep", shape=(1,)),
        ],
        outputs=[ct.TensorType("noise_pred")],
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.short_description = "Mirage landscape DDPM UNet (noise prediction)"
    mlmodel.save(str(out / "MirageUNet.mlpackage"))
    pipe.scheduler.save_config(str(out))  # → scheduler_config.json
    return shapes


def convert_esrgan(out: Path, precision: ct.precision) -> None:
    model = load_esrgan(torch.device("cpu")).float().eval()
    example = torch.rand(1, 3, TILE, TILE)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType("image", shape=(1, 3, TILE, TILE))],
        outputs=[ct.TensorType("upscaled")],
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.short_description = "Real-ESRGAN general x4v3 (DNI 0.5), fixed 256px tile"
    mlmodel.save(str(out / "MirageESRGAN.mlpackage"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", default="build/coreml")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--only", choices=["unet", "esrgan"])
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    precision = ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32

    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({"model_id": MODEL_ID, "precision": args.precision})

    if args.only in (None, "unet"):
        print("Converting UNet …")
        manifest["unet_shapes_hw"] = convert_unet(out, precision)
    if args.only in (None, "esrgan"):
        print("Converting ESRGAN …")
        convert_esrgan(out, precision)
        manifest["esrgan"] = {"tile": TILE, "tile_core": TILE_CORE,
                              "tile_pad": TILE_PAD, "scale": SCALE}

    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote Core ML models to {out}/")


if __name__ == "__main__":
    main()
