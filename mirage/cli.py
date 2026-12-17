import click
from .pipeline import generate
from ._device import best_device, parse_device


@click.command()
@click.option("-o", "--output", default=".", show_default=True, metavar="DIR",
              help="Directory to save generated images.")
@click.option("-n", "--count", default=1, show_default=True,
              help="Number of images to generate.")
@click.option("--steps", default=20, show_default=True,
              help="Denoising steps (fewer = faster, lower quality).")
@click.option("--no-upscale", is_flag=True,
              help="Skip Real-ESRGAN — fast preview at diffusion resolution (256px short side).")
@click.option("--resolution", default="3840x2160", show_default=True, metavar="WxH",
              help="Output resolution.")
@click.option("--seed", default=None, type=int,
              help="Random seed for reproducibility.")
@click.option("--device", default=None, metavar="DEVICE",
              help="Force device: cuda, mps, or cpu (auto-detected by default).")
def main(output, count, steps, no_upscale, resolution, seed, device):
    """Generate AI landscape images using DDPM + Real-ESRGAN."""
    try:
        w, h = (int(v) for v in resolution.lower().split("x"))
    except ValueError:
        raise click.BadParameter(f"must be WxH (e.g. 1920x1080), got: {resolution!r}",
                                 param_hint="--resolution")

    try:
        torch_device = parse_device(device) if device else best_device()
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--device")

    noun = "image" if count == 1 else "images"
    click.echo(f"Generating {count} {noun} at {w}×{h} on {torch_device} …")

    paths = generate(
        output_dir=output,
        count=count,
        steps=steps,
        upscale_4x=not no_upscale,
        width=w,
        height=h,
        seed=seed,
        device=torch_device,
    )

    for p in paths:
        click.echo(f"  saved → {p}")
