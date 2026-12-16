from pathlib import Path
import torch

_CACHE = Path.home() / ".cache" / "mirage" / "weights"

_URLS = {
    "realesr-general-x4v3.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
    ),
    "realesr-general-wdn-x4v3.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth"
    ),
}


def get_weight(name: str) -> Path:
    _CACHE.mkdir(parents=True, exist_ok=True)
    dest = _CACHE / name
    if not dest.exists():
        print(f"Downloading {name} …")
        torch.hub.download_url_to_file(_URLS[name], str(dest), progress=True)
    return dest
