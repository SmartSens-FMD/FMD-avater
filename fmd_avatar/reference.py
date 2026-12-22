"""Prepare a still image or a 24 fps reference clip for repeated sessions."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .media.vae import encode_wan_latents
from .schedule import FPS, PREFIX_FRAMES, PREFIX_LATENTS


def read_rgb(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}:
        from itertools import islice

        import av

        with av.open(str(path)) as reader:
            if reader.streams.video[0].average_rate != FPS:
                raise ValueError("Use a constant 24 fps reference clip")
            frames = [
                frame.to_ndarray(format="rgb24") for frame in islice(reader.decode(video=0), PREFIX_FRAMES)
            ]
        if len(frames) != PREFIX_FRAMES:
            raise ValueError(f"Reference clip must contain at least {PREFIX_FRAMES} frames")
        return np.stack(frames)
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))[None]


@torch.inference_mode()
def prepare_reference(path: Path, device: torch.device):
    rgb = read_rgb(path)
    _, height, width, _ = rgb.shape
    if height % 2 or width % 2:
        raise ValueError("H.264 requires an even width and height")
    rgb = np.pad(rgb, ((0, 0), (0, -height % 32), (0, -width % 32), (0, 0)), mode="edge")
    pixels = torch.from_numpy(rgb).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    latents = encode_wan_latents(pixels, device).transpose(1, 2).contiguous()
    return {"width": width, "height": height, "latents": latents}


def load_reference(path, device):
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        data = load_file(str(path))
        width, height = data["size"].tolist()
        z = data["latents"]
        if (
            width <= 0
            or height <= 0
            or width % 2
            or height % 2
            or z.ndim != 5
            or z.shape[2] not in (1, PREFIX_LATENTS)
            or z.shape != (1, 48, z.shape[2], 2 * ((height + 31) // 32), 2 * ((width + 31) // 32))
        ):
            raise ValueError(
                "Invalid reference cache dimensions. Rebuild the cache with fmd_avatar.reference for V17."
            )
        return {"width": width, "height": height, "latents": z}
    return prepare_reference(path, device)


if __name__ == "__main__":
    import argparse

    from safetensors.torch import save_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.suffix != ".safetensors" or args.output.exists():
        parser.error("Choose a new .safetensors output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ref = prepare_reference(args.source, torch.device(args.device))
    save_file(
        {"latents": ref["latents"], "size": torch.tensor([ref["width"], ref["height"]])}, str(args.output)
    )
