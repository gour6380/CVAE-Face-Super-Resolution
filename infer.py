from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from PIL import Image
import torch
from tqdm.auto import tqdm
from torchvision.utils import save_image

from models import CVAE_SR
from train import load_checkpoint, select_device
from transform import denormalize_to_0_1, prepare_condition_from_lr


@dataclass
class InferConfig:
    latent_dim: int = 128
    base_channels: int = 32
    img_size: int = 512
    output_dir: Path = Path("artifacts/vae_sr/inference")
    recursive: bool = True
    supported_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")


def _iter_input_paths(path: Path, recursive: bool, extensions: tuple[str, ...]) -> list[Path]:
    ext = {e.lower() for e in extensions}
    if path.is_file():
        return [path]
    if recursive:
        return sorted([p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in ext])
    return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in ext])


def run_inference(
    cfg: InferConfig,
    checkpoint_path: str | Path,
    input_path_or_dir: str | Path | None = None,
    output_dir: Optional[str | Path] = None,
    input_paths: Sequence[str | Path] | None = None,
) -> list[Path]:
    device = select_device()
    checkpoint_path = Path(checkpoint_path)

    save_dir = Path(output_dir) if output_dir is not None else cfg.output_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    has_path_mode = input_path_or_dir is not None
    has_list_mode = input_paths is not None
    if has_path_mode == has_list_mode:
        raise ValueError("Provide exactly one input source: input_path_or_dir or input_paths")

    if has_path_mode:
        path_source = Path(input_path_or_dir)
        if not path_source.exists():
            raise FileNotFoundError(f"Input does not exist: {path_source}")
        paths = _iter_input_paths(path_source, recursive=cfg.recursive, extensions=cfg.supported_extensions)
    else:
        extensions = {e.lower() for e in cfg.supported_extensions}
        paths = []
        for raw_path in input_paths or []:
            path = Path(raw_path)
            if not path.exists():
                raise FileNotFoundError(f"Input does not exist: {path}")
            if not path.is_file():
                raise ValueError(f"Input path is not a file: {path}")
            if path.suffix.lower() not in extensions:
                raise ValueError(f"Unsupported image extension: {path}")
            paths.append(path)

    if not paths:
        return []

    model = CVAE_SR(latent_dim=cfg.latent_dim, base_channels=cfg.base_channels, img_size=cfg.img_size).to(device)
    load_checkpoint(checkpoint_path=checkpoint_path, model=model, map_location=device)
    model.eval()

    saved: list[Path] = []
    progress = tqdm(paths, total=len(paths), desc="Inference", leave=True)
    with torch.no_grad():
        for path in progress:
            with Image.open(path) as img:
                lr = img.convert("RGB")
            condition = prepare_condition_from_lr(lr, target_size=cfg.img_size).unsqueeze(0).to(device)
            pred = model(condition=condition, target=None, sample_from_prior=False)["recon"]
            pred_vis = denormalize_to_0_1(pred.squeeze(0).cpu())

            out_path = save_dir / f"{path.stem}_sr.png"
            save_image(pred_vis, out_path)
            saved.append(out_path)
            progress.set_postfix(saved=str(len(saved)))

    progress.close()

    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CVAE SR inference")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/vae_sr/inference"))
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--recursive", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = InferConfig(
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        img_size=args.img_size,
        output_dir=args.output,
        recursive=args.recursive,
    )
    outputs = run_inference(cfg, checkpoint_path=args.checkpoint, input_path_or_dir=args.input, output_dir=args.output)
    print(f"Generated {len(outputs)} outputs")
    for out in outputs[:20]:
        print(out)


if __name__ == "__main__":
    main()
