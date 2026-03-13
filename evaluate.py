from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from torchvision.utils import make_grid, save_image

from dataset import DataLoaderConfig, batch_to_device, build_dataloaders
from models import CVAE_SR
from train import load_checkpoint, resolve_runtime, select_device, TrainConfig
from transform import denormalize_to_0_1


@dataclass
class EvalConfig:
    project_root: Path = Path(".")
    train_manifest: Path = Path("data/manifests/train.csv")
    val_manifest: Path = Path("data/manifests/val.csv")
    test_manifest: Path = Path("data/manifests/test.csv")
    artifacts_root: Path = Path("artifacts/vae_sr")
    output_dir: Path = Path("artifacts/vae_sr/evaluation")

    latent_dim: int = 128
    base_channels: int = 32
    img_size: int = 512
    batch_size: Optional[int] = None
    num_workers: Optional[int] = None
    pin_memory: Optional[bool] = None
    persistent_workers: Optional[bool] = None
    prefetch_factor: Optional[int] = None

    max_batches: Optional[int] = None
    max_visualizations: int = 8


def _build_loader_cfg(eval_cfg: EvalConfig, runtime_cfg: TrainConfig, device: torch.device) -> DataLoaderConfig:
    runtime_cfg.batch_size = eval_cfg.batch_size
    runtime_cfg.num_workers = eval_cfg.num_workers
    runtime_cfg.pin_memory = eval_cfg.pin_memory
    runtime_cfg.persistent_workers = eval_cfg.persistent_workers
    runtime_cfg.prefetch_factor = eval_cfg.prefetch_factor
    loader_cfg, _, _, _ = resolve_runtime(runtime_cfg, device)
    return loader_cfg


def run_evaluation(
    cfg: EvalConfig,
    checkpoint_path: str | Path,
    split: str = "val",
) -> dict:
    device = select_device()
    checkpoint_path = Path(checkpoint_path)

    runtime_cfg = TrainConfig()
    loader_cfg = _build_loader_cfg(cfg, runtime_cfg, device)

    train_loader, val_loader, test_loader = build_dataloaders(
        train_csv=cfg.train_manifest,
        val_csv=cfg.val_manifest,
        test_csv=cfg.test_manifest,
        cfg=loader_cfg,
        img_size=cfg.img_size,
    )
    _ = train_loader

    dataloader = val_loader if split == "val" else test_loader

    model = CVAE_SR(latent_dim=cfg.latent_dim, base_channels=cfg.base_channels, img_size=cfg.img_size).to(device)
    load_checkpoint(checkpoint_path=checkpoint_path, model=model, map_location=device)
    model.eval()

    output_dir = cfg.project_root / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    per_image_csv = output_dir / f"{split}_metrics_per_image.csv"
    summary_json = output_dir / f"{split}_metrics_summary.json"
    sample_dir = output_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    per_rows: list[dict] = []
    total_l1 = 0.0
    total_mse = 0.0
    batches = 0
    sample_saved = 0

    total_steps = cfg.max_batches if cfg.max_batches is not None else len(dataloader)
    progress = tqdm(dataloader, total=total_steps, desc=f"Eval [{split}]", leave=True)

    with torch.no_grad():
        for batch_idx, batch in enumerate(progress, start=1):
            if cfg.max_batches is not None and batch_idx > cfg.max_batches:
                break

            condition, target = batch_to_device(batch, device=device, non_blocking=False)
            out = model(condition=condition, target=target, sample_from_prior=False)
            recon = out["recon"]

            l1_per = (recon - target).abs().mean(dim=(1, 2, 3))
            mse_per = ((recon - target) ** 2).mean(dim=(1, 2, 3))

            for i in range(recon.size(0)):
                row = {
                    "id": batch["id"][i],
                    "l1": float(l1_per[i].detach().cpu().item()),
                    "mse": float(mse_per[i].detach().cpu().item()),
                }
                per_rows.append(row)

            total_l1 += float(l1_per.mean().detach().cpu().item())
            total_mse += float(mse_per.mean().detach().cpu().item())
            batches += 1

            progress.set_postfix(
                mean_l1=f"{(total_l1 / batches):.4f}",
                mean_mse=f"{(total_mse / batches):.4f}",
                samples=str(len(per_rows)),
            )

            if sample_saved < cfg.max_visualizations:
                cond_vis = denormalize_to_0_1(condition)
                recon_vis = denormalize_to_0_1(recon)
                tgt_vis = denormalize_to_0_1(target)
                panel = torch.cat([cond_vis, recon_vis, tgt_vis], dim=0)
                grid = make_grid(panel, nrow=condition.size(0), padding=2)
                save_image(grid, sample_dir / f"batch_{batch_idx:03d}.png")
                sample_saved += condition.size(0)

    progress.close()

    if batches == 0:
        raise RuntimeError("No evaluation batches were processed")

    summary = {
        "split": split,
        "checkpoint": str(checkpoint_path),
        "num_batches": batches,
        "num_images": len(per_rows),
        "mean_l1": total_l1 / batches,
        "mean_mse": total_mse / batches,
        "per_image_csv": str(per_image_csv),
        "sample_dir": str(sample_dir),
    }

    with per_image_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "l1", "mse"])
        writer.writeheader()
        writer.writerows(per_rows)

    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CVAE SR model")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--train-manifest", type=Path, default=Path("data/manifests/train.csv"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/manifests/val.csv"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/manifests/test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/vae_sr/evaluation"))
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-visualizations", type=int, default=8)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = EvalConfig(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        test_manifest=args.test_manifest,
        output_dir=args.output_dir,
        max_batches=args.max_batches,
        max_visualizations=args.max_visualizations,
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        batch_size=args.batch_size,
    )
    summary = run_evaluation(cfg, checkpoint_path=args.checkpoint, split=args.split)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
