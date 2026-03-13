from __future__ import annotations

import argparse
import csv
import json
import math
import random
from contextlib import nullcontext
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from dataset import DataLoaderConfig, batch_to_device, build_dataloaders
from logger import close_writer, create_logger, create_tensorboard_writer, log_metrics
from models import CVAE_SR


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def hardware_profile(device: torch.device) -> dict[str, object]:
    if device.type == "cuda":
        return {
            "batch_size": 8,
            "num_workers": 4,
            "pin_memory": True,
            "persistent_workers": True,
            "prefetch_factor": 2,
            "amp": True,
            "amp_dtype": "float16",
            "non_blocking": True,
        }
    if device.type == "mps":
        return {
            "batch_size": 16,
            "num_workers": 2,
            "pin_memory": False,
            "persistent_workers": False,
            "prefetch_factor": 2,
            "amp": False,
            "amp_dtype": "float32",
            "non_blocking": False,
        }
    return {
        "batch_size": 2,
        "num_workers": 0,
        "pin_memory": False,
        "persistent_workers": False,
        "prefetch_factor": None,
        "amp": False,
        "amp_dtype": "float32",
        "non_blocking": False,
    }


@dataclass
class TrainConfig:
    project_root: Path = Path(".")
    train_manifest: Path = Path("data/manifests/train.csv")
    val_manifest: Path = Path("data/manifests/val.csv")
    test_manifest: Path = Path("data/manifests/test.csv")
    experiment_name: str = "vae_sr"
    artifacts_root: Path = Path("artifacts/vae_sr")

    seed: int = 42
    latent_dim: int = 128
    base_channels: int = 32
    img_size: int = 512

    learning_rate: float = 2e-4
    weight_decay: float = 1e-6
    beta: float = 0.01
    epochs: int = 12

    batch_size: Optional[int] = None
    num_workers: Optional[int] = None
    pin_memory: Optional[bool] = None
    persistent_workers: Optional[bool] = None
    prefetch_factor: Optional[int] = None

    use_amp: Optional[bool] = None
    amp_dtype: str = "float16"

    max_train_batches: Optional[int] = None
    max_val_batches: Optional[int] = None
    log_every: int = 100

    resume_checkpoint: Optional[Path] = None


@dataclass
class ArtifactPaths:
    checkpoints_dir: Path
    logs_dir: Path
    metrics_dir: Path
    samples_dir: Path
    metrics_csv: Path
    train_summary_json: Path


def resolve_artifact_paths(cfg: TrainConfig) -> ArtifactPaths:
    root = cfg.project_root / cfg.artifacts_root
    checkpoints_dir = root / "checkpoints"
    logs_dir = root / "logs"
    metrics_dir = root / "metrics"
    samples_dir = root / "samples"
    for folder in [checkpoints_dir, logs_dir, metrics_dir, samples_dir]:
        folder.mkdir(parents=True, exist_ok=True)
    return ArtifactPaths(
        checkpoints_dir=checkpoints_dir,
        logs_dir=logs_dir,
        metrics_dir=metrics_dir,
        samples_dir=samples_dir,
        metrics_csv=metrics_dir / "train_metrics.csv",
        train_summary_json=metrics_dir / "train_summary.json",
    )


def resolve_runtime(cfg: TrainConfig, device: torch.device) -> tuple[DataLoaderConfig, bool, torch.dtype, bool]:
    profile = hardware_profile(device)

    loader_cfg = DataLoaderConfig(
        batch_size=cfg.batch_size if cfg.batch_size is not None else int(profile["batch_size"]),
        num_workers=cfg.num_workers if cfg.num_workers is not None else int(profile["num_workers"]),
        pin_memory=cfg.pin_memory if cfg.pin_memory is not None else bool(profile["pin_memory"]),
        persistent_workers=cfg.persistent_workers if cfg.persistent_workers is not None else bool(profile["persistent_workers"]),
        prefetch_factor=cfg.prefetch_factor if cfg.prefetch_factor is not None else profile["prefetch_factor"],
    )

    amp_enabled = cfg.use_amp if cfg.use_amp is not None else bool(profile["amp"])
    amp_dtype = torch.float16 if cfg.amp_dtype.lower() == "float16" else torch.bfloat16
    non_blocking = bool(profile["non_blocking"])

    return loader_cfg, amp_enabled, amp_dtype, non_blocking


def gaussian_kl_divergence(
    q_mu: torch.Tensor,
    q_logvar: torch.Tensor,
    p_mu: torch.Tensor,
    p_logvar: torch.Tensor,
) -> torch.Tensor:
    q_var = torch.exp(q_logvar)
    p_var = torch.exp(p_logvar).clamp_min(1e-8)
    kl = 0.5 * (p_logvar - q_logvar + (q_var + (q_mu - p_mu).pow(2)) / p_var - 1.0)
    return kl.sum(dim=1).mean()


def cvae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    q_mu: torch.Tensor,
    q_logvar: torch.Tensor,
    p_mu: torch.Tensor,
    p_logvar: torch.Tensor,
    beta: float,
) -> dict[str, torch.Tensor]:
    recon_loss = F.l1_loss(recon, target)
    kl_loss = gaussian_kl_divergence(q_mu=q_mu, q_logvar=q_logvar, p_mu=p_mu, p_logvar=p_logvar)
    total_loss = recon_loss + beta * kl_loss
    return {"total": total_loss, "recon": recon_loss, "kl": kl_loss}


def build_optimizer_scheduler(model: torch.nn.Module, cfg: TrainConfig):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(0.9, 0.99),
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )
    return optimizer, scheduler


def save_checkpoint(kind: str, checkpoint_dir: Path, state: dict) -> Path:
    path = checkpoint_dir / f"{kind}.pt"
    torch.save(state, path)
    return path


def load_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None,
    scaler=None,
    map_location: Optional[torch.device] = None,
) -> dict:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location or "cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None and checkpoint.get("scheduler_state") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    if scaler is not None and checkpoint.get("scaler_state") is not None:
        scaler.load_state_dict(checkpoint["scaler_state"])
    return checkpoint


def _append_metrics_row(csv_path: Path, row: dict) -> None:
    header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if header:
            writer.writeheader()
        writer.writerow(row)


def _build_grad_scaler(device: torch.device, amp_enabled: bool):
    enabled = bool(amp_enabled and device.type == "cuda")
    try:
        return torch.amp.GradScaler(device="cuda", enabled=enabled)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast_context(device: torch.device, amp_enabled: bool, amp_dtype: torch.dtype):
    if amp_enabled and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def train_one_epoch(
    model: torch.nn.Module,
    dataloader,
    optimizer,
    scaler,
    device: torch.device,
    beta: float,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    non_blocking: bool,
    max_batches: Optional[int],
    logger,
    writer,
    epoch: int,
    log_every: int,
) -> dict[str, float]:
    model.train()
    running = {"total": 0.0, "recon": 0.0, "kl": 0.0}
    steps = 0

    total_steps = max_batches if max_batches is not None else len(dataloader)
    progress = tqdm(dataloader, total=total_steps, desc=f"Epoch {epoch} [train]", leave=True)
    iterator = progress

    for step, batch in enumerate(iterator, start=1):
        if max_batches is not None and step > max_batches:
            break

        condition, target = batch_to_device(batch, device=device, non_blocking=non_blocking)
        optimizer.zero_grad(set_to_none=True)

        with _autocast_context(device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype):
            out = model(condition=condition, target=target, sample_from_prior=False)
            losses = cvae_loss(
                recon=out["recon"],
                target=target,
                q_mu=out["q_mu"],
                q_logvar=out["q_logvar"],
                p_mu=out["p_mu"],
                p_logvar=out["p_logvar"],
                beta=beta,
            )

        if scaler is not None and scaler.is_enabled():
            scaler.scale(losses["total"]).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            losses["total"].backward()
            optimizer.step()

        for key in running:
            running[key] += float(losses[key].detach().cpu().item())
        steps += 1

        progress.set_postfix(
            total=f"{losses['total'].item():.4f}",
            recon=f"{losses['recon'].item():.4f}",
            kl=f"{losses['kl'].item():.4f}",
        )

        if step == 1 or step % log_every == 0:
            global_step = (epoch - 1) * max(1, len(dataloader)) + step
            log_metrics(logger, writer, {k: float(v.detach().cpu().item()) for k, v in losses.items()}, global_step, "train")

    progress.close()

    if steps == 0:
        raise RuntimeError("No training steps executed")

    return {k: v / steps for k, v in running.items()}


def validate_one_epoch(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    beta: float,
    non_blocking: bool,
    max_batches: Optional[int],
    epoch: int,
) -> dict[str, float]:
    model.eval()
    running = {"total": 0.0, "recon": 0.0, "kl": 0.0}
    steps = 0

    total_steps = max_batches if max_batches is not None else len(dataloader)
    progress = tqdm(dataloader, total=total_steps, desc=f"Epoch {epoch} [val]", leave=True)
    iterator = progress

    with torch.no_grad():
        for step, batch in enumerate(iterator, start=1):
            if max_batches is not None and step > max_batches:
                break

            condition, target = batch_to_device(batch, device=device, non_blocking=non_blocking)
            out = model(condition=condition, target=target, sample_from_prior=False)
            losses = cvae_loss(
                recon=out["recon"],
                target=target,
                q_mu=out["q_mu"],
                q_logvar=out["q_logvar"],
                p_mu=out["p_mu"],
                p_logvar=out["p_logvar"],
                beta=beta,
            )

            for key in running:
                running[key] += float(losses[key].detach().cpu().item())
            steps += 1

            progress.set_postfix(
                total=f"{losses['total'].item():.4f}",
                recon=f"{losses['recon'].item():.4f}",
                kl=f"{losses['kl'].item():.4f}",
            )

    progress.close()

    if steps == 0:
        raise RuntimeError("No validation steps executed")

    return {k: v / steps for k, v in running.items()}


def run_training(cfg: TrainConfig) -> dict:
    cfg.project_root = Path(cfg.project_root)
    cfg.train_manifest = Path(cfg.train_manifest)
    cfg.val_manifest = Path(cfg.val_manifest)
    cfg.test_manifest = Path(cfg.test_manifest)
    if cfg.resume_checkpoint is not None:
        cfg.resume_checkpoint = Path(cfg.resume_checkpoint)

    set_seed(cfg.seed)
    device = select_device()
    loader_cfg, amp_enabled, amp_dtype, non_blocking = resolve_runtime(cfg, device)
    artifacts = resolve_artifact_paths(cfg)

    run_name = f"{cfg.experiment_name}_{pd.Timestamp.now('UTC').strftime('%Y%m%d_%H%M%S')}"
    logger = create_logger(artifacts.logs_dir / f"{run_name}.log", name=f"vae_sr.{run_name}")
    writer = create_tensorboard_writer(artifacts.logs_dir / run_name)

    logger.info(f"Device: {device}")
    logger.info(f"Config: {json.dumps(asdict(cfg), default=str)}")

    train_loader, val_loader, _ = build_dataloaders(
        train_csv=cfg.train_manifest,
        val_csv=cfg.val_manifest,
        test_csv=cfg.test_manifest,
        cfg=loader_cfg,
        img_size=cfg.img_size,
    )

    model = CVAE_SR(latent_dim=cfg.latent_dim, base_channels=cfg.base_channels, img_size=cfg.img_size).to(device)
    optimizer, scheduler = build_optimizer_scheduler(model, cfg)
    scaler = _build_grad_scaler(device=device, amp_enabled=amp_enabled)

    start_epoch = 0
    best_val_total = math.inf

    if cfg.resume_checkpoint is not None and cfg.resume_checkpoint.exists():
        restored = load_checkpoint(
            checkpoint_path=cfg.resume_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=device,
        )
        start_epoch = int(restored.get("epoch", 0))
        best_val_total = float(restored.get("best_val_total", math.inf))
        logger.info(f"Resumed from {cfg.resume_checkpoint} at epoch {start_epoch}")

    rows: list[dict] = []
    latest_ckpt = artifacts.checkpoints_dir / "latest.pt"
    best_ckpt = artifacts.checkpoints_dir / "best.pt"

    for epoch in range(start_epoch + 1, cfg.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            beta=cfg.beta,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            non_blocking=non_blocking,
            max_batches=cfg.max_train_batches,
            logger=logger,
            writer=writer,
            epoch=epoch,
            log_every=cfg.log_every,
        )
        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            device=device,
            beta=cfg.beta,
            non_blocking=non_blocking,
            max_batches=cfg.max_val_batches,
            epoch=epoch,
        )

        scheduler.step(val_metrics["total"])
        lr = optimizer.param_groups[0]["lr"]
        epoch_row = {
            "run_name": run_name,
            "epoch": epoch,
            "train_total": train_metrics["total"],
            "train_recon": train_metrics["recon"],
            "train_kl": train_metrics["kl"],
            "val_total": val_metrics["total"],
            "val_recon": val_metrics["recon"],
            "val_kl": val_metrics["kl"],
            "lr": lr,
            "device": device.type,
        }
        rows.append(epoch_row)
        _append_metrics_row(artifacts.metrics_csv, epoch_row)

        log_metrics(logger, writer, {f"epoch_{k}": v for k, v in train_metrics.items()}, epoch, "train")
        log_metrics(logger, writer, {f"epoch_{k}": v for k, v in val_metrics.items()}, epoch, "val")

        state = {
            "epoch": epoch,
            "best_val_total": best_val_total,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "config": asdict(cfg),
            "device": device.type,
        }

        latest_ckpt = save_checkpoint("latest", artifacts.checkpoints_dir, state)
        if val_metrics["total"] < best_val_total:
            best_val_total = val_metrics["total"]
            state["best_val_total"] = best_val_total
            best_ckpt = save_checkpoint("best", artifacts.checkpoints_dir, state)
            logger.info(f"New best checkpoint: {best_ckpt} val_total={best_val_total:.6f}")

        logger.info(
            f"epoch={epoch}/{cfg.epochs} train_total={train_metrics['total']:.6f} "
            f"val_total={val_metrics['total']:.6f} lr={lr:.2e}"
        )

    history = pd.DataFrame(rows)
    summary = {
        "run_name": run_name,
        "best_val_total": best_val_total,
        "latest_ckpt": str(latest_ckpt),
        "best_ckpt": str(best_ckpt),
        "metrics_csv": str(artifacts.metrics_csv),
        "device": device.type,
        "epochs": int(cfg.epochs),
    }
    artifacts.train_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    close_writer(writer)

    return {
        "history": history,
        "summary": summary,
        "latest_ckpt": latest_ckpt,
        "best_ckpt": best_ckpt,
        "metrics_csv": artifacts.metrics_csv,
        "artifacts": artifacts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CVAE SR model")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--train-manifest", type=Path, default=Path("data/manifests/train.csv"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/manifests/val.csv"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/manifests/test.csv"))
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts/vae_sr"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        project_root=args.project_root,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        test_manifest=args.test_manifest,
        artifacts_root=args.artifacts_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        beta=args.beta,
        learning_rate=args.learning_rate,
        seed=args.seed,
        resume_checkpoint=args.resume_checkpoint,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )
    result = run_training(cfg)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
