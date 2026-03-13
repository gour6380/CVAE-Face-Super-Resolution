from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


def create_logger(log_file: str | Path, name: str = "vae_sr") -> logging.Logger:
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def create_tensorboard_writer(log_dir: str | Path):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:
        return None
    return SummaryWriter(log_dir=str(log_dir))


def log_metrics(
    logger: logging.Logger,
    writer,
    metrics: dict[str, float],
    step: int,
    prefix: str,
) -> None:
    as_text = " ".join(f"{k}={v:.6f}" for k, v in metrics.items())
    logger.info(f"{prefix} step={step} {as_text}")
    if writer is not None:
        for key, value in metrics.items():
            writer.add_scalar(f"{prefix}/{key}", value, step)


def close_writer(writer) -> None:
    if writer is not None:
        writer.flush()
        writer.close()
