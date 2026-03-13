from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from transform import maybe_hflip_pair, prepare_condition_from_lr, prepare_target_from_hr


@dataclass
class DataLoaderConfig:
    batch_size: int
    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    prefetch_factor: Optional[int]


class PairedSRDataset(Dataset):
    def __init__(self, manifest_csv: str | Path, augment: bool = False, img_size: int = 512):
        self.manifest_csv = Path(manifest_csv)
        self.df = pd.read_csv(self.manifest_csv)
        self.augment = augment
        self.img_size = img_size

        required_columns = {"lr_path", "hr_path", "stem"}
        missing = required_columns - set(self.df.columns)
        if missing:
            raise ValueError(f"Manifest {self.manifest_csv} is missing columns: {missing}")

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _load_rgb(path: str | Path) -> Image.Image:
        with Image.open(path) as img:
            return img.convert("RGB")

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        lr_img = self._load_rgb(row["lr_path"])
        hr_img = self._load_rgb(row["hr_path"])

        do_flip = self.augment and (random.random() < 0.5)
        lr_img, hr_img = maybe_hflip_pair(lr_img, hr_img, do_flip=do_flip)

        condition = prepare_condition_from_lr(lr_img, target_size=self.img_size)
        target = prepare_target_from_hr(hr_img, target_size=self.img_size)

        return {
            "condition": condition,
            "target": target,
            "id": str(row["stem"]),
            "lr_path": str(row["lr_path"]),
            "hr_path": str(row["hr_path"]),
        }


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: Optional[int],
) -> DataLoader:
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": shuffle,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["prefetch_factor"] = prefetch_factor if prefetch_factor is not None else 2
    return DataLoader(**loader_kwargs)


def build_dataloaders(
    train_csv: str | Path,
    val_csv: str | Path,
    test_csv: str | Path,
    cfg: DataLoaderConfig,
    img_size: int = 512,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = PairedSRDataset(train_csv, augment=True, img_size=img_size)
    val_ds = PairedSRDataset(val_csv, augment=False, img_size=img_size)
    test_ds = PairedSRDataset(test_csv, augment=False, img_size=img_size)

    train_loader = create_dataloader(
        dataset=train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
        prefetch_factor=cfg.prefetch_factor,
    )
    val_loader = create_dataloader(
        dataset=val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
        prefetch_factor=cfg.prefetch_factor,
    )
    test_loader = create_dataloader(
        dataset=test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
        prefetch_factor=cfg.prefetch_factor,
    )
    return train_loader, val_loader, test_loader


def batch_to_device(batch: dict, device: torch.device, non_blocking: bool) -> tuple[torch.Tensor, torch.Tensor]:
    condition = batch["condition"].to(device, non_blocking=non_blocking)
    target = batch["target"].to(device, non_blocking=non_blocking)
    return condition, target
