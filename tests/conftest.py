from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from build_manifest import build_manifests
from train import TrainConfig, run_training
from resize_images import resize_images


def _make_image(path: Path, size: tuple[int, int], seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


@pytest.fixture(scope="session")
def prepared_project(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("vae_proj")
    raw_source = root / "raw_source"
    raw_source.mkdir(parents=True, exist_ok=True)

    # Create small synthetic source corpus.
    for i in range(12):
        _make_image(raw_source / f"{i:05d}.png", size=(256, 256), seed=i)

    hr_dir = root / "data" / "images512x512"
    lr_dir = root / "data" / "thumbnails128x128"
    manifests_dir = root / "data" / "manifests"

    resize_images(
        source_dir=raw_source,
        output_dir=hr_dir,
        target_width=512,
        target_height=512,
        recursive=True,
        overwrite=True,
        max_workers=2,
    )
    resize_images(
        source_dir=raw_source,
        output_dir=lr_dir,
        target_width=128,
        target_height=128,
        recursive=True,
        overwrite=True,
        max_workers=2,
    )

    stats = build_manifests(
        lr_dir=lr_dir,
        hr_dir=hr_dir,
        manifests_dir=manifests_dir,
        lr_size=128,
        hr_size=512,
        train_frac=0.7,
        val_frac=0.2,
        test_frac=0.1,
        split_seed=7,
    )

    return {
        "root": root,
        "raw_source": raw_source,
        "hr_dir": hr_dir,
        "lr_dir": lr_dir,
        "manifests_dir": manifests_dir,
        "train_manifest": manifests_dir / "train.csv",
        "val_manifest": manifests_dir / "val.csv",
        "test_manifest": manifests_dir / "test.csv",
        "manifest_stats": stats,
    }


@pytest.fixture(scope="session")
def trained_run(prepared_project: dict) -> dict:
    root = prepared_project["root"]
    cfg = TrainConfig(
        project_root=root,
        train_manifest=prepared_project["train_manifest"],
        val_manifest=prepared_project["val_manifest"],
        test_manifest=prepared_project["test_manifest"],
        artifacts_root=Path("artifacts/vae_sr_test"),
        experiment_name="vae_sr_test",
        latent_dim=8,
        base_channels=8,
        epochs=1,
        batch_size=1,
        max_train_batches=1,
        max_val_batches=1,
        log_every=1,
    )
    result = run_training(cfg)
    return {"cfg": cfg, "result": result, "root": root, **prepared_project}
