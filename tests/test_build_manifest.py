from __future__ import annotations

import pandas as pd

from build_manifest import ManifestStats, build_manifests


def test_build_manifests_creates_csvs(prepared_project):
    stats = build_manifests(
        lr_dir=prepared_project["lr_dir"],
        hr_dir=prepared_project["hr_dir"],
        manifests_dir=prepared_project["manifests_dir"],
        lr_size=128,
        hr_size=512,
        train_frac=0.7,
        val_frac=0.2,
        test_frac=0.1,
        split_seed=11,
    )

    assert isinstance(stats, ManifestStats)
    assert prepared_project["train_manifest"].exists()
    assert prepared_project["val_manifest"].exists()
    assert prepared_project["test_manifest"].exists()

    train_df = pd.read_csv(prepared_project["train_manifest"])
    val_df = pd.read_csv(prepared_project["val_manifest"])
    test_df = pd.read_csv(prepared_project["test_manifest"])

    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0
    assert set(train_df.columns) == {"id", "stem", "lr_path", "hr_path", "split"}
