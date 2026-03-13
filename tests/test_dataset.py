from __future__ import annotations

from dataset import DataLoaderConfig, PairedSRDataset, build_dataloaders


def test_dataset_sample(prepared_project):
    ds = PairedSRDataset(prepared_project["train_manifest"], augment=False, img_size=512)
    sample = ds[0]
    assert sample["condition"].shape == (3, 512, 512)
    assert sample["target"].shape == (3, 512, 512)


def test_build_dataloaders(prepared_project):
    cfg = DataLoaderConfig(
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=None,
    )
    train_loader, val_loader, test_loader = build_dataloaders(
        train_csv=prepared_project["train_manifest"],
        val_csv=prepared_project["val_manifest"],
        test_csv=prepared_project["test_manifest"],
        cfg=cfg,
    )
    assert len(train_loader) > 0
    assert len(val_loader) > 0
    assert len(test_loader) > 0
