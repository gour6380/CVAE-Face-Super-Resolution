from __future__ import annotations

from train import TrainConfig, run_training


def test_run_training_smoke(prepared_project):
    cfg = TrainConfig(
        project_root=prepared_project["root"],
        train_manifest=prepared_project["train_manifest"],
        val_manifest=prepared_project["val_manifest"],
        test_manifest=prepared_project["test_manifest"],
        artifacts_root=prepared_project["root"] / "artifacts" / "train_smoke",
        latent_dim=8,
        base_channels=8,
        epochs=1,
        batch_size=1,
        max_train_batches=1,
        max_val_batches=1,
        log_every=1,
    )
    result = run_training(cfg)
    assert result["latest_ckpt"].exists()
    assert result["best_ckpt"].exists()
    assert result["metrics_csv"].exists()
    assert len(result["history"]) == 1
