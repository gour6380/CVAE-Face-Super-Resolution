from __future__ import annotations

from evaluate import EvalConfig, run_evaluation


def test_run_evaluation_smoke(trained_run):
    best_ckpt = trained_run["result"]["best_ckpt"]
    cfg = EvalConfig(
        project_root=trained_run["root"],
        train_manifest=trained_run["train_manifest"],
        val_manifest=trained_run["val_manifest"],
        test_manifest=trained_run["test_manifest"],
        output_dir=trained_run["root"] / "artifacts" / "eval_smoke",
        latent_dim=trained_run["cfg"].latent_dim,
        base_channels=trained_run["cfg"].base_channels,
        batch_size=1,
        max_batches=1,
        max_visualizations=2,
    )
    summary = run_evaluation(cfg, checkpoint_path=best_ckpt, split="val")
    assert summary["num_batches"] >= 1
    assert summary["num_images"] >= 1
