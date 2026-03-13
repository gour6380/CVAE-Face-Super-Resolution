from __future__ import annotations

from pathlib import Path

import pytest

from infer import InferConfig, run_inference


def test_run_inference_smoke(trained_run):
    best_ckpt = trained_run["result"]["best_ckpt"]
    cfg = InferConfig(
        latent_dim=trained_run["cfg"].latent_dim,
        base_channels=trained_run["cfg"].base_channels,
        img_size=trained_run["cfg"].img_size,
        output_dir=trained_run["root"] / "artifacts" / "infer_smoke",
        recursive=True,
    )
    outputs = run_inference(
        cfg=cfg,
        checkpoint_path=best_ckpt,
        input_path_or_dir=trained_run["lr_dir"],
        output_dir=cfg.output_dir,
    )
    assert len(outputs) > 0
    assert outputs[0].exists()


def test_run_inference_with_input_paths(trained_run):
    best_ckpt = trained_run["result"]["best_ckpt"]
    lr_paths = sorted(Path(trained_run["lr_dir"]).glob("*.png"))[:3]
    assert len(lr_paths) == 3

    cfg = InferConfig(
        latent_dim=trained_run["cfg"].latent_dim,
        base_channels=trained_run["cfg"].base_channels,
        img_size=trained_run["cfg"].img_size,
        output_dir=trained_run["root"] / "artifacts" / "infer_paths_smoke",
        recursive=True,
    )
    outputs = run_inference(
        cfg=cfg,
        checkpoint_path=best_ckpt,
        input_paths=lr_paths,
        output_dir=cfg.output_dir,
    )
    assert len(outputs) == len(lr_paths)
    assert all(p.exists() for p in outputs)


def test_run_inference_requires_exactly_one_input_source(trained_run):
    cfg = InferConfig(output_dir=trained_run["root"] / "artifacts" / "infer_validation")
    checkpoint = trained_run["result"]["best_ckpt"]
    with pytest.raises(ValueError, match="exactly one input source"):
        run_inference(cfg=cfg, checkpoint_path=checkpoint)
