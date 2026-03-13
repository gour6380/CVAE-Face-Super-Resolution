from __future__ import annotations

import torch

from models import CVAE_SR


def test_cvae_forward_shapes():
    model = CVAE_SR(latent_dim=8, base_channels=8, img_size=512)
    condition = torch.randn(1, 3, 512, 512)
    target = torch.randn(1, 3, 512, 512)

    out = model(condition=condition, target=target)
    assert out["recon"].shape == (1, 3, 512, 512)
    assert out["q_mu"].shape == (1, 8)
    assert out["p_mu"].shape == (1, 8)
    assert torch.isfinite(out["recon"]).all()
