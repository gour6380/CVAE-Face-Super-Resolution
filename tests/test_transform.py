from __future__ import annotations

import numpy as np
from PIL import Image
import torch

from transform import denormalize_to_0_1, normalize_to_minus1_1, prepare_condition_from_lr, prepare_target_from_hr


def test_normalize_and_denormalize_roundtrip():
    arr = np.random.randint(0, 255, size=(64, 64, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    norm = normalize_to_minus1_1(img)
    assert norm.shape == (3, 64, 64)
    assert float(norm.min()) >= -1.01
    assert float(norm.max()) <= 1.01

    denorm = denormalize_to_0_1(norm)
    assert denorm.shape == (3, 64, 64)
    assert float(denorm.min()) >= 0.0
    assert float(denorm.max()) <= 1.0


def test_prepare_condition_and_target_shape():
    arr = np.random.randint(0, 255, size=(128, 128, 3), dtype=np.uint8)
    lr = Image.fromarray(arr, mode="RGB")
    hr = Image.fromarray(arr, mode="RGB")

    cond = prepare_condition_from_lr(lr, target_size=512)
    target = prepare_target_from_hr(hr, target_size=512)

    assert cond.shape == (3, 512, 512)
    assert target.shape == (3, 512, 512)
    assert torch.isfinite(cond).all()
    assert torch.isfinite(target).all()
