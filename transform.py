from __future__ import annotations

from PIL import Image

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TVF


def normalize_to_minus1_1(img: Image.Image) -> torch.Tensor:
    tensor = TVF.to_tensor(img)
    return tensor.mul(2.0).sub(1.0)


def denormalize_to_0_1(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clamp(-1.0, 1.0).add(1.0).div(2.0)


def prepare_condition_from_lr(lr_img: Image.Image, target_size: int = 512) -> torch.Tensor:
    cond_img = TVF.resize(
        lr_img,
        [target_size, target_size],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    return normalize_to_minus1_1(cond_img)


def prepare_target_from_hr(hr_img: Image.Image, target_size: int = 512) -> torch.Tensor:
    target_img = TVF.resize(
        hr_img,
        [target_size, target_size],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    return normalize_to_minus1_1(target_img)


def maybe_hflip_pair(lr_img: Image.Image, hr_img: Image.Image, do_flip: bool) -> tuple[Image.Image, Image.Image]:
    if do_flip:
        return TVF.hflip(lr_img), TVF.hflip(hr_img)
    return lr_img, hr_img
