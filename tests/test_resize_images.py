from __future__ import annotations

from pathlib import Path

from PIL import Image

from resize_images import resize_images


def test_resize_images_outputs_requested_size(prepared_project, tmp_path):
    out_dir = tmp_path / "resized"
    summary = resize_images(
        source_dir=prepared_project["raw_source"],
        output_dir=out_dir,
        target_width=64,
        target_height=64,
        overwrite=True,
        max_workers=2,
    )
    assert summary["total"] > 0
    assert summary["failed"] == 0

    first_file = sorted([p for p in out_dir.iterdir() if p.is_file()])[0]
    with Image.open(first_file) as img:
        assert img.size == (64, 64)


def test_resize_images_copy_only(prepared_project, tmp_path):
    out_dir = tmp_path / "copied"
    summary = resize_images(
        source_dir=prepared_project["raw_source"],
        output_dir=out_dir,
        target_width=1,
        target_height=1,
        copy_only=True,
        overwrite=True,
        max_workers=2,
    )
    assert summary["total"] > 0

    src_file = sorted([p for p in prepared_project["raw_source"].iterdir() if p.is_file()])[0]
    dst_file = out_dir / src_file.name
    with Image.open(src_file) as src, Image.open(dst_file) as dst:
        assert src.size == dst.size
