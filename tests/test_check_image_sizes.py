from __future__ import annotations

from check_image_sizes import check_image_sizes


def test_check_image_sizes_summary(prepared_project):
    summary = check_image_sizes(prepared_project["raw_source"], max_workers=2)
    assert summary["images_found"] > 0
    assert summary["unique_size_count"] >= 1
    assert isinstance(summary["size_counts"], dict)
    assert summary["failed_count"] == 0
