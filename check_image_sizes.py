from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm.auto import tqdm

from resize_images import iter_image_paths


def read_image_size(image_path: Path) -> tuple[str, tuple[int, int] | str]:
    try:
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
        return "ok", (width, height)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return "failed", f"{image_path} :: {exc}"


def format_size_counter(size_counter: Counter[tuple[int, int]]) -> str:
    if not size_counter:
        return "No valid image sizes found."

    rows = []
    header = f"{'width':>8} {'height':>8} {'count':>12}"
    sep = "-" * len(header)
    rows.append(header)
    rows.append(sep)
    for (width, height), count in size_counter.most_common():
        rows.append(f"{width:>8} {height:>8} {count:>12}")
    return "\n".join(rows)


def check_image_sizes(
    source_dir: str | Path,
    recursive: bool = True,
    supported_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"),
    max_workers: int = 8,
) -> dict:
    source_dir = Path(source_dir)

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {source_dir}")

    image_paths = iter_image_paths(root=source_dir, recursive=recursive, extensions=supported_extensions)
    if not image_paths:
        return {
            "source_dir": str(source_dir),
            "images_found": 0,
            "unique_size_count": 0,
            "size_counts": {},
            "failed_count": 0,
            "failed_samples": [],
            "table": "No images found.",
        }

    size_counter: Counter[tuple[int, int]] = Counter()
    failed_files: list[str] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(read_image_size, image_paths)
        for status, payload in tqdm(results, total=len(image_paths), desc="Checking image sizes"):
            if status == "ok":
                size_counter[payload] += 1
            else:
                failed_files.append(payload)

    table = format_size_counter(size_counter)
    size_counts = {f"{w}x{h}": count for (w, h), count in size_counter.items()}

    return {
        "source_dir": str(source_dir),
        "images_found": len(image_paths),
        "unique_size_count": len(size_counter),
        "size_counts": size_counts,
        "failed_count": len(failed_files),
        "failed_samples": failed_files[:10],
        "table": table,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check image size distribution in a folder.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--recursive", action="store_true", default=True)
    parser.add_argument("--max-workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = check_image_sizes(
        source_dir=args.source_dir,
        recursive=args.recursive,
        max_workers=args.max_workers,
    )
    print(f"Source directory : {summary['source_dir']}")
    print(f"Images found     : {summary['images_found']}")
    print(f"Unique sizes     : {summary['unique_size_count']}")
    print(f"Failed files     : {summary['failed_count']}")
    print(summary["table"])
    if summary["failed_samples"]:
        print("Failed samples:")
        for row in summary["failed_samples"]:
            print(row)


if __name__ == "__main__":
    main()
