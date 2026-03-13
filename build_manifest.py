from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps, UnidentifiedImageError


@dataclass
class ManifestStats:
    total_lr_files: int
    total_hr_files: int
    duplicate_lr_stems: int
    duplicate_hr_stems: int
    missing_lr_for_hr: int
    missing_hr_for_lr: int
    valid_pairs_before_size_check: int
    valid_pairs_after_size_check: int
    corrupt_or_invalid_pairs: int
    train_count: int
    val_count: int
    test_count: int


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def write_csv(rows: list[dict[str, str]], output_path: str | Path, fieldnames: list[str]) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_image_paths(root: str | Path, recursive: bool, extensions: tuple[str, ...]) -> list[Path]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {root}")

    ext_set = {e.lower() for e in extensions}
    if recursive:
        paths = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ext_set]
    else:
        paths = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ext_set]
    return sorted(paths)


def _to_stem_map(paths: Iterable[Path]) -> tuple[dict[str, Path], set[str]]:
    mapping: dict[str, Path] = {}
    duplicates: set[str] = set()
    for path in paths:
        stem = path.stem
        if stem in mapping:
            duplicates.add(stem)
            continue
        mapping[stem] = path
    return mapping, duplicates


def match_lr_hr_pairs(
    lr_dir: str | Path,
    hr_dir: str | Path,
    recursive: bool = True,
    extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp"),
) -> tuple[list[dict[str, str]], dict[str, int]]:
    lr_paths = collect_image_paths(lr_dir, recursive, extensions)
    hr_paths = collect_image_paths(hr_dir, recursive, extensions)

    lr_map, lr_dupes = _to_stem_map(lr_paths)
    hr_map, hr_dupes = _to_stem_map(hr_paths)

    for stem in lr_dupes:
        lr_map.pop(stem, None)
    for stem in hr_dupes:
        hr_map.pop(stem, None)

    lr_stems = set(lr_map.keys())
    hr_stems = set(hr_map.keys())
    common_stems = sorted(lr_stems & hr_stems)

    pairs: list[dict[str, str]] = []
    for i, stem in enumerate(common_stems):
        pairs.append(
            {
                "id": str(i),
                "stem": stem,
                "lr_path": str(lr_map[stem].resolve()),
                "hr_path": str(hr_map[stem].resolve()),
            }
        )

    stats = {
        "total_lr_files": len(lr_paths),
        "total_hr_files": len(hr_paths),
        "duplicate_lr_stems": len(lr_dupes),
        "duplicate_hr_stems": len(hr_dupes),
        "missing_lr_for_hr": len(hr_stems - lr_stems),
        "missing_hr_for_lr": len(lr_stems - hr_stems),
        "valid_pairs": len(pairs),
    }
    return pairs, stats


def _read_size(path: str | Path) -> tuple[int, int]:
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            return img.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Unreadable image: {path} ({exc})") from exc


def validate_pair_sizes(
    pairs: list[dict[str, str]],
    expected_lr: tuple[int, int],
    expected_hr: tuple[int, int],
) -> tuple[list[dict[str, str]], list[str]]:
    valid: list[dict[str, str]] = []
    errors: list[str] = []

    for row in pairs:
        lr_path = row["lr_path"]
        hr_path = row["hr_path"]

        try:
            lr_size = _read_size(lr_path)
            hr_size = _read_size(hr_path)
        except ValueError as exc:
            errors.append(f"{row['stem']} :: {exc}")
            continue

        if lr_size != expected_lr:
            errors.append(f"{row['stem']} :: LR size mismatch {lr_size} != {expected_lr}")
            continue
        if hr_size != expected_hr:
            errors.append(f"{row['stem']} :: HR size mismatch {hr_size} != {expected_hr}")
            continue

        lr_w, lr_h = lr_size
        hr_w, hr_h = hr_size
        if hr_w != lr_w * 4 or hr_h != lr_h * 4:
            errors.append(f"{row['stem']} :: Scale ratio mismatch LR={lr_size} HR={hr_size}")
            continue

        valid.append(row)

    return valid, errors


def split_pairs(
    pairs: list[dict[str, str]],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> dict[str, list[dict[str, str]]]:
    total = train_frac + val_frac + test_frac
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Split fractions must sum to 1.0; got {total}")

    rows = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(rows)

    n = len(rows)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_rows = rows[:n_train]
    val_rows = rows[n_train : n_train + n_val]
    test_rows = rows[n_train + n_val :]

    for row in train_rows:
        row["split"] = "train"
    for row in val_rows:
        row["split"] = "val"
    for row in test_rows:
        row["split"] = "test"

    return {"train": train_rows, "val": val_rows, "test": test_rows}


def write_manifest(rows: list[dict[str, str]], output_path: str | Path) -> None:
    write_csv(rows, output_path, ["id", "stem", "lr_path", "hr_path", "split"])


def build_manifests(
    lr_dir: str | Path,
    hr_dir: str | Path,
    manifests_dir: str | Path,
    lr_size: int = 128,
    hr_size: int = 512,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    split_seed: int = 42,
    recursive: bool = True,
    extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp"),
) -> ManifestStats:
    manifests_dir = Path(manifests_dir)
    ensure_dir(manifests_dir)

    pairs, pair_stats = match_lr_hr_pairs(
        lr_dir=lr_dir,
        hr_dir=hr_dir,
        recursive=recursive,
        extensions=extensions,
    )

    valid_pairs, size_errors = validate_pair_sizes(
        pairs=pairs,
        expected_lr=(lr_size, lr_size),
        expected_hr=(hr_size, hr_size),
    )

    split_rows = split_pairs(
        pairs=valid_pairs,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=split_seed,
    )

    train_manifest = manifests_dir / "train.csv"
    val_manifest = manifests_dir / "val.csv"
    test_manifest = manifests_dir / "test.csv"

    write_manifest(split_rows["train"], train_manifest)
    write_manifest(split_rows["val"], val_manifest)
    write_manifest(split_rows["test"], test_manifest)

    if size_errors:
        issues_path = manifests_dir / "manifest_issues.log"
        issues_path.write_text("\n".join(size_errors), encoding="utf-8")

    return ManifestStats(
        total_lr_files=pair_stats["total_lr_files"],
        total_hr_files=pair_stats["total_hr_files"],
        duplicate_lr_stems=pair_stats["duplicate_lr_stems"],
        duplicate_hr_stems=pair_stats["duplicate_hr_stems"],
        missing_lr_for_hr=pair_stats["missing_lr_for_hr"],
        missing_hr_for_lr=pair_stats["missing_hr_for_lr"],
        valid_pairs_before_size_check=pair_stats["valid_pairs"],
        valid_pairs_after_size_check=len(valid_pairs),
        corrupt_or_invalid_pairs=len(size_errors),
        train_count=len(split_rows["train"]),
        val_count=len(split_rows["val"]),
        test_count=len(split_rows["test"]),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build train/val/test manifests for paired SR data")
    parser.add_argument("--lr-dir", type=Path, default=Path("data/thumbnails128x128"))
    parser.add_argument("--hr-dir", type=Path, default=Path("data/images512x512"))
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--lr-size", type=int, default=128)
    parser.add_argument("--hr-size", type=int, default=512)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--recursive", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = build_manifests(
        lr_dir=args.lr_dir,
        hr_dir=args.hr_dir,
        manifests_dir=args.manifests_dir,
        lr_size=args.lr_size,
        hr_size=args.hr_size,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        split_seed=args.split_seed,
        recursive=args.recursive,
    )
    print(stats)


if __name__ == "__main__":
    main()
