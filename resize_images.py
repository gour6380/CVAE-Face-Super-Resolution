from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm.auto import tqdm

Image.MAX_IMAGE_PIXELS = None


@dataclass
class ResizeConfig:
    source_dir: Path
    output_dir: Path
    target_width: int
    target_height: int
    recursive: bool = True
    preserve_directory_structure: bool = False
    overwrite: bool = False
    supported_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
    output_format: Optional[str] = None
    jpeg_quality: int = 95
    png_compress_level: int = 6
    optimize: bool = True
    max_workers: int = max(1, (os.cpu_count() or 4) // 2)
    use_atomic_write: bool = True
    tmp_suffix: str = ".tmp"
    failure_log_path: Optional[Path] = None
    verbose_failures: bool = False
    copy_only: bool = False


def iter_image_paths(root: Path, recursive: bool, extensions: tuple[str, ...]) -> list[Path]:
    ext = {e.lower() for e in extensions}
    if recursive:
        paths = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ext]
    else:
        paths = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ext]
    return sorted(paths)


def build_output_path(src_path: Path, cfg: ResizeConfig) -> Path:
    if cfg.preserve_directory_structure:
        rel_path = src_path.relative_to(cfg.source_dir)
        dst_path = cfg.output_dir / rel_path
    else:
        dst_path = cfg.output_dir / src_path.name

    if cfg.output_format is not None:
        ext_map = {
            "JPEG": ".jpg",
            "PNG": ".png",
            "WEBP": ".webp",
            "BMP": ".bmp",
            "TIFF": ".tiff",
        }
        suffix = ext_map.get(cfg.output_format.upper())
        if suffix is None:
            raise ValueError(f"Unsupported output_format: {cfg.output_format}")
        dst_path = dst_path.with_suffix(suffix)

    return dst_path


def resize_image(img: Image.Image, cfg: ResizeConfig) -> Image.Image:
    if cfg.copy_only:
        return img.copy()
    return img.resize((cfg.target_width, cfg.target_height), Image.Resampling.LANCZOS)


def get_save_kwargs(dst_path: Path, cfg: ResizeConfig) -> tuple[Optional[str], dict]:
    format_name = cfg.output_format.upper() if cfg.output_format else None
    suffix = dst_path.suffix.lower()
    save_kwargs: dict = {}

    effective_format = format_name
    if effective_format is None:
        if suffix in {".jpg", ".jpeg"}:
            effective_format = "JPEG"
        elif suffix == ".png":
            effective_format = "PNG"
        elif suffix == ".webp":
            effective_format = "WEBP"
        elif suffix == ".bmp":
            effective_format = "BMP"
        elif suffix in {".tif", ".tiff"}:
            effective_format = "TIFF"

    if effective_format == "JPEG":
        save_kwargs.update({"quality": cfg.jpeg_quality, "optimize": cfg.optimize})
    elif effective_format == "PNG":
        save_kwargs.update({"compress_level": cfg.png_compress_level, "optimize": cfg.optimize})
    elif effective_format == "WEBP":
        save_kwargs.update({"quality": cfg.jpeg_quality, "method": 6})

    return effective_format, save_kwargs


def save_image_atomic(img: Image.Image, dst_path: Path, cfg: ResizeConfig) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    format_name, save_kwargs = get_save_kwargs(dst_path, cfg)

    if not cfg.use_atomic_write:
        img.save(dst_path, format=format_name, **save_kwargs)
        return

    with NamedTemporaryFile(dir=dst_path.parent, suffix=cfg.tmp_suffix + dst_path.suffix, delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        img.save(tmp_path, format=format_name, **save_kwargs)
        os.replace(tmp_path, dst_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def process_one_image(src_path: Path, cfg: ResizeConfig) -> tuple[str, Optional[str]]:
    try:
        dst_path = build_output_path(src_path, cfg)

        if dst_path.exists() and not cfg.overwrite:
            return "skipped", str(src_path)

        with Image.open(src_path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            else:
                img = img.copy()

            resized = resize_image(img, cfg)
            save_image_atomic(resized, dst_path, cfg)

        return "processed", str(src_path)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return "failed", f"{src_path} :: {exc}"


def write_failure_log(failures: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(failures) + "\n", encoding="utf-8")


def validate_config(cfg: ResizeConfig) -> None:
    if not cfg.source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {cfg.source_dir}")
    if not cfg.source_dir.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {cfg.source_dir}")
    if cfg.source_dir.resolve() == cfg.output_dir.resolve():
        raise ValueError("source_dir and output_dir must be different")
    if not cfg.copy_only and (cfg.target_width <= 0 or cfg.target_height <= 0):
        raise ValueError("target_width and target_height must be positive")
    if cfg.max_workers <= 0:
        raise ValueError("max_workers must be >= 1")


def resize_images(
    source_dir: str | Path,
    output_dir: str | Path,
    target_width: int,
    target_height: int,
    recursive: bool = True,
    preserve_directory_structure: bool = False,
    overwrite: bool = False,
    supported_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"),
    output_format: Optional[str] = None,
    jpeg_quality: int = 95,
    png_compress_level: int = 6,
    optimize: bool = True,
    max_workers: Optional[int] = None,
    use_atomic_write: bool = True,
    failure_log_path: Optional[str | Path] = None,
    verbose_failures: bool = False,
    copy_only: bool = False,
) -> dict:
    cfg = ResizeConfig(
        source_dir=Path(source_dir),
        output_dir=Path(output_dir),
        target_width=target_width,
        target_height=target_height,
        recursive=recursive,
        preserve_directory_structure=preserve_directory_structure,
        overwrite=overwrite,
        supported_extensions=supported_extensions,
        output_format=output_format,
        jpeg_quality=jpeg_quality,
        png_compress_level=png_compress_level,
        optimize=optimize,
        max_workers=max_workers or max(1, (os.cpu_count() or 4) // 2),
        use_atomic_write=use_atomic_write,
        failure_log_path=Path(failure_log_path) if failure_log_path is not None else Path(output_dir) / "resize_failures.log",
        verbose_failures=verbose_failures,
        copy_only=copy_only,
    )

    validate_config(cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = iter_image_paths(root=cfg.source_dir, recursive=cfg.recursive, extensions=cfg.supported_extensions)
    if not image_paths:
        return {
            "source_dir": str(cfg.source_dir),
            "output_dir": str(cfg.output_dir),
            "total": 0,
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "failure_log_path": str(cfg.failure_log_path),
            "copy_only": cfg.copy_only,
        }

    processed = 0
    skipped = 0
    failed = 0
    failures: list[str] = []

    with ThreadPoolExecutor(max_workers=cfg.max_workers) as executor:
        results = executor.map(process_one_image, image_paths, [cfg] * len(image_paths))
        for status, message in tqdm(results, total=len(image_paths), desc="Resizing images"):
            if status == "processed":
                processed += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
                if message:
                    failures.append(message)
                    if cfg.verbose_failures:
                        tqdm.write(f"[FAILED] {message}")

    if failures:
        write_failure_log(failures, cfg.failure_log_path)

    return {
        "source_dir": str(cfg.source_dir),
        "output_dir": str(cfg.output_dir),
        "total": len(image_paths),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "failure_log_path": str(cfg.failure_log_path),
        "copy_only": cfg.copy_only,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resize or copy image datasets.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-width", type=int, required=True)
    parser.add_argument("--target-height", type=int, required=True)
    parser.add_argument("--recursive", action="store_true", default=True)
    parser.add_argument("--preserve-directory-structure", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-format", type=str, default=None)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--copy-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = resize_images(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        target_width=args.target_width,
        target_height=args.target_height,
        recursive=args.recursive,
        preserve_directory_structure=args.preserve_directory_structure,
        overwrite=args.overwrite,
        output_format=args.output_format,
        max_workers=args.max_workers,
        copy_only=args.copy_only,
    )
    print(summary)


if __name__ == "__main__":
    main()
