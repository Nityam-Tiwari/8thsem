"""
Create a small train/val subset quickly for model training.

Usage example (PowerShell):
  python make_subset.py ^
    --source_real "path\\to\\real_images" ^
    --source_fake "path\\to\\fake_images" ^
    --out_dir "data" ^
    --train_per_class 800 ^
    --val_per_class 200 ^
    --seed 42

This script randomly samples images from the given source folders and copies them
into:
  data/train/real, data/train/fake, data/val/real, data/val/fake
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Source folder not found: {root}")
    files: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    return files


def copy_random_subset(
    files: list[Path],
    k: int,
    out_class_dir: Path,
    seed: int,
):
    out_class_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    if k > len(files):
        raise ValueError(
            f"Requested {k} images but only found {len(files)} in {out_class_dir.parent}"
        )

    selected = rng.sample(files, k=k)
    for src in selected:
        # Avoid overwriting by adding a short hash suffix.
        dst = out_class_dir / src.name
        if dst.exists():
            dst = out_class_dir / f"{src.stem}_{rng.randint(100000,999999)}{src.suffix}"
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_real", required=True, help="Folder containing REAL images (any subfolders OK)")
    parser.add_argument("--source_fake", required=True, help="Folder containing FAKE/DEEPFAKE images (any subfolders OK)")
    parser.add_argument("--out_dir", default="data", help="Output folder (default: data)")
    parser.add_argument("--train_per_class", type=int, default=800)
    parser.add_argument("--val_per_class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    real_files = collect_images(Path(args.source_real))
    fake_files = collect_images(Path(args.source_fake))

    copy_random_subset(
        real_files,
        args.train_per_class,
        out_dir / "train" / "real",
        seed=args.seed,
    )
    copy_random_subset(
        fake_files,
        args.train_per_class,
        out_dir / "train" / "fake",
        seed=args.seed + 1,
    )
    copy_random_subset(
        real_files,
        args.val_per_class,
        out_dir / "val" / "real",
        seed=args.seed + 2,
    )
    copy_random_subset(
        fake_files,
        args.val_per_class,
        out_dir / "val" / "fake",
        seed=args.seed + 3,
    )

    print("Subset created successfully.")
    print(f"- Train: real={args.train_per_class}, fake={args.train_per_class}")
    print(f"- Val:   real={args.val_per_class}, fake={args.val_per_class}")
    print(f"- Output: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

