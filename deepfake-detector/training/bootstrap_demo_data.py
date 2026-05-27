"""
Bootstrap a tiny demo dataset for evaluators.

Why this exists:
- Training needs lots of labeled real/fake images.
- For a quick college demo, we can generate "fake-like" images from a few real photos
  by applying artifact-y transformations (blur, JPEG re-encode, color shifts, etc.).

This is NOT a scientifically valid deepfake dataset, but it produces a real trained
Keras model file so the app runs in "model" mode during presentations.

Creates:
  data/train/real, data/train/fake, data/val/real, data/val/fake

Example (PowerShell):
  cd deepfake-detector\\training
  python bootstrap_demo_data.py --seed_dir "C:\\Users\\nova\\MajorProject" --out_dir "data" --train_per_seed 40 --val_per_seed 10
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_images(root: Path) -> list[Path]:
    files: list[Path] = []
    if root.is_file():
        if root.suffix.lower() in IMG_EXTS:
            return [root]
        return []

    if not root.exists():
        return []

    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    return files


def _safe_open_rgb(path: Path) -> Image.Image | None:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def _fake_like_transform(img: Image.Image, rng: random.Random) -> Image.Image:
    """
    Apply a stack of artifact-like transforms to simulate "fake-ish" look.
    """
    x = img

    # Random resize + resample (softening)
    w, h = x.size
    scale = rng.uniform(0.6, 1.0)
    nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
    x = x.resize((nw, nh), resample=Image.BILINEAR).resize((w, h), resample=Image.BILINEAR)

    # Slight blur
    if rng.random() < 0.9:
        x = x.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.6)))

    # Contrast / sharpness tweaks
    if rng.random() < 0.8:
        x = ImageEnhance.Contrast(x).enhance(rng.uniform(0.75, 1.15))
    if rng.random() < 0.7:
        x = ImageEnhance.Sharpness(x).enhance(rng.uniform(0.4, 1.0))

    # Add mild noise + banding
    arr = np.asarray(x).astype(np.float32)
    noise = rng.uniform(3.0, 10.0) * np.random.default_rng(rng.randint(0, 1_000_000)).standard_normal(arr.shape)
    arr = np.clip(arr + noise, 0, 255)
    # Quantize to reduce color fidelity (banding/compression feel)
    step = rng.choice([2, 4, 8])
    arr = np.round(arr / step) * step
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    x = Image.fromarray(arr, mode="RGB")

    # JPEG re-encode (compression artifacts)
    # (Do it in-memory by saving to bytes and reopening.)
    from io import BytesIO

    q = int(rng.uniform(35, 70))
    buf = BytesIO()
    x.save(buf, format="JPEG", quality=q, optimize=True)
    buf.seek(0)
    x = Image.open(buf).convert("RGB")

    return x


def _real_transform(img: Image.Image, rng: random.Random) -> Image.Image:
    """
    Light augmentation for the REAL class so the model doesn't just learn one exact photo.
    """
    x = img
    if rng.random() < 0.5:
        x = ImageEnhance.Brightness(x).enhance(rng.uniform(0.9, 1.1))
    if rng.random() < 0.5:
        x = ImageEnhance.Color(x).enhance(rng.uniform(0.9, 1.1))
    if rng.random() < 0.3:
        x = x.filter(ImageFilter.UnsharpMask(radius=1, percent=int(rng.uniform(80, 140)), threshold=3))
    return x


def _write_samples(
    seed_images: list[Path],
    out_real: Path,
    out_fake: Path,
    per_seed: int,
    seed: int,
):
    out_real.mkdir(parents=True, exist_ok=True)
    out_fake.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    if not seed_images:
        raise ValueError("No seed images found. Provide --seed_dir pointing to at least one .jpg/.png.")

    idx = 0
    for src in seed_images:
        base = _safe_open_rgb(src)
        if base is None:
            continue

        for _ in range(per_seed):
            # REAL sample
            rimg = _real_transform(base, rng)
            rimg.save(out_real / f"real_{idx:05d}.jpg", quality=92)

            # FAKE-like sample
            fimg = _fake_like_transform(base, rng)
            fimg.save(out_fake / f"fake_{idx:05d}.jpg", quality=92)

            idx += 1

    if idx == 0:
        raise ValueError("Seed images could not be opened. Try different files for --seed_dir.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed_dir",
        required=True,
        help="Folder (or single image file) used as the seed for generating demo data",
    )
    parser.add_argument("--out_dir", default="data", help="Output folder (default: data)")
    parser.add_argument("--train_per_seed", type=int, default=40, help="Generated train samples per seed image (per class)")
    parser.add_argument("--val_per_seed", type=int, default=10, help="Generated val samples per seed image (per class)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_dir = Path(args.seed_dir)
    out_dir = Path(args.out_dir)

    seed_images = _collect_images(seed_dir)

    _write_samples(
        seed_images=seed_images,
        out_real=out_dir / "train" / "real",
        out_fake=out_dir / "train" / "fake",
        per_seed=args.train_per_seed,
        seed=args.seed,
    )
    _write_samples(
        seed_images=seed_images,
        out_real=out_dir / "val" / "real",
        out_fake=out_dir / "val" / "fake",
        per_seed=args.val_per_seed,
        seed=args.seed + 999,
    )

    print("Demo dataset generated successfully.")
    print(f"- Seed images: {len(seed_images)}")
    print(f"- Output: {out_dir.resolve()}")
    print("Next: run train_model.py to export backend/model/deepfake_model.h5")


if __name__ == "__main__":
    main()

