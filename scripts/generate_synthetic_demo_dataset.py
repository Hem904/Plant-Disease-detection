#!/usr/bin/env python3
"""Generate a small synthetic leaf-image dataset for demonstration purposes.

IMPORTANT: this generates *synthetic* images (colored, noisy, textured
squares) — not real photographs of plant leaves. It exists so the full
pipeline can be run and produce genuine, reproducible metrics on a
machine with no real dataset downloaded, per the project's "no
fabricated metrics" requirement: if we can't run on real data here, we
say so and provide a synthetic path instead of inventing numbers.

To get results that reflect real-world performance, replace
``data/raw/`` with an actual leaf-image dataset (see data/README.md)
and re-run scripts/prepare_data.py / train.py / evaluate.py.

Usage
-----
    python scripts/generate_synthetic_demo_dataset.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


# (base RGB color, texture frequency, texture amplitude) per synthetic class.
# Overlapping color/texture ranges are intentional so the demo isn't
# trivially 100% separable -- it approximates the kind of ambiguity
# real disease classes have (similar coloration, different texture).
_CLASS_SPECS = {
    "Healthy": {"color": (60, 150, 55), "freq": 0.15, "amplitude": 12},
    "Early_Blight": {"color": (110, 120, 50), "freq": 0.35, "amplitude": 28},
    "Late_Blight": {"color": (90, 100, 60), "freq": 0.5, "amplitude": 34},
    "Bacterial_Spot": {"color": (95, 130, 60), "freq": 0.6, "amplitude": 22},
}


def _make_textured_leaf(
    size: int, color: tuple[int, int, int], freq: float, amplitude: float, rng: np.random.RandomState
) -> np.ndarray:
    """Synthesize a leaf-like RGB square: base color + periodic texture + noise + a gray background."""
    yy, xx = np.mgrid[0:size, 0:size]
    texture = amplitude * np.sin(freq * xx) * np.cos(freq * yy)

    leaf = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        leaf[:, :, c] = color[c] + texture

    noise = rng.randn(size, size, 3) * 10
    leaf = leaf + noise

    # Circular leaf mask on a neutral gray background so segmentation has
    # a real foreground/background distinction to work with.
    center = size // 2
    radius = int(size * 0.4)
    mask = (xx - center) ** 2 + (yy - center) ** 2 <= radius**2

    background = np.full((size, size, 3), 170, dtype=np.float32)
    background += rng.randn(size, size, 3) * 6

    image = np.where(mask[..., None], leaf, background)
    return np.clip(image, 0, 255).astype(np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic demo leaf dataset.")
    parser.add_argument("--output-dir", type=str, default="data/raw")
    parser.add_argument("--images-per-class", type=int, default=60)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite", action="store_true", help="Delete the output directory first if it exists."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(args.seed)

    for class_name, spec in _CLASS_SPECS.items():
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.images_per_class):
            image = _make_textured_leaf(
                args.image_size, spec["color"], spec["freq"], spec["amplitude"], rng
            )
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(class_dir / f"{class_name.lower()}_{i:03d}.jpg"), bgr)

    total = len(_CLASS_SPECS) * args.images_per_class
    print(f"Generated {total} synthetic images across {len(_CLASS_SPECS)} classes in {output_dir}")
    print("NOTE: these are synthetic images for pipeline demonstration, not real leaf photographs.")


if __name__ == "__main__":
    main()
