"""Shared pytest fixtures: synthetic images and a tiny synthetic dataset.

Tests never require the real dataset in data/raw/ — everything here is
generated on the fly so the software can be validated in CI or on a
fresh machine with no data downloaded.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from plant_disease.config import load_config


@pytest.fixture(scope="session")
def config():
    """Load the real project config (paths resolved relative to project root)."""
    return load_config("configs/config.yaml")


@pytest.fixture
def synthetic_rgb_image() -> np.ndarray:
    """A small deterministic RGB image with a green square on a gray background."""
    rng = np.random.RandomState(0)
    img = np.full((96, 96, 3), 180, dtype=np.int16)
    img[24:72, 24:72] = [40, 150, 40]
    noise = (rng.randn(96, 96, 3) * 5).astype(np.int16)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


@pytest.fixture
def synthetic_image_path(tmp_path: Path, synthetic_rgb_image: np.ndarray) -> Path:
    """Write the synthetic RGB image to disk as a JPEG and return its path."""
    path = tmp_path / "leaf.jpg"
    bgr = cv2.cvtColor(synthetic_rgb_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)
    return path


@pytest.fixture
def corrupted_image_path(tmp_path: Path) -> Path:
    """A file with an image extension but invalid/corrupted content."""
    path = tmp_path / "corrupted.jpg"
    path.write_bytes(b"this is not a valid jpeg file")
    return path


@pytest.fixture
def synthetic_dataset_dir(tmp_path: Path) -> Path:
    """Build a tiny 3-class directory-per-class dataset with a corrupted file mixed in."""
    rng = np.random.RandomState(1)
    raw_dir = tmp_path / "raw"
    class_colors = {
        "Healthy": (40, 160, 40),
        "Disease_A": (150, 100, 40),
        "Disease_B": (110, 70, 130),
    }
    for class_name, color in class_colors.items():
        class_dir = raw_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(8):
            img = np.full((48, 48, 3), color, dtype=np.int16)
            noise = (rng.randn(48, 48, 3) * 15).astype(np.int16)
            img = np.clip(img + noise, 0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(class_dir / f"{class_name}_{i}.jpg"), bgr)
        # one corrupted file per class to exercise corruption handling
        (class_dir / "corrupted.jpg").write_bytes(b"not an image")
    return raw_dir
