"""Configuration loading utilities.

All magic numbers and tunable parameters for the pipeline live in
``configs/config.yaml``. This module loads that file into a set of
small, typed dataclasses so the rest of the codebase gets IDE
autocompletion and validation instead of passing raw dictionaries
around.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Raised when the configuration file is missing or malformed."""


@dataclass(frozen=True)
class PathsConfig:
    raw_data_dir: str
    processed_data_dir: str
    models_dir: str
    outputs_dir: str
    figures_dir: str
    metrics_dir: str
    model_filename: str
    label_encoder_filename: str
    metadata_filename: str

    def resolve(self, project_root: Path) -> "ResolvedPaths":
        """Resolve all relative paths against ``project_root``."""
        return ResolvedPaths(
            raw_data_dir=project_root / self.raw_data_dir,
            processed_data_dir=project_root / self.processed_data_dir,
            models_dir=project_root / self.models_dir,
            outputs_dir=project_root / self.outputs_dir,
            figures_dir=project_root / self.figures_dir,
            metrics_dir=project_root / self.metrics_dir,
            model_path=project_root / self.models_dir / self.model_filename,
            label_encoder_path=project_root / self.models_dir / self.label_encoder_filename,
            metadata_path=project_root / self.models_dir / self.metadata_filename,
        )


@dataclass(frozen=True)
class ResolvedPaths:
    raw_data_dir: Path
    processed_data_dir: Path
    models_dir: Path
    outputs_dir: Path
    figures_dir: Path
    metrics_dir: Path
    model_path: Path
    label_encoder_path: Path
    metadata_path: Path

    def ensure_dirs(self) -> None:
        for directory in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.models_dir,
            self.outputs_dir,
            self.figures_dir,
            self.metrics_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DatasetConfig:
    supported_extensions: list[str]
    min_images_per_class: int
    test_size: float
    val_size: float
    stratify: bool


@dataclass(frozen=True)
class PreprocessingConfig:
    image_size: tuple[int, int]
    gaussian_blur_kernel: int
    color_space: str
    clip_limit: float
    clahe_tile_grid: tuple[int, int]


@dataclass(frozen=True)
class SegmentationConfig:
    n_clusters: int
    kmeans_n_init: int
    kmeans_max_iter: int
    color_space: str
    morphology_kernel_size: int
    morphology_iterations: int


@dataclass(frozen=True)
class GLCMConfig:
    distances: list[int]
    angles_deg: list[int]
    levels: int
    gray_levels_reduced: int
    symmetric: bool
    normed: bool
    properties: list[str]


@dataclass(frozen=True)
class ColorConfig:
    color_spaces: list[str]


@dataclass(frozen=True)
class TrainingConfig:
    cv_folds: int
    scoring: str
    n_jobs: int
    verbose: int = 0


@dataclass(frozen=True)
class ApiConfig:
    host: str
    port: int
    max_upload_mb: int
    top_k: int


@dataclass(frozen=True)
class Config:
    seed: int
    paths: PathsConfig
    dataset: DatasetConfig
    preprocessing: PreprocessingConfig
    segmentation: SegmentationConfig
    glcm: GLCMConfig
    color: ColorConfig
    training: TrainingConfig
    models: dict[str, Any]
    api: ApiConfig
    project_root: Path = field(repr=False)

    @property
    def resolved_paths(self) -> ResolvedPaths:
        return self.paths.resolve(self.project_root)


def _require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Missing required config key '{key}' in section '{section}'")
    return mapping[key]


def load_config(config_path: str | Path = "configs/config.yaml") -> Config:
    """Load and validate the YAML configuration file.

    Parameters
    ----------
    config_path:
        Path to the YAML config file, absolute or relative to the
        current working directory.

    Returns
    -------
    Config
        A fully populated, immutable configuration object.

    Raises
    ------
    ConfigError
        If the file is missing, empty, or missing required keys.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not raw:
        raise ConfigError(f"Config file is empty: {config_path}")

    # The project root is assumed to be the parent of the `configs/` directory
    # unless the config file lives elsewhere, in which case we fall back to cwd.
    if config_path.parent.name == "configs":
        project_root = config_path.parent.parent.resolve()
    else:
        project_root = Path.cwd().resolve()

    try:
        paths_raw = _require(raw, "paths", "root")
        dataset_raw = _require(raw, "dataset", "root")
        preprocessing_raw = _require(raw, "preprocessing", "root")
        segmentation_raw = _require(raw, "segmentation", "root")
        glcm_raw = _require(raw, "glcm", "root")
        color_raw = _require(raw, "color", "root")
        training_raw = _require(raw, "training", "root")
        api_raw = _require(raw, "api", "root")

        config = Config(
            seed=int(_require(raw, "seed", "root")),
            paths=PathsConfig(**paths_raw),
            dataset=DatasetConfig(**dataset_raw),
            preprocessing=PreprocessingConfig(
                image_size=tuple(preprocessing_raw["image_size"]),
                gaussian_blur_kernel=preprocessing_raw["gaussian_blur_kernel"],
                color_space=preprocessing_raw["color_space"],
                clip_limit=preprocessing_raw["clip_limit"],
                clahe_tile_grid=tuple(preprocessing_raw["clahe_tile_grid"]),
            ),
            segmentation=SegmentationConfig(**segmentation_raw),
            glcm=GLCMConfig(**glcm_raw),
            color=ColorConfig(**color_raw),
            training=TrainingConfig(**training_raw),
            models=_require(raw, "models", "root"),
            api=ApiConfig(**api_raw),
            project_root=project_root,
        )
    except TypeError as exc:
        raise ConfigError(f"Malformed configuration section: {exc}") from exc

    logger.debug("Loaded configuration from %s (project_root=%s)", config_path, project_root)
    return config
