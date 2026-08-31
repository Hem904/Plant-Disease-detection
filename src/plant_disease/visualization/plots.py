"""Figure-generation functions.

Every function here builds a matplotlib Figure and saves it to disk;
none display interactively (``matplotlib.use("Agg")``-safe), so they
work identically in scripts, tests, and headless CI.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plant_disease.segmentation.kmeans import SegmentationResult

logger = logging.getLogger(__name__)


def _save(fig: plt.Figure, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Saved figure to %s", output_path)


def plot_class_distribution(distribution_df: pd.DataFrame, output_path: str | Path) -> None:
    """Bar chart of per-class image counts."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=distribution_df, x="class", y="count", ax=ax, hue="class", legend=False)
    ax.set_title("Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Images")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, output_path)


def plot_confusion_matrix(
    confusion_matrix: np.ndarray | list[list[int]],
    class_names: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> None:
    """Heatmap of a confusion matrix."""
    cm = np.array(confusion_matrix)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names))))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    _save(fig, output_path)


def plot_segmentation_result(result: SegmentationResult, output_path: str | Path) -> None:
    """Four-panel figure: original, K-Means clustered image, mask, extracted region."""
    n_clusters = result.cluster_centers.shape[0]
    # Recolor each cluster by its mean RGB (computed from the original image, not the
    # clustering color space) so the "clustered image" panel is visually interpretable.
    clustered_rgb = np.zeros_like(result.original)
    for cluster_idx in range(n_clusters):
        cluster_mask = result.labels == cluster_idx
        if not np.any(cluster_mask):
            continue
        mean_color = result.original[cluster_mask].mean(axis=0)
        clustered_rgb[cluster_mask] = mean_color

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = [
        (result.original, "Original"),
        (clustered_rgb.astype(np.uint8), f"K-Means Clusters (leaf=cluster {result.leaf_cluster})"),
        (result.mask, "Segmentation Mask"),
        (result.segmented_region, "Extracted Leaf Region"),
    ]
    for ax, (img, title) in zip(axes, panels):
        cmap = "gray" if img.ndim == 2 else None
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    _save(fig, output_path)


def plot_model_comparison(
    model_names: list[str],
    macro_f1_scores: list[float],
    output_path: str | Path,
    title: str = "Model Comparison (Validation Macro F1)",
) -> None:
    """Bar chart comparing macro F1 across model families."""
    fig, ax = plt.subplots(figsize=(7, 5))
    order = np.argsort(macro_f1_scores)[::-1]
    sorted_names = [model_names[i] for i in order]
    sorted_scores = [macro_f1_scores[i] for i in order]
    sns.barplot(x=sorted_names, y=sorted_scores, hue=sorted_names, legend=False, ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro F1")
    ax.set_title(title)
    for i, score in enumerate(sorted_scores):
        ax.text(i, score + 0.01, f"{score:.3f}", ha="center")
    _save(fig, output_path)


def plot_feature_importance(
    importance: dict[str, float], output_path: str | Path, top_k: int = 15
) -> None:
    """Horizontal bar chart of the top-k most important features."""
    sorted_items = sorted(importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    names = [k for k, _ in sorted_items][::-1]
    values = [v for _, v in sorted_items][::-1]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(names))))
    ax.barh(names, values, color="steelblue")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {len(names)} Feature Importances")
    _save(fig, output_path)
