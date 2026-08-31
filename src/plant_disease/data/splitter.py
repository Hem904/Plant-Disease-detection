"""Deterministic train/validation/test splitting.

Splitting happens on the (path, label) table, before any feature
extraction or scaling takes place, so there is no risk of information
from validation/test images leaking into training-time statistics.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class SplitError(Exception):
    """Raised when a requested split is not achievable given the data/config."""


def split_dataset(
    df: pd.DataFrame,
    test_size: float,
    val_size: float,
    seed: int,
    stratify: bool = True,
    label_col: str = "label",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a (path, label) DataFrame into train/val/test partitions.

    ``val_size`` is interpreted as a fraction of the data *remaining
    after* the test split is removed, matching the intuitive reading
    of "15% test, 15% validation" in the config file.

    Parameters
    ----------
    df:
        DataFrame with at least a ``label_col`` column.
    test_size:
        Fraction of the full dataset reserved for the test set.
    val_size:
        Fraction of the remaining (non-test) data reserved for validation.
    seed:
        Random seed for reproducibility.
    stratify:
        Whether to stratify splits by class label. Disabled
        automatically (with a warning) for classes too small to
        stratify.
    label_col:
        Name of the label column.

    Returns
    -------
    (train_df, val_df, test_df)
    """
    if not 0 < test_size < 1:
        raise SplitError(f"test_size must be in (0, 1), got {test_size}")
    if not 0 < val_size < 1:
        raise SplitError(f"val_size must be in (0, 1), got {val_size}")

    labels = df[label_col]
    class_counts = labels.value_counts()

    # Stratified splitting requires at least 2 members per class per split.
    # With very small classes this can fail; fall back to unstratified in
    # that case rather than crashing the whole pipeline.
    can_stratify = stratify and class_counts.min() >= 2
    if stratify and not can_stratify:
        logger.warning(
            "Disabling stratification: smallest class has only %d sample(s).",
            class_counts.min(),
        )

    strat_col = labels if can_stratify else None
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=strat_col,
    )

    train_val_labels = train_val_df[label_col]
    train_val_counts = train_val_labels.value_counts()
    can_stratify_2 = can_stratify and train_val_counts.min() >= 2
    strat_col_2 = train_val_labels if can_stratify_2 else None

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        random_state=seed,
        stratify=strat_col_2,
    )

    logger.info(
        "Split dataset: train=%d, val=%d, test=%d (stratified=%s)",
        len(train_df),
        len(val_df),
        len(test_df),
        can_stratify,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
