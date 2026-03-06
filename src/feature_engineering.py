"""
src/feature_engineering.py  —  Range labels and data splitting
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from utils.logger import get_logger

logger = get_logger(__name__)

RANGES = ["LOW", "MEDIUM", "HIGH"]


def assign_ranges(
    y: np.ndarray | pd.Series,
    low_upper: float = 33.0,
    high_lower: float = 66.0,
) -> np.ndarray:
    """
    Bin nitrogen values into LOW / MEDIUM / HIGH.
        N < low_upper            → LOW
        low_upper <= N < high_lower → MEDIUM
        N >= high_lower          → HIGH
    """
    y_arr = np.asarray(y, dtype=float)
    labels = np.full(len(y_arr), "MEDIUM", dtype=object)
    labels[y_arr <  low_upper]  = "LOW"
    labels[y_arr >= high_lower] = "HIGH"
    counts = {r: int((labels == r).sum()) for r in RANGES}
    logger.info(f"Range distribution: {counts}")
    return labels


def encode_labels(labels: np.ndarray) -> Tuple[np.ndarray, LabelEncoder]:
    """Integer-encode range labels."""
    le = LabelEncoder()
    le.fit(RANGES)
    return le.transform(labels), le


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    val_size:  float = 0.1,
    random_state: int = 42,
    stratify: bool = True,
) -> Dict[str, np.ndarray]:
    """Three-way split: train / val / test with optional stratification."""
    strat = labels if stratify else None
    X_tv, X_test, y_tv, y_test, l_tv, l_test = train_test_split(
        X, y, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=strat,
    )
    val_frac = val_size / (1.0 - test_size)
    strat_tv = l_tv if stratify else None
    X_train, X_val, y_train, y_val, l_train, l_val = train_test_split(
        X_tv, y_tv, l_tv,
        test_size=val_frac,
        random_state=random_state,
        stratify=strat_tv,
    )
    logger.info(
        f"Split → train={len(X_train)} | val={len(X_val)} | test={len(X_test)}"
    )
    return dict(
        X_train=X_train, X_val=X_val,   X_test=X_test,
        y_train=y_train, y_val=y_val,   y_test=y_test,
        l_train=l_train, l_val=l_val,   l_test=l_test,
    )


def by_range(X: np.ndarray, y: np.ndarray, labels: np.ndarray) -> Dict:
    """Split arrays into per-range subsets."""
    return {
        r: {"X": X[labels == r], "y": y[labels == r]}
        for r in RANGES if (labels == r).any()
    }
