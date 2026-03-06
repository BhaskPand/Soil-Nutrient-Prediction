"""
src/data_loader.py  —  Data ingestion and cleaning
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import yaml

from utils.logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load YAML config file."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Configuration loaded from '{config_path}'")
    return cfg


def load_dataset(
    file_path: str,
    target_column: str = "n(kg/ha)",
    wavelength_columns: List[str] = None,
    sheet_name: int = 0,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load Excel file, clean it, and return (X, y).

    Steps
    -----
    1. Load Excel
    2. Clean column names (strip, lowercase, replace spaces)
    3. Convert to numeric
    4. Remove nulls and duplicates
    5. Separate features and target
    """
    logger.info(f"Loading dataset from '{file_path}' ...")
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"\n\nFile not found: '{file_path}'\n"
            f"Please make sure your Excel file is placed in the data/raw/ folder.\n"
        )

    # ── 1. Load ───────────────────────────────────────────────────────────────
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    logger.info(f"Raw shape: {df.shape}")

    # ── 2. Clean column names ─────────────────────────────────────────────────
    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]
    logger.info(f"Cleaned columns: {list(df.columns)}")

    # ── 3. Convert to numeric ─────────────────────────────────────────────────
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── 4. Remove nulls and duplicates ────────────────────────────────────────
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    removed_nulls = before - len(df)
    if removed_nulls:
        logger.warning(f"Removed {removed_nulls} rows with null/inf values.")
    else:
        logger.info("No null or inf values detected.")

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed_dups = before - len(df)
    if removed_dups:
        logger.warning(f"Removed {removed_dups} duplicate rows.")
    else:
        logger.info("No duplicate rows detected.")

    # ── 5. Separate X and y ───────────────────────────────────────────────────
    if target_column not in df.columns:
        raise KeyError(
            f"\n\nTarget column '{target_column}' not found.\n"
            f"Available columns: {list(df.columns)}\n"
            f"Update 'target_column' in configs/config.yaml to match.\n"
        )

    if wavelength_columns:
        # Use only columns listed in config
        missing = [c for c in wavelength_columns if c not in df.columns]
        if missing:
            logger.warning(f"These wavelength columns not found: {missing}")
        spectral_cols = [c for c in wavelength_columns if c in df.columns]
    else:
        # Auto: everything except target
        spectral_cols = [c for c in df.columns if c != target_column]

    X = df[spectral_cols].copy()
    y = df[target_column].copy()

    logger.info(
        f"Dataset ready | samples={len(X)} | features={X.shape[1]} | "
        f"N: min={y.min():.2f}, max={y.max():.2f}, mean={y.mean():.2f}"
    )
    return X, y


def save_processed(X: pd.DataFrame, y: pd.Series, output_dir: str) -> None:
    """Save cleaned X and y to CSV."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    X.to_csv(f"{output_dir}/X_processed.csv", index=False)
    y.to_csv(f"{output_dir}/y_processed.csv", index=False)
    logger.info(f"Processed data saved to '{output_dir}'")
