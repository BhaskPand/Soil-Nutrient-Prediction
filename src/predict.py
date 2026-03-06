"""
src/predict.py  —  Inference pipeline

Usage (terminal)
----------------
    python src/predict.py --input data/raw/new_samples.xlsx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.train import load_all
from utils.logger import get_logger

logger = get_logger(__name__)


class NitrogenPredictor:
    """Load saved artefacts and predict on new spectral samples."""

    def __init__(self, models_dir="models/saved_models"):
        arts = load_all(models_dir)
        self.preprocessor   = arts["preprocessor"]
        self.range_predictor = arts["range_predictor"]
        logger.info("Predictor ready.")

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_proc = self.preprocessor.transform(X)
        return self.range_predictor.predict(X_proc)

    def predict_file(self, file_path: str,
                     target_col: str = "n(kg/ha)") -> pd.DataFrame:
        p = Path(file_path)
        df = pd.read_excel(file_path) if p.suffix in (".xlsx", ".xls") \
             else pd.read_csv(file_path)
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        feat_cols = [c for c in df.columns if c != target_col]
        X = df[feat_cols].values.astype(float)
        df["predicted_N_kg_ha"] = self.predict(X)
        return df


def main():
    parser = argparse.ArgumentParser(description="Soil Nitrogen Predictor")
    parser.add_argument("--input",      required=True)
    parser.add_argument("--output",     default="reports/predictions.csv")
    parser.add_argument("--models-dir", default="models/saved_models")
    args = parser.parse_args()

    predictor  = NitrogenPredictor(args.models_dir)
    results_df = predictor.predict_file(args.input)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.output, index=False)
    logger.info(f"Predictions saved → {args.output}")
    print(results_df["predicted_N_kg_ha"].describe().round(3))


if __name__ == "__main__":
    main()
