"""
src/train.py  —  Training logic and artefact persistence
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np

from src.feature_engineering import RANGES, by_range
from src.models import (RangeBasedPredictor, build_classifier,
                         build_regressors, reg_metrics)
from utils.logger import get_logger, section

logger = get_logger(__name__)


# ── Train classifier ───────────────────────────────────────────────────────────

def train_classifier(cfg, X_train, l_train_enc, X_val, l_val_enc):
    clf = build_classifier(cfg)
    clf.fit(X_train, l_train_enc)
    clf.evaluate(X_train, l_train_enc, label="train")
    clf.evaluate(X_val,   l_val_enc,   label="val")
    return clf


# ── Train and compare regressors ───────────────────────────────────────────────

def train_regressors(cfg, X_train, y_train, l_train,
                          X_val,   y_val,   l_val) -> Dict:
    """Train all models per range, return comparison results."""
    section(logger, "Regressor Comparison")
    train_sets = by_range(X_train, y_train, l_train)
    val_sets   = by_range(X_val,   y_val,   l_val)
    results: Dict[str, Dict] = {}

    for rng in RANGES:
        if rng not in train_sets:
            continue
        logger.info(f"\n--- Range: {rng} ---")
        results[rng] = {}
        Xr, yr = train_sets[rng]["X"], train_sets[rng]["y"]
        Xv = val_sets.get(rng, {}).get("X", Xr)
        yv = val_sets.get(rng, {}).get("y", yr)

        models = build_regressors(cfg)
        for name, model in models.items():
            try:
                if name == "xgboost":
                    model.fit(Xr, yr, eval_set=[(Xv, yv)])
                else:
                    model.fit(Xr, yr)
                metrics = model.evaluate(Xv, yv)
                logger.info(f"  {name}: {metrics}")
                results[rng][name] = {"model": model, "metrics": metrics}
            except Exception as e:
                logger.error(f"  {name} failed: {e}")

    return results


def select_best(results: Dict, metric="r2") -> Dict[str, Tuple[str, Any]]:
    """Pick best model per range."""
    higher = metric in ("r2",)
    best = {}
    for rng, models in results.items():
        if not models:
            continue
        scores = {n: v["metrics"][metric] for n, v in models.items()
                  if metric in v["metrics"]}
        winner = max(scores, key=scores.get) if higher else min(scores, key=scores.get)
        best[rng] = (winner, models[winner]["model"])
        logger.info(f"Best [{rng}]: {winner} ({metric}={scores[winner]:.4f})")
    return best


# ── Save / load artefacts ──────────────────────────────────────────────────────

def save_all(preprocessor, classifier, label_encoder,
             best_regressors, range_predictor,
             models_dir="models/saved_models"):
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    _save(preprocessor,    models_dir, "preprocessor.joblib")
    _save(classifier,      models_dir, "classifier.joblib")
    _save(label_encoder,   models_dir, "label_encoder.joblib")
    _save(range_predictor, models_dir, "range_predictor.joblib")
    for rng, (name, model) in best_regressors.items():
        _save(model, models_dir, f"regressor_{rng.lower()}.joblib")
    logger.info(f"All artefacts saved to '{models_dir}'")


def load_all(models_dir="models/saved_models") -> Dict:
    return {
        "preprocessor":   _load(models_dir, "preprocessor.joblib"),
        "classifier":     _load(models_dir, "classifier.joblib"),
        "label_encoder":  _load(models_dir, "label_encoder.joblib"),
        "range_predictor":_load(models_dir, "range_predictor.joblib"),
    }


def _save(obj, directory, filename):
    path = os.path.join(directory, filename)
    joblib.dump(obj, path, compress=3)
    logger.info(f"  Saved → {filename}")


def _load(directory, filename):
    path = os.path.join(directory, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Artefact not found: {path}")
    return joblib.load(path)
