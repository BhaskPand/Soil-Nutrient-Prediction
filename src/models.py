"""
src/models.py  —  All model definitions and the Range-Based ensemble
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, classification_report,
                              mean_absolute_error, mean_squared_error,
                              r2_score)
from sklearn.svm import SVC, SVR
from xgboost import XGBRegressor

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Metrics ────────────────────────────────────────────────────────────────────

def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "r2":   round(float(r2_score(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae":  round(float(mean_absolute_error(y_true, y_pred)), 4),
    }


# ── Stage 1: Range Classifier ──────────────────────────────────────────────────

class RangeClassifier:
    """Random Forest classifier that predicts LOW / MEDIUM / HIGH range."""

    def __init__(self, n_estimators=200, max_depth=8,
                 min_samples_split=5, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            class_weight="balanced",
            random_state=random_state,
        )
        self._fitted = False

    def fit(self, X, y):
        logger.info("Training Range Classifier ...")
        self.model.fit(X, y)
        self._fitted = True
        return self

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X, y, label="eval"):
        preds = self.predict(X)
        acc = accuracy_score(y, preds)
        logger.info(f"[{label}] Classifier accuracy: {acc:.4f}")
        return {"accuracy": acc}


# ── Stage 2: Regression models ─────────────────────────────────────────────────

class PLSRModel:
    def __init__(self, n_components=8, max_iter=500):
        self.model = PLSRegression(n_components=n_components, max_iter=max_iter)

    def fit(self, X, y):
        self.model.fit(X, y.reshape(-1, 1))
        return self

    def predict(self, X):
        return self.model.predict(X).ravel()

    def evaluate(self, X, y):
        return reg_metrics(y, self.predict(X))


class RFRegressorModel:
    def __init__(self, n_estimators=300, max_depth=10,
                 min_samples_split=4, n_jobs=-1, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_split=min_samples_split,
            n_jobs=n_jobs, random_state=random_state,
        )

    def fit(self, X, y):   self.model.fit(X, y);   return self
    def predict(self, X):  return self.model.predict(X)
    def evaluate(self, X, y): return reg_metrics(y, self.predict(X))


class SVRModel:
    def __init__(self, C=100, epsilon=0.1, kernel="rbf", gamma="scale"):
        self.model = SVR(C=C, epsilon=epsilon, kernel=kernel, gamma=gamma)

    def fit(self, X, y):   self.model.fit(X, y);   return self
    def predict(self, X):  return self.model.predict(X)
    def evaluate(self, X, y): return reg_metrics(y, self.predict(X))


class XGBModel:
    def __init__(self, n_estimators=300, max_depth=6, learning_rate=0.05,
                 subsample=0.8, colsample_bytree=0.8,
                 reg_alpha=0.1, reg_lambda=1.0, random_state=42):
        self.model = XGBRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha, reg_lambda=reg_lambda,
            random_state=random_state, verbosity=0,
        )

    def fit(self, X, y, eval_set=None):
        kw = {"eval_set": eval_set, "verbose": False} if eval_set else {}
        self.model.fit(X, y, **kw)
        return self

    def predict(self, X):  return self.model.predict(X)
    def evaluate(self, X, y): return reg_metrics(y, self.predict(X))


# ── Model factory ──────────────────────────────────────────────────────────────

def build_regressors(cfg: dict) -> Dict[str, Any]:
    rc   = cfg.get("regression", {})
    seed = cfg.get("project", {}).get("random_seed", 42)
    names = rc.get("models_to_compare", ["plsr", "random_forest", "svr", "xgboost"])

    registry = {
        "plsr":         lambda: PLSRModel(**rc.get("plsr", {})),
        "random_forest":lambda: RFRegressorModel(
                            **{**rc.get("random_forest", {}), "random_state": seed}),
        "svr":          lambda: SVRModel(**rc.get("svr", {})),
        "xgboost":      lambda: XGBModel(
                            **{**rc.get("xgboost", {}), "random_state": seed}),
    }
    return {n: registry[n]() for n in names if n in registry}


def build_classifier(cfg: dict) -> RangeClassifier:
    cc   = cfg.get("classifier", {})
    seed = cfg.get("project", {}).get("random_seed", 42)
    p    = cc.get("random_forest", {})
    return RangeClassifier(
        n_estimators=p.get("n_estimators", 200),
        max_depth=p.get("max_depth", 8),
        min_samples_split=p.get("min_samples_split", 5),
        random_state=seed,
    )


# ── Ensemble predictor ─────────────────────────────────────────────────────────

class RangeBasedPredictor:
    """
    Combines Stage-1 classifier + Stage-2 per-range regressors.
    Call predict() for end-to-end nitrogen estimation.
    """

    def __init__(self, classifier, regressors: Dict[str, Any], label_encoder):
        self.classifier   = classifier
        self.regressors   = regressors
        self.label_encoder = label_encoder

    def predict(self, X: np.ndarray) -> np.ndarray:
        enc_preds  = self.classifier.predict(X)
        range_lbls = self.label_encoder.inverse_transform(enc_preds)
        y_hat = np.zeros(len(X))
        for rng in np.unique(range_lbls):
            if rng not in self.regressors:
                continue
            mask = range_lbls == rng
            y_hat[mask] = self.regressors[rng].predict(X[mask])
        return y_hat

    def evaluate(self, X: np.ndarray, y: np.ndarray, label="test") -> Dict:
        metrics = reg_metrics(y, self.predict(X))
        logger.info(f"[{label}] {metrics}")
        return metrics
