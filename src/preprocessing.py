"""
src/preprocessing.py  —  Spectral preprocessing pipeline
SNV → Savitzky-Golay → StandardScaler → PCA
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Individual transforms ──────────────────────────────────────────────────────

def apply_snv(X: np.ndarray) -> np.ndarray:
    """
    Standard Normal Variate normalisation.
    Removes scatter effects by centring and scaling each spectrum individually.
    """
    mean = X.mean(axis=1, keepdims=True)
    std  = X.std(axis=1,  keepdims=True)
    std  = np.where(std == 0, 1e-8, std)
    return (X - mean) / std


def apply_savgol(
    X: np.ndarray,
    window_length: int = 7,
    polyorder: int = 2,
    deriv: int = 1,
) -> np.ndarray:
    """
    Savitzky-Golay smoothing + 1st derivative.
    Sharpens absorption features and removes baseline drift.
    """
    n_feat = X.shape[1]
    # Ensure window is odd and smaller than n_features
    if window_length >= n_feat:
        window_length = n_feat - 1 if n_feat % 2 == 0 else n_feat - 2
    if window_length % 2 == 0:
        window_length -= 1
    window_length = max(window_length, polyorder + 2)

    return savgol_filter(
        X, window_length=window_length,
        polyorder=polyorder, deriv=deriv, axis=1
    )


# ── Pipeline class ─────────────────────────────────────────────────────────────

class SpectralPreprocessor:
    """
    Full spectral preprocessing pipeline.

    Usage
    -----
        pre = SpectralPreprocessor()
        X_train_proc = pre.fit_transform(X_train)
        X_test_proc  = pre.transform(X_test)
    """

    def __init__(
        self,
        apply_snv: bool = True,
        apply_savgol: bool = True,
        savgol_window: int = 7,
        savgol_polyorder: int = 2,
        savgol_deriv: int = 1,
        apply_scaler: bool = True,
        apply_pca: bool = True,
        pca_variance_threshold: float = 0.95,
        random_state: int = 42,
    ):
        self.apply_snv            = apply_snv
        self.apply_savgol         = apply_savgol
        self.savgol_window        = savgol_window
        self.savgol_polyorder     = savgol_polyorder
        self.savgol_deriv         = savgol_deriv
        self.apply_scaler         = apply_scaler
        self.apply_pca            = apply_pca
        self.pca_variance_threshold = pca_variance_threshold
        self.random_state         = random_state

        self.scaler_: Optional[StandardScaler] = None
        self.pca_:    Optional[PCA]            = None
        self.n_components_: Optional[int]      = None
        self._fitted = False

    def fit(self, X: pd.DataFrame | np.ndarray) -> "SpectralPreprocessor":
        X_np = self._to_numpy(X)
        X_proc = self._fixed_transforms(X_np)

        if self.apply_scaler:
            self.scaler_ = StandardScaler()
            X_proc = self.scaler_.fit_transform(X_proc)

        if self.apply_pca:
            # Find minimum components for variance threshold
            pca_full = PCA(random_state=self.random_state)
            pca_full.fit(X_proc)
            cumvar = np.cumsum(pca_full.explained_variance_ratio_)
            n = int(np.searchsorted(cumvar, self.pca_variance_threshold) + 1)
            n = min(n, X_proc.shape[1])
            self.pca_ = PCA(n_components=n, random_state=self.random_state)
            self.pca_.fit(X_proc)
            self.n_components_ = n
            logger.info(
                f"PCA: {n} components retain "
                f"{cumvar[n-1]*100:.1f}% variance."
            )

        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        X_np = self._to_numpy(X)
        X_proc = self._fixed_transforms(X_np)
        if self.apply_scaler and self.scaler_:
            X_proc = self.scaler_.transform(X_proc)
        if self.apply_pca and self.pca_:
            X_proc = self.pca_.transform(X_proc)
        return X_proc

    def fit_transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def _fixed_transforms(self, X: np.ndarray) -> np.ndarray:
        if self.apply_snv:
            X = apply_snv(X)
        if self.apply_savgol:
            X = apply_savgol(
                X,
                window_length=self.savgol_window,
                polyorder=self.savgol_polyorder,
                deriv=self.savgol_deriv,
            )
        return X

    @staticmethod
    def _to_numpy(X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.values.astype(np.float64)
        return np.asarray(X, dtype=np.float64)

    @property
    def pca_explained_variance_ratio(self) -> Optional[np.ndarray]:
        return self.pca_.explained_variance_ratio_ if self.pca_ else None


def build_preprocessor(cfg: dict) -> SpectralPreprocessor:
    """Build SpectralPreprocessor from config dict."""
    p = cfg.get("preprocessing", {})
    return SpectralPreprocessor(
        apply_snv=p.get("apply_snv", True),
        apply_savgol=p.get("apply_savgol", True),
        savgol_window=p.get("savgol_window", 7),
        savgol_polyorder=p.get("savgol_polyorder", 2),
        savgol_deriv=p.get("savgol_deriv", 1),
        apply_scaler=p.get("apply_standard_scaler", True),
        apply_pca=p.get("apply_pca", True),
        pca_variance_threshold=p.get("pca_variance_threshold", 0.95),
        random_state=cfg.get("project", {}).get("random_seed", 42),
    )
