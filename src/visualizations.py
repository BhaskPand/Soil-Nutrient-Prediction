"""
src/visualizations.py  —  All plotting functions
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)
COLORS = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]


def _save(fig, figures_dir, filename):
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(figures_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved figure → {path}")


def plot_raw_spectra(X: pd.DataFrame, y: pd.Series,
                     low_upper=33, high_lower=66,
                     n=50, figures_dir="reports/figures"):
    fig, ax = plt.subplots(figsize=(13, 5))
    idx = np.random.choice(len(X), size=min(n, len(X)), replace=False)
    for i in idx:
        nval = y.iloc[i]
        c = "#10B981" if nval < low_upper else ("#EF4444" if nval >= high_lower else "#F59E0B")
        ax.plot(range(X.shape[1]), X.iloc[i].values, color=c, alpha=0.35, lw=0.9)
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0],[0], color="#10B981", lw=2, label="LOW"),
        Line2D([0],[0], color="#F59E0B", lw=2, label="MEDIUM"),
        Line2D([0],[0], color="#EF4444", lw=2, label="HIGH"),
    ])
    ax.set_xticklabels([])
    ax.set_xlabel("Wavelength Channels"); ax.set_ylabel("Reflectance")
    ax.set_title("Raw Spectral Curves by Nitrogen Range", fontweight="bold")
    ax.grid(True, alpha=0.3)
    _save(fig, figures_dir, "01_raw_spectra.png")


def plot_processed_spectra(X_proc: np.ndarray, n=50,
                            figures_dir="reports/figures"):
    fig, ax = plt.subplots(figsize=(13, 5))
    idx = np.random.choice(len(X_proc), size=min(n, len(X_proc)), replace=False)
    for i in idx:
        ax.plot(X_proc[i], color="#8B5CF6", alpha=0.35, lw=0.9)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("PCA Components"); ax.set_ylabel("Score")
    ax.set_title("Processed Spectra (SNV + SG Derivative → PCA)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    _save(fig, figures_dir, "02_processed_spectra.png")


def plot_nitrogen_distribution(y, low_upper=33, high_lower=66,
                                figures_dir="reports/figures"):
    y_arr = np.asarray(y)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(y_arr, bins=30, color="#2563EB", edgecolor="white", alpha=0.85)
    ax.axvline(low_upper,  color="#F59E0B", lw=2, ls="--", label=f"LOW/MED  ({low_upper})")
    ax.axvline(high_lower, color="#EF4444", lw=2, ls="--", label=f"MED/HIGH ({high_lower})")
    stats = f"n={len(y_arr)}\nmean={y_arr.mean():.1f}\nstd={y_arr.std():.1f}"
    ax.text(0.97, 0.97, stats, transform=ax.transAxes, va="top", ha="right",
            fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax.set_xlabel("Nitrogen (kg/ha)"); ax.set_ylabel("Count")
    ax.set_title("Nitrogen Distribution", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    _save(fig, figures_dir, "03_nitrogen_distribution.png")


def plot_pca_variance(evr: np.ndarray, figures_dir="reports/figures"):
    cumvar = np.cumsum(evr)
    comps  = np.arange(1, len(evr) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    a1.bar(comps, evr * 100, color="#2563EB", edgecolor="white", alpha=0.85)
    a1.set_xlabel("Component"); a1.set_ylabel("Variance (%)")
    a1.set_title("PCA Scree Plot", fontweight="bold"); a1.grid(True, alpha=0.3, axis="y")
    a2.plot(comps, cumvar * 100, color="#EF4444", marker="o", ms=4, lw=2)
    a2.axhline(95, color="#F59E0B", ls="--", lw=1.5, label="95% threshold")
    a2.fill_between(comps, cumvar * 100, alpha=0.15, color="#EF4444")
    a2.set_xlabel("Component"); a2.set_ylabel("Cumulative Variance (%)")
    a2.set_title("Cumulative PCA Variance", fontweight="bold")
    a2.legend(); a2.grid(True, alpha=0.3)
    fig.suptitle("PCA Dimensionality Reduction", fontweight="bold", fontsize=14)
    _save(fig, figures_dir, "04_pca_variance.png")


def plot_actual_vs_predicted(y_true, y_pred, model_name="Model",
                              r2=None, rmse=None,
                              figures_dir="reports/figures",
                              filename="05_actual_vs_predicted.png"):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_true, y_pred, alpha=0.6, s=40, color="#2563EB",
               edgecolors="white", lw=0.4)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.8, label="Perfect fit")
    info = []
    if r2   is not None: info.append(f"R²   = {r2:.4f}")
    if rmse is not None: info.append(f"RMSE = {rmse:.4f}")
    if info:
        ax.text(0.05, 0.95, "\n".join(info), transform=ax.transAxes,
                va="top", fontsize=11,
                bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    ax.set_xlabel("Actual N (kg/ha)"); ax.set_ylabel("Predicted N (kg/ha)")
    ax.set_title(f"Actual vs Predicted — {model_name}", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3)
    _save(fig, figures_dir, filename)


def plot_model_comparison(comparison: Dict, metric="r2",
                           figures_dir="reports/figures"):
    ranges      = list(comparison.keys())
    model_names = sorted({m for v in comparison.values() for m in v})
    x     = np.arange(len(ranges))
    width = 0.18
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, name in enumerate(model_names):
        vals   = [comparison[r].get(name, 0) for r in ranges]
        offset = (i - len(model_names) / 2 + 0.5) * width
        bars   = ax.bar(x + offset, vals, width, label=name,
                        color=COLORS[i % len(COLORS)], edgecolor="white", alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    if metric == "r2":
        ax.axhline(0.75, color="green",  ls=":", lw=1.5, label="Target min 0.75")
        ax.axhline(0.80, color="orange", ls=":", lw=1.5, label="Target max 0.80")
    ax.set_xticks(x); ax.set_xticklabels(ranges, fontsize=12)
    ax.set_ylabel(metric.upper())
    ax.set_title(f"Model Comparison — {metric.upper()} per Range", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    _save(fig, figures_dir, f"06_model_comparison_{metric}.png")


def plot_residuals(y_true, y_pred, model_name="Model",
                   figures_dir="reports/figures"):
    resid = y_true - y_pred
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    a1.scatter(y_pred, resid, alpha=0.6, s=35, color="#2563EB",
               edgecolors="white", lw=0.4)
    a1.axhline(0, color="red", ls="--", lw=1.5)
    a1.set_xlabel("Predicted"); a1.set_ylabel("Residual")
    a1.set_title("Residuals vs Fitted", fontweight="bold"); a1.grid(True, alpha=0.3)
    a2.hist(resid, bins=25, color="#10B981", edgecolor="white", alpha=0.85)
    a2.axvline(0, color="red", ls="--", lw=1.5)
    a2.set_xlabel("Residual"); a2.set_ylabel("Count")
    a2.set_title("Residuals Distribution", fontweight="bold"); a2.grid(True, alpha=0.3, axis="y")
    fig.suptitle(f"Residual Analysis — {model_name}", fontweight="bold", fontsize=14)
    _save(fig, figures_dir, "07_residuals.png")
