"""
src/pipelines/training_pipeline.py
------------------------------------
Smart Global Model Training Pipeline for Soil Nitrogen ML.

Run from the PROJECT ROOT folder:
    python src\pipelines\training_pipeline.py
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import joblib
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

from src.data_loader import load_config, load_dataset, save_processed
from src.preprocessing import build_preprocessor
from src.visualizations import (
    plot_raw_spectra, plot_nitrogen_distribution,
    plot_pca_variance, plot_actual_vs_predicted, plot_residuals
)
from utils.logger import get_logger, section

logger = get_logger(__name__)


def calc_metrics(y_true, y_pred, label=""):
    r2   = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    logger.info(f"  [{label}]  R²={r2:.4f}   RMSE={rmse:.4f}   MAE={mae:.4f}")
    return {"r2": r2, "rmse": rmse, "mae": mae}


def get_models(n_pls=6, seed=42):
    return {
        "PLSR":              PLSRegression(n_components=n_pls, max_iter=1000),
        "SVR_rbf":           SVR(C=200, epsilon=0.1, kernel="rbf",    gamma="scale"),
        "SVR_linear":        SVR(C=100, epsilon=0.1, kernel="linear"),
        "RandomForest":      RandomForestRegressor(
                                n_estimators=500, max_depth=None,
                                min_samples_split=3, n_jobs=-1, random_state=seed),
        "GradientBoosting":  GradientBoostingRegressor(
                                n_estimators=300, max_depth=4,
                                learning_rate=0.05, subsample=0.8, random_state=seed),
        "XGBoost":           XGBRegressor(
                                n_estimators=500, max_depth=4, learning_rate=0.03,
                                subsample=0.8, colsample_bytree=0.8,
                                reg_alpha=0.1, reg_lambda=2.0,
                                random_state=seed, verbosity=0),
        "XGBoost_v2":        XGBRegressor(
                                n_estimators=300, max_depth=6, learning_rate=0.05,
                                subsample=0.9, colsample_bytree=0.9,
                                reg_alpha=0.05, reg_lambda=1.0,
                                random_state=seed, verbosity=0),
    }


def run(config_path="configs/config.yaml"):

    # 0. Config
    section(logger, "Soil Nitrogen ML — Smart Training Pipeline")
    cfg  = load_config(config_path)
    seed = cfg["project"]["random_seed"]
    np.random.seed(seed)
    fig_dir   = cfg["paths"]["figures_dir"]
    model_dir = cfg["paths"]["models_dir"]

    # 1. Load
    section(logger, "Step 1 — Load Data")
    X, y = load_dataset(
        file_path=cfg["data"]["raw_path"],
        target_column=cfg["data"]["target_column"],
        wavelength_columns=cfg["data"].get("wavelength_columns"),
        sheet_name=cfg["data"]["sheet_name"],
    )
    save_processed(X, y, cfg["data"]["processed_path"])
    logger.info(f"N stats — min={y.min():.1f}  max={y.max():.1f}  mean={y.mean():.1f}  std={y.std():.1f}")

    # 2. Visualise raw
    section(logger, "Step 2 — Raw Visualisation")
    nr = cfg["nitrogen_ranges"]
    plot_raw_spectra(X, y, low_upper=nr["low_upper"],
                    high_lower=nr["high_lower"], figures_dir=fig_dir)
    plot_nitrogen_distribution(y, low_upper=nr["low_upper"],
                               high_lower=nr["high_lower"], figures_dir=fig_dir)

    # 3. Preprocessing
    section(logger, "Step 3 — Spectral Preprocessing (SNV + SG + Scaler + PCA)")
    pre    = build_preprocessor(cfg)
    X_proc = pre.fit_transform(X)
    logger.info(f"Shape after preprocessing: {X_proc.shape}")
    if pre.pca_explained_variance_ratio is not None:
        plot_pca_variance(pre.pca_explained_variance_ratio, figures_dir=fig_dir)

    n_pls = max(2, min(X_proc.shape[1] - 1, 6))

    # 4. Split
    section(logger, "Step 4 — Train / Test Split  (80 / 20)")
    X_train, X_test, y_train, y_test = train_test_split(
        X_proc, y.values, test_size=0.2, random_state=seed)
    logger.info(f"Train={len(X_train)}   Test={len(X_test)}")

    # 5. 5-fold CV comparison
    section(logger, "Step 5 — 5-Fold Cross-Validated Model Comparison")
    models     = get_models(n_pls=n_pls, seed=seed)
    kf         = KFold(n_splits=5, shuffle=True, random_state=seed)
    cv_results = {}

    for name, model in models.items():
        try:
            scores = cross_val_score(model, X_train, y_train,
                                     cv=kf, scoring="r2", n_jobs=-1)
            cv_results[name] = {"mean": float(scores.mean()), "std": float(scores.std())}
            logger.info(f"  {name:22s}  CV R²={scores.mean():.4f} ± {scores.std():.4f}")
        except Exception as e:
            logger.error(f"  {name} failed: {e}")

    # 6. Best model
    section(logger, "Step 6 — Select Best Model")
    best_name = max(cv_results, key=lambda n: cv_results[n]["mean"])
    logger.info(f"Winner: {best_name}  (CV R²={cv_results[best_name]['mean']:.4f})")

    # 7. Final train on full training set
    section(logger, "Step 7 — Final Training on Full Train Set")
    best_model = get_models(n_pls=n_pls, seed=seed)[best_name]

    if best_name == "PLSR":
        best_model.fit(X_train, y_train.reshape(-1, 1))
        y_pred_train = best_model.predict(X_train).ravel()
        y_pred_test  = best_model.predict(X_test).ravel()
    else:
        best_model.fit(X_train, y_train)
        y_pred_train = best_model.predict(X_train)
        y_pred_test  = best_model.predict(X_test)

    train_m = calc_metrics(y_train, y_pred_train, label="train")
    test_m  = calc_metrics(y_test,  y_pred_test,  label="test ")

    # 8. Figures
    section(logger, "Step 8 — Save Figures")
    plot_actual_vs_predicted(
        y_test, y_pred_test, model_name=best_name,
        r2=test_m["r2"], rmse=test_m["rmse"], figures_dir=fig_dir)
    plot_residuals(y_test, y_pred_test,
                   model_name=best_name, figures_dir=fig_dir)
    _plot_cv_bar(cv_results, fig_dir)

    # 9. Target check
    r2_min, r2_max = cfg["evaluation"]["target_r2_min"], cfg["evaluation"]["target_r2_max"]
    if test_m["r2"] >= r2_min:
        logger.info(f"✅  R²={test_m['r2']:.4f}  target achieved!")
    else:
        logger.warning(f"⚠️   R²={test_m['r2']:.4f}  below target {r2_min}")

    # 10. Save
    section(logger, "Step 9 — Save Artefacts")
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(pre,        f"{model_dir}/preprocessor.joblib", compress=3)
    joblib.dump(best_model, f"{model_dir}/best_model.joblib",   compress=3)
    joblib.dump({"model_name": best_name, "test": test_m,
                 "train": train_m, "cv": cv_results},
                f"{model_dir}/report.joblib", compress=3)
    logger.info(f"  preprocessor.joblib")
    logger.info(f"  best_model.joblib  ({best_name})")

    # Summary
    section(logger, "TRAINING COMPLETE")
    logger.info(f"  Best model  : {best_name}")
    logger.info(f"  CV R²       : {cv_results[best_name]['mean']:.4f} ± {cv_results[best_name]['std']:.4f}")
    logger.info(f"  Test R²     : {test_m['r2']:.4f}")
    logger.info(f"  Test RMSE   : {test_m['rmse']:.4f}")
    logger.info(f"  Test MAE    : {test_m['mae']:.4f}")
    return test_m


def _plot_cv_bar(cv_results, figures_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names  = list(cv_results.keys())
    means  = [cv_results[n]["mean"] for n in names]
    stds   = [cv_results[n]["std"]  for n in names]
    colors = ["#10B981" if m >= 0.75 else "#2563EB" if m >= 0.5 else "#EF4444"
              for m in means]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(names, means, color=colors, edgecolor="white",
                  alpha=0.88, yerr=stds, capsize=4)
    ax.axhline(0.75, color="green",  ls="--", lw=1.8, label="Target R² = 0.75")
    ax.axhline(0.80, color="orange", ls="--", lw=1.8, label="Target R² = 0.80")
    ax.axhline(0,    color="black",  ls="-",  lw=0.8)
    for bar, val in zip(bars, means):
        ypos = max(val, 0) + 0.01
        ax.text(bar.get_x() + bar.get_width()/2, ypos,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("5-Fold Cross-Validated R²", fontsize=12)
    ax.set_title("Global Model Comparison — 5-Fold CV R²", fontweight="bold", fontsize=13)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3, axis="y")
    plt.xticks(rotation=20, ha="right", fontsize=10)
    plt.tight_layout()
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{figures_dir}/06_cv_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved figure → {figures_dir}/06_cv_model_comparison.png")


if __name__ == "__main__":
    run()
