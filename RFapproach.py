"""
test_predict.py  —  Soil Nitrogen Predictor v5
------------------------------------------------
Fix: No PCA + Random Forest — prevents mean collapse on unseen data
"""

import sys, re, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from src.data_loader import load_config

# ══════════════════════════════════════════════════════════════
#  CHANGE ONLY THIS LINE
# ══════════════════════════════════════════════════════════════
INPUT_FILE = "data/raw/karnatakatestfinal.csv"
# ══════════════════════════════════════════════════════════════

TRAINING_FILE = "data/raw/Std N with single and comb.xlsx"
TARGET_COL    = "n(kg/ha)"
OUTPUT_FILE   = "reports/predictions.csv"
LOW_BOUNDARY  = 150.0
HIGH_BOUNDARY = 450.0

# ── Helpers ────────────────────────────────────────────────────
def normalise_col(col):
    col = str(col).strip().lower()
    if 'kg' in col or 'ha' in col: return col
    m = re.match(r'^([a-z])\s*[\(]?\s*(\d+)\s*(?:nm+)?\s*[\)]?$', col.replace(' ',''))
    return f"{m.group(1)}({m.group(2)}nm)" if m else col

def normalise_columns(df):
    df.columns = [normalise_col(c) for c in df.columns]
    return df

def load_file(path):
    p = Path(path)
    if not p.exists():
        print(f"\n❌  File not found: {path}\n"); sys.exit(1)
    return pd.read_excel(path) if p.suffix in ('.xlsx','.xls') else pd.read_csv(path)

def snv(X):
    m = X.mean(axis=1, keepdims=True)
    s = X.std(axis=1,  keepdims=True)
    s = np.where(s == 0, 1e-8, s)
    return (X - m) / s

def preprocess(X_raw, scaler=None, fit=False):
    """SNV + Savitzky-Golay — NO PCA"""
    X = snv(X_raw.astype(float))
    X = savgol_filter(X, window_length=5, polyorder=2, deriv=1, axis=1)
    if fit:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        return X, scaler
    return scaler.transform(X), scaler

def nitrogen_range(v):
    return "LOW" if v < LOW_BOUNDARY else ("HIGH" if v >= HIGH_BOUNDARY else "MEDIUM")

def fertiliser_advice(r):
    return {"LOW":    "Apply full fertiliser dose urgently",
            "MEDIUM": "Apply normal fertiliser dose",
            "HIGH":   "Reduce or skip fertiliser"}[r]

# ── Main ───────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  Soil Nitrogen Predictor v5 — No PCA + Random Forest")
    print("="*60)

    load_config("configs/config.yaml")

    # ── Load training data ─────────────────────────────────────
    print(f"\n📂 Loading training data...")
    train_df      = normalise_columns(load_file(TRAINING_FILE))
    spectral_cols = [c for c in train_df.columns if c != TARGET_COL]
    X_tr_raw      = train_df[spectral_cols].values.astype(float)
    y_train       = train_df[TARGET_COL].values
    print(f"   Samples  : {len(X_tr_raw)}")
    print(f"   N range  : {y_train.min():.1f} – {y_train.max():.1f} kg/ha")
    print(f"   N mean   : {y_train.mean():.1f} kg/ha")
    print(f"   N std    : {y_train.std():.1f} kg/ha")

    # ── Load test data ─────────────────────────────────────────
    print(f"\n📂 Loading test file: {INPUT_FILE}")
    test_df = load_file(INPUT_FILE)
    print(f"   Original columns : {list(test_df.columns)}")
    test_df = normalise_columns(test_df)
    print(f"   Normalised cols  : {list(test_df.columns)}")

    has_actual_n = TARGET_COL in test_df.columns
    if has_actual_n:
        y_actual = test_df[TARGET_COL].values
        test_df  = test_df.drop(columns=[TARGET_COL])
        print(f"   ✅ Actual N found : {y_actual.min():.1f} – {y_actual.max():.1f} kg/ha")

    missing = [c for c in spectral_cols if c not in test_df.columns]
    if missing:
        print(f"\n❌  Missing columns: {missing}\n"); sys.exit(1)
    print(f"   ✅ All {len(spectral_cols)} columns matched")

    test_df    = test_df[spectral_cols].apply(pd.to_numeric, errors='coerce').dropna()
    X_te_raw   = test_df.values.astype(float)
    print(f"   Test samples : {len(X_te_raw)}")

    # ── Preprocess — SNV + SG, NO PCA ─────────────────────────
    print(f"\n⚙️  Preprocessing (SNV + Savitzky-Golay, NO PCA)...")
    X_tr_proc, scaler = preprocess(X_tr_raw, fit=True)
    X_te_proc, _      = preprocess(X_te_raw, scaler=scaler)

    # ── Check spectral overlap ─────────────────────────────────
    tr_min, tr_max = X_tr_proc.min(), X_tr_proc.max()
    te_min, te_max = X_te_proc.min(), X_te_proc.max()
    print(f"   Train spectral range : {tr_min:.3f}  to  {tr_max:.3f}")
    print(f"   Test  spectral range : {te_min:.3f}  to  {te_max:.3f}")

    overlap = not (te_max < tr_min or te_min > tr_max)
    if overlap:
        print(f"   ✅ Spectral ranges overlap — model can generalise")
    else:
        print(f"   ⚠️  Spectral ranges do NOT overlap — predictions may be poor")

    # ── Train 3 models, pick best by CV ───────────────────────
    print(f"\n📊 Training & comparing models (5-Fold CV)...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "RandomForest"  : RandomForestRegressor(
                            n_estimators=500,
                            max_depth=None,
                            min_samples_leaf=2,
                            max_features=0.7,
                            random_state=42,
                            n_jobs=-1),
        "GradBoost"     : GradientBoostingRegressor(
                            n_estimators=300,
                            max_depth=4,
                            learning_rate=0.05,
                            subsample=0.8,
                            random_state=42),
        "SVR_rbf"       : SVR(C=500, epsilon=0.05,
                            kernel='rbf', gamma='scale'),
    }

    print(f"   {'Model':<15}  {'CV R²':>8}  {'± Std':>7}")
    print(f"   {'-'*15}  {'-'*8}  {'-'*7}")

    cv_results = {}
    for name, model in candidates.items():
        scores = cross_val_score(model, X_tr_proc, y_train,
                                 cv=kf, scoring='r2', n_jobs=-1)
        cv_results[name] = scores.mean()
        flag = " ✅" if scores.mean() >= 0.75 else ""
        print(f"   {name:<15}  {scores.mean():>8.4f}  {scores.std():>7.4f}{flag}")

    best_name  = max(cv_results, key=cv_results.get)
    best_score = cv_results[best_name]
    print(f"\n   🏆 Best: {best_name}  CV R²={best_score:.4f}")

    # ── Train best model on full training set ──────────────────
    print(f"\n🤖 Training {best_name} on full training data...")
    best_model = candidates[best_name]
    best_model.fit(X_tr_proc, y_train)

    # Internal validation
    X_s, X_v, y_s, y_v = train_test_split(
        X_tr_proc, y_train, test_size=0.2, random_state=42)
    val_model = candidates[best_name].__class__(
        **candidates[best_name].get_params())
    val_model.fit(X_s, y_s)
    y_val_pred  = val_model.predict(X_v)
    int_r2      = r2_score(y_v, y_val_pred)
    int_rmse    = np.sqrt(mean_squared_error(y_v, y_val_pred))
    print(f"   Internal R²   : {int_r2:.4f}")
    print(f"   Internal RMSE : {int_rmse:.2f} kg/ha")

    # ── Predict ────────────────────────────────────────────────
    print(f"\n🔮 Predicting N for {len(X_te_raw)} samples...")
    predictions = best_model.predict(X_te_proc)
    pred_std    = predictions.std()
    pred_min    = predictions.min()
    pred_max    = predictions.max()

    print(f"   Min  : {pred_min:.2f} kg/ha")
    print(f"   Max  : {pred_max:.2f} kg/ha")
    print(f"   Mean : {predictions.mean():.2f} kg/ha")
    print(f"   Std  : {pred_std:.2f} kg/ha")

    if pred_std < 5.0:
        print(f"\n⚠️   Predictions are still clustered (std={pred_std:.2f})")
        print(f"    This means the test soil spectra are genuinely different")
        print(f"    from anything in the training data.")
        print(f"    To fix: collect N-labelled samples from this location.")
    else:
        print(f"   ✅ Predictions are diverse (std={pred_std:.2f})")

    # ── Results table ──────────────────────────────────────────
    n_range = [nitrogen_range(p)    for p in predictions]
    advice  = [fertiliser_advice(r) for r in n_range]

    results = pd.DataFrame({
        'sample_number'    : range(1, len(predictions)+1),
        'predicted_N_kg_ha': np.round(predictions, 2),
        'nitrogen_range'   : n_range,
        'fertiliser_advice': advice,
    })

    if has_actual_n:
        actual = y_actual[:len(predictions)]
        results.insert(2, 'actual_N_kg_ha',  np.round(actual, 2))
        results['error_kg_ha'] = np.round(actual - predictions, 2)
        ext_r2   = r2_score(actual, predictions)
        ext_rmse = np.sqrt(mean_squared_error(actual, predictions))
        ext_mae  = mean_absolute_error(actual, predictions)

    # ── Print ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  PREDICTIONS")
    print("="*60)
    print(results.to_string(index=False))

    print("\n" + "="*60)
    print("  SUMMARY")
    print("="*60)
    print(f"  Samples        : {len(predictions)}")
    print(f"  Min N          : {pred_min:.2f} kg/ha")
    print(f"  Max N          : {pred_max:.2f} kg/ha")
    print(f"  Mean N         : {predictions.mean():.2f} kg/ha")
    print(f"  Std deviation  : {pred_std:.2f} kg/ha")
    print(f"  LOW samples    : {n_range.count('LOW')}")
    print(f"  MEDIUM samples : {n_range.count('MEDIUM')}")
    print(f"  HIGH samples   : {n_range.count('HIGH')}")
    print(f"  Model          : {best_name}")
    print(f"  CV R²          : {best_score:.4f}")
    print(f"  Internal R²    : {int_r2:.4f}")

    if has_actual_n:
        print(f"\n  Accuracy vs actual N:")
        print(f"    R²   : {ext_r2:.4f}")
        print(f"    RMSE : {ext_rmse:.2f} kg/ha")
        print(f"    MAE  : {ext_mae:.2f} kg/ha")

    # ── Save ───────────────────────────────────────────────────
    Path("reports").mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅  Saved → {OUTPUT_FILE}")
    print("="*60 + "\n")

    Path("models/saved_models").mkdir(parents=True, exist_ok=True)
    joblib.dump({'scaler': scaler, 'model': best_model,
                 'spectral_cols': spectral_cols,
                 'model_name': best_name},
                'models/saved_models/full_pipeline.joblib', compress=3)

if __name__ == "__main__":
    main()