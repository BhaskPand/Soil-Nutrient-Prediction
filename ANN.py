"""
test_predict.py  —  Soil Nitrogen Predictor v6
------------------------------------------------
Approach: ANN (Neural Network) — no PCA
Architecture: 21 → 128 → 64 → 32 → 1
"""

import sys, re, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from scipy.signal import savgol_filter

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.neural_network import MLPRegressor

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
HIGH_BOUNDARY = 400.0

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


def main():
    print("\n" + "="*60)
    print("  Soil Nitrogen Predictor v6 — ANN (Neural Network)")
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
    print(f"   N mean   : {y_train.mean():.1f}  std={y_train.std():.1f}")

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
        print(f"   ✅ Actual N : {y_actual.min():.1f} – {y_actual.max():.1f} kg/ha")

    missing = [c for c in spectral_cols if c not in test_df.columns]
    if missing:
        print(f"\n❌  Missing columns: {missing}\n"); sys.exit(1)
    print(f"   ✅ All {len(spectral_cols)} columns matched")

    test_df    = test_df[spectral_cols].apply(pd.to_numeric, errors='coerce').dropna()
    X_te_raw   = test_df.values.astype(float)
    print(f"   Test samples : {len(X_te_raw)}")

    # ── Preprocess ─────────────────────────────────────────────
    print(f"\n⚙️  Preprocessing (SNV + Savitzky-Golay, no PCA)...")
    X_tr_proc, scaler = preprocess(X_tr_raw, fit=True)
    X_te_proc, _      = preprocess(X_te_raw, scaler=scaler)
    print(f"   Train : {X_tr_proc.shape}  range [{X_tr_proc.min():.3f}, {X_tr_proc.max():.3f}]")
    print(f"   Test  : {X_te_proc.shape}  range [{X_te_proc.min():.3f}, {X_te_proc.max():.3f}]")

    # ── ANN architectures to compare ──────────────────────────
    print(f"\n🧠 Comparing ANN architectures (5-Fold CV)...")
    print(f"   {'Architecture':<30}  {'CV R²':>8}  {'± Std':>7}")
    print(f"   {'-'*30}  {'-'*8}  {'-'*7}")

    architectures = {
        "21→64→32→1"       : MLPRegressor(
                                hidden_layer_sizes=(64, 32),
                                activation='relu',
                                solver='adam',
                                learning_rate_init=0.001,
                                max_iter=1000,
                                early_stopping=True,
                                validation_fraction=0.1,
                                random_state=42),
        "21→128→64→32→1"   : MLPRegressor(
                                hidden_layer_sizes=(128, 64, 32),
                                activation='relu',
                                solver='adam',
                                learning_rate_init=0.001,
                                max_iter=1000,
                                early_stopping=True,
                                validation_fraction=0.1,
                                random_state=42),
        "21→256→128→64→1"  : MLPRegressor(
                                hidden_layer_sizes=(256, 128, 64),
                                activation='relu',
                                solver='adam',
                                learning_rate_init=0.0005,
                                max_iter=1500,
                                early_stopping=True,
                                validation_fraction=0.1,
                                random_state=42),
        "21→128→128→64→1"  : MLPRegressor(
                                hidden_layer_sizes=(128, 128, 64),
                                activation='tanh',
                                solver='adam',
                                learning_rate_init=0.001,
                                max_iter=1000,
                                early_stopping=True,
                                validation_fraction=0.1,
                                random_state=42),
        "21→64→64→32→16→1" : MLPRegressor(
                                hidden_layer_sizes=(64, 64, 32, 16),
                                activation='relu',
                                solver='adam',
                                alpha=0.01,
                                learning_rate_init=0.001,
                                max_iter=1000,
                                early_stopping=True,
                                validation_fraction=0.1,
                                random_state=42),
    }

    kf         = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}

    for name, model in architectures.items():
        scores = []
        for train_idx, val_idx in kf.split(X_tr_proc):
            X_f, X_v = X_tr_proc[train_idx], X_tr_proc[val_idx]
            y_f, y_v = y_train[train_idx],   y_train[val_idx]
            model.fit(X_f, y_f)
            scores.append(r2_score(y_v, model.predict(X_v)))
        mean_r2 = np.mean(scores)
        std_r2  = np.std(scores)
        cv_results[name] = mean_r2
        flag = " ✅" if mean_r2 >= 0.75 else ""
        print(f"   {name:<30}  {mean_r2:>8.4f}  {std_r2:>7.4f}{flag}")

    best_name  = max(cv_results, key=cv_results.get)
    best_score = cv_results[best_name]
    print(f"\n   🏆 Best ANN: {best_name}  CV R²={best_score:.4f}")

    # ── Train best ANN on full training data ───────────────────
    print(f"\n🤖 Training best ANN on full training data...")
    best_ann = architectures[best_name]

    # Internal validation split
    X_s, X_v, y_s, y_v = train_test_split(
        X_tr_proc, y_train, test_size=0.2, random_state=42)
    best_ann.fit(X_s, y_s)
    y_val_pred = best_ann.predict(X_v)
    int_r2     = r2_score(y_v, y_val_pred)
    int_rmse   = np.sqrt(mean_squared_error(y_v, y_val_pred))
    print(f"   Internal R²   : {int_r2:.4f}")
    print(f"   Internal RMSE : {int_rmse:.2f} kg/ha")

    # Retrain on ALL training data
    best_ann.fit(X_tr_proc, y_train)

    # ── Predict on test file ───────────────────────────────────
    print(f"\n🔮 Predicting N for {len(X_te_raw)} samples...")
    predictions = best_ann.predict(X_te_proc)
    pred_std    = predictions.std()

    print(f"   Min  : {predictions.min():.2f} kg/ha")
    print(f"   Max  : {predictions.max():.2f} kg/ha")
    print(f"   Mean : {predictions.mean():.2f} kg/ha")
    print(f"   Std  : {pred_std:.2f} kg/ha")

    if pred_std < 5.0:
        print(f"\n⚠️   Predictions still clustered (std={pred_std:.2f})")
        print(f"    Test soil spectra are outside training distribution.")
        print(f"    Need N-labelled samples from this location to improve.")
    else:
        print(f"   ✅ Diverse predictions (std={pred_std:.2f})")

    # ── Results ────────────────────────────────────────────────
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

    # ── Print results ──────────────────────────────────────────
    print("\n" + "="*60)
    print("  PREDICTIONS")
    print("="*60)
    print(results.to_string(index=False))

    print("\n" + "="*60)
    print("  SUMMARY")
    print("="*60)
    print(f"  Samples        : {len(predictions)}")
    print(f"  Min N          : {predictions.min():.2f} kg/ha")
    print(f"  Max N          : {predictions.max():.2f} kg/ha")
    print(f"  Mean N         : {predictions.mean():.2f} kg/ha")
    print(f"  Std deviation  : {pred_std:.2f} kg/ha")
    print(f"  LOW  samples   : {n_range.count('LOW')}")
    print(f"  MEDIUM samples : {n_range.count('MEDIUM')}")
    print(f"  HIGH samples   : {n_range.count('HIGH')}")
    print(f"  ANN model      : {best_name}")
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
    joblib.dump({'scaler': scaler, 'model': best_ann,
                 'spectral_cols': spectral_cols,
                 'model_name': best_name},
                'models/saved_models/ann_pipeline.joblib', compress=3)
    print(f"✅  Model saved → models/saved_models/ann_pipeline.joblib\n")


if __name__ == "__main__":
    main()