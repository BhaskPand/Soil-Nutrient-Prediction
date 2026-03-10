"""
test_predict.py
---------------
Universal Soil Nitrogen Prediction Script.

Features
--------
- Auto column name matching using regex (g(560) == g(560nm) == G(560NM))
- Works with CSV and Excel files
- Shows actual diverse predictions per sample
- Evaluates accuracy if actual N values are present in test file

Usage
-----
    python3 test_predict.py

Change only INPUT_FILE below to your test file name.
"""

import sys
import re
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.preprocessing import build_preprocessor
from src.data_loader import load_config

# ══════════════════════════════════════════════════════════════
#  CHANGE ONLY THIS LINE
# ══════════════════════════════════════════════════════════════

INPUT_FILE = "data/raw/karnatakatest.csv"   # <- your file

# ══════════════════════════════════════════════════════════════
#  Settings — do not change
# ══════════════════════════════════════════════════════════════

TRAINING_FILE = "data/raw/Std N with single and comb.xlsx"
TARGET_COL    = "n(kg/ha)"
OUTPUT_FILE   = "reports/predictions.csv"
CONFIG_FILE   = "configs/config.yaml"
LOW_BOUNDARY  = 150.0
HIGH_BOUNDARY = 450.0


# ══════════════════════════════════════════════════════════════
#  REGEX Column Normaliser
#  g(560)    -> g(560nm)
#  g(560nm)  -> g(560nm)
#  G(560NM)  -> g(560nm)
#  j(705nmn) -> j(705nm)   [fixes typo]
#  j(705nm)  -> j(705nm)
# ══════════════════════════════════════════════════════════════

def normalise_col(col: str) -> str:
    col = str(col).strip().lower()
    # Leave target column untouched
    if 'kg' in col or 'ha' in col:
        return col
    # Match:  letter  optional(  number  optional-nm-or-nmn  optional)
    match = re.match(
        r'^([a-z])\s*[\(]?\s*(\d+)\s*(?:nm+)?\s*[\)]?$',
        col.replace(' ', '')
    )
    if match:
        letter = match.group(1)
        number = match.group(2)
        return f"{letter}({number}nm)"
    return col


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [normalise_col(c) for c in df.columns]
    return df


def load_file(file_path: str) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        print(f"\n❌  File not found: {file_path}")
        print(f"    Put your file in the data/raw/ folder.\n")
        sys.exit(1)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    elif suffix == ".csv":
        return pd.read_csv(file_path)
    else:
        print(f"\n❌  Unsupported file type: {suffix}  (use .csv or .xlsx)\n")
        sys.exit(1)


def nitrogen_range(v: float) -> str:
    if v < LOW_BOUNDARY:   return "LOW"
    if v >= HIGH_BOUNDARY: return "HIGH"
    return "MEDIUM"


def fertiliser_advice(r: str) -> str:
    return {
        "LOW":    "Apply full fertiliser dose urgently",
        "MEDIUM": "Apply normal fertiliser dose",
        "HIGH":   "Reduce or skip fertiliser — soil is rich",
    }[r]


def main():
    print("\n" + "=" * 55)
    print("  Soil Nitrogen Predictor")
    print("=" * 55)

    cfg = load_config(CONFIG_FILE)

    # ── Training data ───────────────────────────────────────────
    print(f"\n📂 Loading training data...")
    train_df      = normalise_columns(load_file(TRAINING_FILE))
    spectral_cols = [c for c in train_df.columns if c != TARGET_COL]
    X_train_raw   = train_df[spectral_cols].values.astype(float)
    y_train       = train_df[TARGET_COL].values
    print(f"   Samples          : {len(X_train_raw)}")
    print(f"   Spectral columns : {spectral_cols}")
    print(f"   N range          : {y_train.min():.1f} – {y_train.max():.1f} kg/ha")

    # ── Test data ───────────────────────────────────────────────
    print(f"\n📂 Loading test file: {INPUT_FILE}")
    test_df = load_file(INPUT_FILE)
    print(f"   Original columns : {list(test_df.columns)}")
    test_df = normalise_columns(test_df)
    print(f"   Normalised cols  : {list(test_df.columns)}")

    has_actual_n = TARGET_COL in test_df.columns
    if has_actual_n:
        y_actual = test_df[TARGET_COL].values
        test_df  = test_df.drop(columns=[TARGET_COL])
        print(f"   ✅ Actual N values found — will show accuracy")

    # Check missing after normalisation
    missing = [c for c in spectral_cols if c not in test_df.columns]
    if missing:
        print(f"\n❌  Missing columns after normalisation: {missing}")
        print(f"    Available: {list(test_df.columns)}\n")
        sys.exit(1)
    print(f"   ✅ All {len(spectral_cols)} spectral columns matched")

    test_df    = test_df[spectral_cols].apply(pd.to_numeric, errors='coerce').dropna()
    X_test_raw = test_df.values.astype(float)
    print(f"   Test samples     : {len(X_test_raw)}")

    # ── Preprocessing ───────────────────────────────────────────
    print(f"\n⚙️  Preprocessing spectral data...")
    pre          = build_preprocessor(cfg)
    X_train_proc = pre.fit_transform(X_train_raw)
    X_test_proc  = pre.transform(X_test_raw)
    print(f"   PCA components   : {pre.n_components_}")
    print(f"   Train PCA range  : {X_train_proc.min():.3f}  to  {X_train_proc.max():.3f}")
    print(f"   Test  PCA range  : {X_test_proc.min():.3f}  to  {X_test_proc.max():.3f}")

    # ── Train SVR ───────────────────────────────────────────────
    print(f"\n🤖 Training SVR model...")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_train_proc, y_train, test_size=0.2, random_state=42)
    model = SVR(C=200, epsilon=0.1, kernel='rbf', gamma='scale')
    model.fit(X_tr, y_tr)

    internal_r2   = r2_score(y_te, model.predict(X_te))
    internal_rmse = np.sqrt(mean_squared_error(y_te, model.predict(X_te)))
    print(f"   Internal Test R² : {internal_r2:.4f}")
    print(f"   Internal RMSE    : {internal_rmse:.2f} kg/ha")

    # ── Predict ─────────────────────────────────────────────────
    print(f"\n🔮 Predicting nitrogen for {len(X_test_raw)} samples...")
    predictions = model.predict(X_test_proc)
    pred_std    = predictions.std()

    if pred_std < 1.0:
        print(f"\n⚠️   WARNING: All predictions are nearly identical (std={pred_std:.3f})")
        print(f"    The test data spectral range is very different from training data.")
        print(f"    This is NOT a code error — it means the model has not seen")
        print(f"    similar soil spectra during training.")
        print(f"    SOLUTION: Add N-labelled samples from this location to training data.")
    else:
        print(f"   ✅ Predictions look diverse (std={pred_std:.2f} kg/ha)")

    # ── Results ─────────────────────────────────────────────────
    n_range = [nitrogen_range(p)    for p in predictions]
    advice  = [fertiliser_advice(r) for r in n_range]

    results = pd.DataFrame({
        'sample_number'    : range(1, len(predictions) + 1),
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

    # ── Print ───────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  PREDICTIONS")
    print("=" * 55)
    print(results.to_string(index=False))

    print("\n" + "=" * 55)
    print("  SUMMARY")
    print("=" * 55)
    print(f"  Total samples         : {len(predictions)}")
    print(f"  Min predicted N       : {predictions.min():.2f} kg/ha")
    print(f"  Max predicted N       : {predictions.max():.2f} kg/ha")
    print(f"  Mean predicted N      : {predictions.mean():.2f} kg/ha")
    print(f"  Std deviation         : {predictions.std():.2f} kg/ha")
    print(f"  LOW  samples          : {n_range.count('LOW')}")
    print(f"  MEDIUM samples        : {n_range.count('MEDIUM')}")
    print(f"  HIGH samples          : {n_range.count('HIGH')}")
    print(f"\n  Model quality on training data R² : {internal_r2:.4f}")

    if has_actual_n:
        print(f"\n  Accuracy on YOUR test data:")
        print(f"    R²   : {ext_r2:.4f}")
        print(f"    RMSE : {ext_rmse:.2f} kg/ha")
        print(f"    MAE  : {ext_mae:.2f} kg/ha")

    # ── Save ────────────────────────────────────────────────────
    Path("reports").mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅  Predictions saved → {OUTPUT_FILE}")
    print("=" * 55 + "\n")

    Path("models/saved_models").mkdir(parents=True, exist_ok=True)
    joblib.dump(pre,   'models/saved_models/preprocessor.joblib', compress=3)
    joblib.dump(model, 'models/saved_models/best_model.joblib',   compress=3)


if __name__ == "__main__":
    main()