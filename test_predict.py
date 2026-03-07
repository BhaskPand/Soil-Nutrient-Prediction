"""
test_predict.py
---------------
Universal prediction script for Soil Nitrogen ML.

Works with ANY new soil sample file that has the same
21 spectral wavelength columns as the training data.

Usage
-----
    python3 test_predict.py
    
Then check:
    reports/predictions.csv
"""

import sys
import warnings
import argparse
from pathlib import Path

warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import joblib

from src.preprocessing import build_preprocessor
from src.data_loader import load_config
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ══════════════════════════════════════════════════════════════
#  ⚙️  CHANGE ONLY THIS LINE — put your input file name here
# ══════════════════════════════════════════════════════════════

INPUT_FILE = "data/raw/gujratsamples-1-test data.csv"   # ← change this

# ══════════════════════════════════════════════════════════════
#  Everything below runs automatically — do not change
# ══════════════════════════════════════════════════════════════

TRAINING_FILE = "data/raw/Std N with single and comb.xlsx"
TARGET_COL    = "n(kg/ha)"
OUTPUT_FILE   = "reports/predictions.csv"
CONFIG_FILE   = "configs/config.yaml"
LOW_BOUNDARY  = 150.0
HIGH_BOUNDARY = 450.0


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise column names to match training format."""
    df.columns = [
        str(c).strip().lower().replace(' ', '_')
        for c in df.columns
    ]
    return df


def load_file(file_path: str) -> pd.DataFrame:
    """Load CSV or Excel file automatically."""
    path = Path(file_path)
    if not path.exists():
        print(f"\n❌ File not found: {file_path}")
        print(f"   Make sure your file is in the data/raw/ folder.\n")
        sys.exit(1)

    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)
    elif suffix == ".csv":
        df = pd.read_csv(file_path)
    else:
        print(f"\n❌ Unsupported file type: {suffix}")
        print(f"   Only .csv, .xlsx, .xls files are supported.\n")
        sys.exit(1)

    return df


def validate_columns(test_cols, train_cols):
    """Check test file has all required spectral columns."""
    missing = [c for c in train_cols if c not in test_cols]
    extra   = [c for c in test_cols  if c not in train_cols and c != TARGET_COL]

    if missing:
        print(f"\n❌ Missing columns in your test file:")
        for c in missing:
            print(f"   - {c}")
        print(f"\n   Your test file must have these {len(train_cols)} columns:")
        print(f"   {train_cols}\n")
        sys.exit(1)

    if extra:
        print(f"⚠️  Extra columns found (will be ignored): {extra}")

    return True


def nitrogen_range(value: float) -> str:
    """Assign LOW / MEDIUM / HIGH label."""
    if value < LOW_BOUNDARY:
        return "LOW"
    elif value >= HIGH_BOUNDARY:
        return "HIGH"
    else:
        return "MEDIUM"


def fertiliser_advice(range_label: str) -> str:
    """Simple fertiliser recommendation based on range."""
    advice = {
        "LOW":    "Apply full fertiliser dose urgently",
        "MEDIUM": "Apply normal fertiliser dose",
        "HIGH":   "Reduce or skip fertiliser — soil is rich",
    }
    return advice[range_label]


def main():

    print("\n" + "=" * 55)
    print("  Soil Nitrogen Predictor")
    print("=" * 55)

    # ── 1. Load config ─────────────────────────────────────────
    cfg = load_config(CONFIG_FILE)

    # ── 2. Load training data ──────────────────────────────────
    print(f"\n📂 Loading training data...")
    train_df = load_file(TRAINING_FILE)
    train_df = clean_columns(train_df)

    if TARGET_COL not in train_df.columns:
        print(f"❌ Target column '{TARGET_COL}' not found in training data.")
        sys.exit(1)

    spectral_cols = [c for c in train_df.columns if c != TARGET_COL]
    X_train_raw   = train_df[spectral_cols].values.astype(float)
    y_train       = train_df[TARGET_COL].values
    print(f"   Training samples : {len(X_train_raw)}")
    print(f"   Spectral columns : {len(spectral_cols)}")
    print(f"   N range          : {y_train.min():.1f} – {y_train.max():.1f} kg/ha")

    # ── 3. Load test data ──────────────────────────────────────
    print(f"\n📂 Loading test file: {INPUT_FILE}")
    test_df = load_file(INPUT_FILE)
    test_df = clean_columns(test_df)

    # Check if test file has N values (for evaluation)
    has_actual_n = TARGET_COL in test_df.columns

    # Validate columns
    validate_columns(list(test_df.columns), spectral_cols)

    # Drop target if present
    if has_actual_n:
        y_actual    = test_df[TARGET_COL].values
        test_df     = test_df.drop(columns=[TARGET_COL])
        print(f"   ✅ Actual N values found — will evaluate accuracy")

    # Keep only spectral columns in correct order
    test_df = test_df[spectral_cols]
    test_df = test_df.apply(pd.to_numeric, errors='coerce')
    test_df = test_df.dropna()

    X_test_raw = test_df.values.astype(float)
    print(f"   Test samples     : {len(X_test_raw)}")

    # ── 4. Preprocess ──────────────────────────────────────────
    print(f"\n⚙️  Preprocessing spectral data...")
    pre          = build_preprocessor(cfg)
    X_train_proc = pre.fit_transform(X_train_raw)
    X_test_proc  = pre.transform(X_test_raw)
    print(f"   PCA components   : {pre.n_components_}")

    # ── 5. Train model ─────────────────────────────────────────
    print(f"\n🤖 Training SVR model...")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_train_proc, y_train, test_size=0.2, random_state=42
    )
    model = SVR(C=200, epsilon=0.1, kernel='rbf', gamma='scale')
    model.fit(X_tr, y_tr)

    train_r2 = r2_score(y_tr, model.predict(X_tr))
    test_r2  = r2_score(y_te, model.predict(X_te))
    print(f"   Train R²         : {train_r2:.4f}")
    print(f"   Internal Test R² : {test_r2:.4f}")

    # ── 6. Predict ─────────────────────────────────────────────
    print(f"\n🔮 Predicting nitrogen for {len(X_test_raw)} samples...")
    predictions = model.predict(X_test_proc)

    # ── 7. Build results ───────────────────────────────────────
    results = pd.DataFrame({
        'sample_number'    : range(1, len(predictions) + 1),
        'predicted_N_kg_ha': predictions.round(2),
        'nitrogen_range'   : [nitrogen_range(p) for p in predictions],
        'fertiliser_advice': [fertiliser_advice(nitrogen_range(p)) for p in predictions],
    })

    # If test file had actual N values, add accuracy column
    if has_actual_n:
        results['actual_N_kg_ha'] = y_actual[:len(predictions)]
        results['error_kg_ha']    = (results['actual_N_kg_ha'] - results['predicted_N_kg_ha']).round(2)
        eval_r2 = r2_score(y_actual[:len(predictions)], predictions)
        print(f"   Accuracy on test data R² : {eval_r2:.4f}")

    # ── 8. Print results ───────────────────────────────────────
    print("\n" + "=" * 55)
    print("  PREDICTIONS")
    print("=" * 55)
    print(results.to_string(index=False))

    print("\n" + "=" * 55)
    print("  SUMMARY")
    print("=" * 55)
    print(f"  Total samples    : {len(predictions)}")
    print(f"  Min N predicted  : {predictions.min():.2f} kg/ha")
    print(f"  Max N predicted  : {predictions.max():.2f} kg/ha")
    print(f"  Mean N predicted : {predictions.mean():.2f} kg/ha")
    print(f"  LOW  samples     : {(results['nitrogen_range']=='LOW').sum()}")
    print(f"  MEDIUM samples   : {(results['nitrogen_range']=='MEDIUM').sum()}")
    print(f"  HIGH samples     : {(results['nitrogen_range']=='HIGH').sum()}")
    print(f"  Model R²         : {test_r2:.4f}")

    # ── 9. Save results ────────────────────────────────────────
    Path("reports").mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ Predictions saved to '{OUTPUT_FILE}'")
    print("=" * 55 + "\n")

    # Save model for reuse
    Path("models/saved_models").mkdir(parents=True, exist_ok=True)
    joblib.dump(pre,   'models/saved_models/preprocessor.joblib', compress=3)
    joblib.dump(model, 'models/saved_models/best_model.joblib',   compress=3)


if __name__ == "__main__":
    main()