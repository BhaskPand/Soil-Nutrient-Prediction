# 🌱 Soil Nitrogen ML

Predict soil nitrogen concentration (kg/ha) from spectral reflectance data using a range-based machine learning pipeline.

---

## 📁 Project Structure

```
soil-nitrogen-ml/
│
├── data/
│   ├── raw/                        ← Put your Excel file HERE
│   └── processed/                  ← Auto-generated cleaned data
│
├── notebooks/
│   └── exploration.ipynb           ← Start here for EDA
│
├── src/
│   ├── data_loader.py              ← Load & clean Excel data
│   ├── preprocessing.py            ← SNV → Savitzky-Golay → Scaler → PCA
│   ├── feature_engineering.py      ← Range labels & data splits
│   ├── models.py                   ← All ML models + ensemble
│   ├── train.py                    ← Training logic & saving models
│   ├── predict.py                  ← Inference on new data
│   ├── visualizations.py           ← All plots & figures
│   └── pipelines/
│       └── training_pipeline.py    ← 🚀 Full training run (start here)
│
├── configs/
│   └── config.yaml                 ← All settings (edit this for your data)
│
├── models/
│   └── saved_models/               ← Trained model files saved here
│
├── utils/
│   └── logger.py                   ← Logging setup
│
├── reports/
│   └── figures/                    ← All generated plots saved here
│
├── logs/                           ← Training logs
├── requirements.txt
└── README.md
```

---

## 🪟 Setup on Windows

### Step 1 — Install Python
Download and install Python 3.10+ from https://www.python.org/downloads/
During install, check ✅ **"Add Python to PATH"**

### Step 2 — Open Terminal
Press `Win + R`, type `cmd`, press Enter.
Or open **PowerShell** from the Start menu.

### Step 3 — Navigate to the project folder
```cmd
cd C:\Users\YourName\Desktop\soil-nitrogen-ml
```
Replace `YourName` with your actual Windows username.

### Step 4 — Create virtual environment
```cmd
python -m venv .venv
.venv\Scripts\activate
```
You should see `(.venv)` at the start of the line.

### Step 5 — Install dependencies
```cmd
pip install -r requirements.txt
```

### Step 6 — Add your data file
Copy your Excel file into:
```
soil-nitrogen-ml\data\raw\Std N with single and comb.xlsx
```

### Step 7 — Run training
```cmd
python src\pipelines\training_pipeline.py
```

### Step 8 — Open notebook (optional)
```cmd
jupyter notebook
```
Then open `notebooks/exploration.ipynb` in the browser.

---

## 🍎 Setup on Mac

### Step 1 — Install Python
Option A — Download from https://www.python.org/downloads/
Option B — Use Homebrew:
```bash
brew install python@3.10
```

### Step 2 — Open Terminal
Press `Cmd + Space`, type `Terminal`, press Enter.

### Step 3 — Navigate to the project folder
```bash
cd ~/Desktop/soil-nitrogen-ml
```

### Step 4 — Create virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```
You should see `(.venv)` at the start of the line.

### Step 5 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 6 — Add your data file
Copy your Excel file into:
```
soil-nitrogen-ml/data/raw/Std N with single and comb.xlsx
```

### Step 7 — Run training
```bash
python src/pipelines/training_pipeline.py
```

### Step 8 — Open notebook (optional)
```bash
jupyter notebook
```
Then open `notebooks/exploration.ipynb` in the browser.

---

## ⚙️ Configuration

All settings are in `configs/config.yaml`. The most important ones:

```yaml
data:
  raw_path: "data/raw/Std N with single and comb.xlsx"   # ← your filename
  target_column: "n(kg/ha)"                               # ← your N column name

nitrogen_ranges:
  low_upper: 33.0       # N < 33  → LOW
  high_lower: 66.0      # N > 66  → HIGH
```

If your column names are different, open a Jupyter cell and run:
```python
import pandas as pd
df = pd.read_excel("data/raw/YOUR_FILE.xlsx")
df.columns = [str(c).strip().lower().replace(' ', '_') for c in df.columns]
print(list(df.columns))
```
Then update `target_column` in `config.yaml` to match.

---

## 🚀 Running the Project

Always run commands from the **project root folder** (where `requirements.txt` is).

| Task | Windows | Mac / Linux |
|---|---|---|
| Run training | `python src\pipelines\training_pipeline.py` | `python src/pipelines/training_pipeline.py` |
| Run notebook | `jupyter notebook` | `jupyter notebook` |
| Predict new data | `python src\predict.py --input data\raw\new.xlsx` | `python src/predict.py --input data/raw/new.xlsx` |

---

## 🏗️ How It Works

```
Your Excel file (21 spectral channels)
        │
        ▼
  ┌─────────────────────────────┐
  │  Preprocessing Pipeline     │
  │  SNV → SG 1st Deriv →      │
  │  StandardScaler → PCA       │
  └────────────┬────────────────┘
               │
               ▼
     ┌─────────────────┐
     │ Range Classifier│  → Predicts LOW / MEDIUM / HIGH
     └────────┬────────┘
              │
    ┌─────────┼─────────┐
    ▼         ▼         ▼
  [LOW]    [MEDIUM]  [HIGH]
  Regressor Regressor Regressor
  (best of: PLSR, RF, SVR, XGBoost)
    │         │         │
    └─────────┼─────────┘
              ▼
     Predicted N (kg/ha)
```

---

## 📊 Output Figures

After training, check `reports/figures/`:

| File | What it shows |
|---|---|
| `01_raw_spectra.png` | Raw reflectance curves coloured by N range |
| `02_processed_spectra.png` | After SNV + Savitzky-Golay + PCA |
| `03_nitrogen_distribution.png` | Histogram with LOW/MED/HIGH boundaries |
| `04_pca_variance.png` | How many PCA components were needed |
| `05_actual_vs_predicted.png` | Model accuracy scatter plot |
| `06_model_comparison_r2.png` | PLSR vs RF vs SVR vs XGBoost per range |
| `07_residuals.png` | Error distribution |

---

## 🔧 Troubleshooting

**FileNotFoundError** — Your Excel file is not in `data/raw/`. Check the exact filename matches `config.yaml`.

**KeyError: 'n(kg/ha)'** — Your nitrogen column has a different name. Print `df.columns` and update `target_column` in `config.yaml`.

**ModuleNotFoundError** — Your virtual environment is not activated, or you ran `pip install` without activating it first.

**`python` not found on Mac** — Use `python3` instead of `python`.

**Running from wrong folder** — Always `cd` into the project root first before running any commands.
