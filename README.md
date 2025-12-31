# 📈 Time Series Forecasting (Production-Style) — PJM Electricity Demand

End-to-end **time series forecasting** project using classical baselines and **XGBoost**, structured like a production ML repository.

This repo demonstrates:
- Automated data download + preprocessing
- Time-based feature engineering (lags / rolling stats / calendar features)
- Strong baselines (naive, 24h moving average)
- Model training (XGBoost)
- Proper time-series split (train / val / test)
- Evaluation with **MAE / RMSE / MAPE**
- Saved metrics + plots to `reports/`

---

## 🧠 Problem

Forecast **hourly electricity demand** from historical observations.

---

## 📊 Dataset

Hourly PJM electricity load data (CSV downloaded by script).  
Target is standardized to:
- `ds`: timestamp (hourly)
- `y`: load (MW)

---

## ⚙️ Pipeline Overview

```text
01. Download raw data
02. Clean & standardize time series
03. Build time-based features
04. Train baseline forecasting models
05. Train XGBoost model
06. Evaluate and compare all models
```

---

## 🏗️ Project Structure

```text
time-series-forecasting-production/
│
├── src/
│   ├── data/
│   │   ├── 01_download_data.py
│   │   └── 02_make_dataset.py
│   ├── features/
│   │   └── 01_build_features.py
│   ├── models/
│   │   ├── 01_baseline_naive.py
│   │   ├── 02_train_xgboost.py
│   │   └── 03_evaluate.py
│   └── viz/
│       └── 01_make_plots.py
│
├── reports/
│   ├── metrics/
│   │   ├── baseline_metrics.json
│   │   ├── xgb_metrics.json
│   │   └── summary_metrics.csv
│   └── figures/
│       ├── baseline_last7days_test.png
│       ├── xgb_pred_last7days_test.png
│       └── metrics_comparison_test.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📈 Models Implemented

### Baselines
- **Naive forecast**: predicts the last observed value
- **Moving Average (24h)**: predicts the mean of the last 24 hours

### Machine Learning
- **XGBoost Regressor**
  - Lag features
  - Rolling statistics
  - Calendar features (hour, day, weekday)

---

## 🧪 Evaluation

### Metrics
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **MAPE** (Mean Absolute Percentage Error)

### Test Set Results

| Model   | MAE ↓ | RMSE ↓ | MAPE ↓ |
|--------|------:|-------:|-------:|
| MA(24) | 4176  | 5019   | 14.10  |
| Naive  | 1165  | 1523   | 3.89   |
| **XGBoost** | **304** | **541** | **0.93** |

XGBoost significantly outperforms the baseline models on the test split.

---

## 🖼️ Visual Outputs

The pipeline generates and saves plots to:

```text
reports/figures/
```

Example artifacts:
- `baseline_last7days_test.png`
- `xgb_pred_last7days_test.png`
- `metrics_comparison_test.png`

---

## ▶️ How to Run

> Run these commands from the project root.

### 1) Create & activate a virtual environment

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Run the full pipeline

```bash
python src/data/01_download_data.py
python src/data/02_make_dataset.py
python src/features/01_build_features.py
python src/models/01_baseline_naive.py
python src/models/02_train_xgboost.py
python src/models/03_evaluate.py
```

Outputs will be written under:
- `data/processed/`
- `models/`
- `reports/metrics/`
- `reports/figures/`

---

## 🔁 Reproducibility Notes

- Uses a **time-based split** (no shuffling)
- Feature engineering is deterministic
- Metrics and plots are saved to disk for traceability

---

## 🚀 Possible Extensions

- Hyperparameter tuning (Optuna)
- Probabilistic forecasting
- Model serving (FastAPI)
- Docker + GitHub Actions CI

---

