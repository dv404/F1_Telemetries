# F1 Telemetry & Race Prediction Suite

A leakage-free Formula 1 machine learning pipeline and session telemetry toolkit covering **1950–2026** (77 seasons, 27,631 race entries). It predicts future Grands Prix in both **Pre-Qualifying** (before Saturday qualifying) and **Post-Qualifying** (with starting grid and Q1/Q2 times) modes using an ensemble of **LightGBM**, **XGBoost**, and **CatBoost** with race-level probability calibration.

---

## Features

- **Dual Prediction Modes**:
  - **Pre-Qualifying (`pre_qualifying`)**: Predicts expected starting grid (`Predicted_Grid`), finishing order (`Predicted_Position`), championship points (`Predicted_Points`), podium probability (`Podium_Prob`), and race win probability (`Win_Prob`) using driver, constructor, teammate-relative, and circuit form before qualifying begins.
  - **Post-Qualifying (`post_qualifying`)**: Incorporates actual starting grid, pit-lane start indicators, relative qualifying pace gaps (`q1_gap_pct`, `q2_gap_pct`, `q_best_gap_pct`), teammate grid deltas, and circuit overtaking difficulty, plus Q3 lap-time prediction (`Predicted_Q3` via `Q2 + Δ(Q3 - Q2)`).
- **Strict Zero-Leakage Feature Engineering**:
  - Every rolling, expanding, EWMA, teammate-delta, and circuit-history feature uses strict `shift(1)` prior-race causality sorted deterministically by `(year, round, raceId)`.
  - Constructor form is aggregated per `(raceId, constructorId)` before shifting so teammates never leak intra-race results.
  - Driver and constructor states are tracked independently, ensuring driver team transfers (e.g., Hamilton to Ferrari, Sainz to Williams) accurately pair the driver's skill profile with their new team's car performance.
  - Era normalization (`finish_pct`, `grid_pct`, `points_modern`) aligns 1950s–2020s grid sizes and championship scoring systems.
- **Race-Level Probability Calibration**:
  - `Win_Prob` applies temperature-scaled per-race softmax so win probabilities across all entered cars sum to `100%`.
  - `Podium_Prob` calibrates per-race logit offsets to expected podium count (`3.0`) and enforces `Podium_Prob >= Win_Prob`.
- **Live Season Sync & FastF1 Telemetry**:
  - `f1-sync` fetches completed race results, qualifying times, and sprint points from the [Jolpica-F1 API](https://api.jolpi.ca/ergast/f1) to keep `data/features.csv` up to date.
  - `f1-telemetry` wraps [FastF1](https://docs.fastf1.dev/) for session weather, standings, fastest laps, pit stops, tire compounds, sector times, and race control messages.

---

## Model Evaluation & Benchmarks

All models are evaluated strictly out-of-time using chronological splits (trained on **1950–2023**, tested on **2024–2026**, `n = 1,442` driver entries across **70 Grands Prix**), followed by per-season expanding-window cross-validation.

### Post-Qualifying Holdout Performance (2024–2026, 70 Races)

| Task | Model | Primary Metrics |
| :--- | :--- | :--- |
| **Win Probability** | Calibrated Ensemble (LGB + XGB + Cat) | **ROC-AUC `0.9650`** · PR-AUC `0.5975` · LogLoss `0.0930` · Brier `0.0274` |
| **Podium Probability** | Calibrated Ensemble (LGB + XGB + Cat) | **ROC-AUC `0.9476`** · PR-AUC `0.7204` · LogLoss `0.1995` · Brier `0.0626` |
| **Points Scored** | Ensemble (LGB + XGB + Cat) | **R² `0.6674`** · MAE `2.6186` · RMSE `4.1146` |
| **Finish Position** | Ensemble (LGB + XGB + Cat) | **MAE `3.2007`** · RMSE `4.2356` · R² `0.4982` |
| **Qualifying Q3 Time** | Delta `(Q3 - Q2)` Ensemble (MAE Loss) | **R² `0.9945`** · MAE `0.3712s` · Median AE `0.2352s` |

### Race-Level Forecasting Metrics (2024–2026, 70 Races)

| Mode | Spearman Rank Corr | Winner Top-1 Accuracy | Podium Top-3 Overlap | Top-10 Points Overlap |
| :--- | :---: | :---: | :---: | :---: |
| **Post-Qualifying Ensemble** | **`0.7017`** | **`58.57%`** | **`67.14%`** | **`79.43%`** |
| **Pre-Qualifying Ensemble** (no grid/quali) | `0.6400` | `34.29%` | `55.24%` | `75.86%` |

*(Pre-Qualifying expected grid prediction achieves MAE `3.0469` and R² `0.5602` on 2024–2026.)*

### Expanding-Window Per-Season Validation (Post-Qualifying)

| Season | Races | Finish MAE | Win ROC-AUC | Podium ROC-AUC | Spearman Corr | Winner Top-1 Acc | Podium Top-3 Overlap | Top-10 Overlap |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2024** | 24 | `2.5775` | `0.9389` | `0.9410` | `0.7955` | `41.67%` | `65.28%` | `85.83%` |
| **2025** | 24 | `3.3201` | `0.9802` | `0.9506` | `0.6423` | `62.50%` | `75.00%` | `75.00%` |
| **2026** | 22 | `3.5040` | `0.9856` | `0.9482` | `0.6842` | `68.18%` | `62.12%` | `76.82%` |

---

## Project Structure

```text
F1_Telemetries-main/
├── pyproject.toml                  # Package metadata, dependencies, and CLI entrypoints
├── README.md
├── .gitignore
├── data/
│   ├── circuits.csv                # Circuit metadata & coordinates/altitude
│   ├── constructors.csv            # Constructor reference table
│   ├── drivers.csv                 # Driver reference table
│   └── features.csv                # Prebuilt & synced race dataset (1950–2026, 27,631 rows)
├── models/
│   ├── finish_position.joblib      # Post-qualifying ensembles
│   ├── points.joblib
│   ├── podium.joblib
│   ├── win.joblib
│   ├── quali_q3.joblib             # Q2 + Δ(Q3-Q2) ensemble
│   ├── metrics.json                # Holdout & expanding-window benchmark results
│   ├── metadata.json               # Feature lists & training cutoff metadata
│   └── pre_quali/                  # Dedicated pre-qualifying ensembles (incl. grid_position.joblib)
├── src/
│   └── f1_telemetry/
│       ├── __init__.py
│       ├── config.py               # Paths, scoring eras, 74 post-quali / 59 pre-quali / 16 Q3 features
│       ├── features.py             # Ergast builder, enrichment, and post-last-race state engine
│       ├── modeling.py             # Ensemble wrappers & race-level probability calibration
│       ├── predict.py              # CLI & Python API for future-race prediction
│       ├── sync.py                 # Jolpica-F1 API season updater
│       ├── telemetry.py            # FastF1 session telemetry inspector
│       └── train.py                # Chronological benchmarking & production training pipeline
└── tests/
    ├── test_features.py            # Leakage causality, pit-lane encoding & state-reset tests
    ├── test_pipeline.py            # Saved artifact & out-of-sample metric gate tests
    └── test_predict.py             # Entity resolution, team-transfer isolation & coherence tests
```

---

## Setup & Installation

This project uses [`uv`](https://docs.astral.sh/uv/) with Python 3.12. On macOS, LightGBM and XGBoost also require OpenMP (`brew install libomp`).

```bash
# 1. Create and populate the uv virtual environment
uv venv F1_telemetry
uv pip install --python F1_telemetry/bin/python -e ".[dev]"
```

*(On macOS, run `brew install libomp` if `libomp.dylib` is not already installed.)*

---

## Usage

### 1. Predict a Future Race (CLI)

Run a **pre-qualifying** prediction on the 22-car grid:

```bash
F1_telemetry/bin/f1-predict --circuit Suzuka --year 2027 --round 1
```

Or pass a JSON file of entries (with optional `grid`, `q1_sec`, `q2_sec` fields for **post-qualifying** mode):

```bash
F1_telemetry/bin/f1-predict --circuit Silverstone --year 2027 --round 12 --entries-json entries.json
```

### 2. Predict via Python API

```python
from f1_telemetry import predict_race, print_predictions

entries = [
    {"driver": "norris", "constructor": "McLaren", "grid": 1, "q1_sec": 88.1, "q2_sec": 87.6},
    {"driver": "verstappen", "constructor": "Red Bull", "grid": 2, "q1_sec": 88.3, "q2_sec": 87.7},
    {"driver": "leclerc", "constructor": "Ferrari", "grid": 3, "q1_sec": 88.5, "q2_sec": 87.9},
    {"driver": "hamilton", "constructor": "Ferrari", "grid": 4, "q1_sec": 88.6, "q2_sec": 88.1},
]

preds = predict_race(entries, circuit_name="Suzuka", target_year=2027, target_round=1)
print_predictions(preds, "Suzuka 2027")
```

### 3. Sync New Race Results & Retrain

```bash
# Pull newly completed seasons/rounds from Jolpica-F1 API
F1_telemetry/bin/f1-sync --seasons 2026 2027

# Re-run chronological benchmarks and retrain production ensembles
F1_telemetry/bin/f1-train
```

### 4. Inspect Session Telemetry via FastF1

```bash
F1_telemetry/bin/f1-telemetry --year 2023 --gp Monaco --session R
```

### 5. Run Tests

```bash
F1_telemetry/bin/pytest -v
```

---

## Tech Stack

- **Data & Scientific Computing**: `pandas`, `numpy`, `scipy`
- **Machine Learning**: `lightgbm`, `xgboost`, `catboost`, `scikit-learn`, `joblib`
- **Telemetry & F1 Data**: `fastf1`, `requests` (Jolpica-F1 Ergast API)
- **Testing & Packaging**: `pytest`, `uv`, `setuptools`
