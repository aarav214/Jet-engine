# ✈️ Jet Engine Predictive Maintenance

A machine-learning project for estimating remaining useful life and visualizing the health of aircraft engines using the NASA **CMAPSS FD001** turbofan-engine dataset.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikit-learn&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-NASA%20CMAPSS-blue">
</p>

## 🎯 Overview

The system learns how engine sensors change as equipment approaches failure, then predicts a normalized **health ratio** from `0` to `1`:

- `100%` — lifecycle start / healthy
- `40–80%` — warning range
- `0%` — end of lifecycle / critical

The project includes model training, validation, NASA test-set evaluation, and an interactive Streamlit dashboard for exploring individual engines and fleet health.

## 🧠 How It Works

1. Load the NASA FD001 training and test records.
2. Derive the true remaining useful life (RUL) for each engine cycle.
3. Normalize RUL by engine lifetime to create `RUL_RATIO` (`0–1`).
4. Train a Random Forest regression model using operational settings and sensor readings.
5. Split data by engine ID so that a validation engine is never seen during training.
6. Save the trained model and selected feature list.
7. Use the model in the dashboard to rank and visualize engine health.

## 🗂️ Project Structure

```text
Jet-engine/
├── dashboard/
│   └── app.py                 # Interactive Streamlit application
├── data/
│   ├── train_FD001.txt        # Training engine trajectories
│   ├── test_FD001.txt         # Test engine trajectories
│   └── RUI_FD001.txt          # Ground-truth RUL values for test engines
├── model/
│   ├── train_rf.py            # Primary engine-wise Random Forest training
│   ├── train_rj.py            # Experimental tuned/trending-feature training
│   ├── evaluate_model.py      # Validation metrics and quick/full evaluation
│   └── evaluate_with_rul.py   # NASA test-set evaluation
└── README.md
```

## 📊 Dataset

The repository uses the **FD001** subset of NASA's C-MAPSS data. Each row describes one engine at a particular operating cycle.

| Column      | Meaning                          |
| ----------- | -------------------------------- |
| `engine_id` | Unique identifier for one engine |
| `cycle`     | Observation cycle                |
| `op1`–`op3` | Operational settings             |
| `s1`–`s21`  | Sensor measurements              |

The training and test files are whitespace-separated and have no header row.

> **Note:** `RUI_FD001.txt` is a repository spelling variant of the NASA `RUL_FD001.txt` file. `evaluate_with_rul.py` recognizes both names.

## 🚀 Getting Started

### 1. Clone and enter the project

```bash
git clone <repository-url>
cd Jet-engine
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn streamlit plotly
```

## 🤖 Train the Model

The primary training pipeline uses an engine-wise 80/20 split, so complete engine trajectories remain together in training or validation.

```bash
python model/train_rf.py
```

This creates:

```text
model/rf_model.pkl
```

The file contains:

- the trained Random Forest estimator,
- the feature list,
- the target name,
- model description, and
- validation RMSE in cycles.

## 📈 Evaluate the Model

Run a quick validation using a sample of engines:

```bash
python model/evaluate_model.py
```

Run the complete training-set validation:

```bash
python model/evaluate_model.py --full
```

Evaluate against the provided NASA test RUL values:

```bash
python model/evaluate_with_rul.py
```

Reported metrics include RMSE, MAE, ratio-space MAE, and $R^2$ where available.

## 🖥️ Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

Dashboard features:

- Select an engine by ID.
- View health percentage and maintenance status.
- Inspect health trends across engine cycles.
- Enable lite mode for downsampling and faster rendering.
- Display detailed cycle predictions on demand.
- Compare the lowest-health engines in the fleet.

## ⚙️ Model Configuration

The primary model uses:

- `300` trees
- Maximum depth of `25`
- Minimum `5` samples required to split
- Minimum `2` samples per leaf
- Square-root feature sampling
- A fixed random seed for reproducibility
- Parallel training with `n_jobs=-1`

Selected features include the cycle, operational settings, and a subset of informative sensors.

## 📌 Health Thresholds

| Health    | Status   | Suggested meaning                     |
| --------- | -------- | ------------------------------------- |
| Above 80% | Healthy  | Continue normal operation             |
| 40–80%    | Warning  | Degradation detected; monitor closely |
| Below 40% | Critical | Maintenance strongly recommended      |

Thresholds are demonstration values for visualization and should not replace certified maintenance procedures.

## 🧪 Reproducibility

- Both primary scripts resolve paths relative to their own location, so they can be run from the project directory or elsewhere.
- Engine-wise splitting prevents rows from the same engine appearing in both training and validation subsets.
- The model and dashboard use a fixed feature/package format stored in `rf_model.pkl`.

## ⚠️ Limitations

- Results are specific to the NASA FD001 operating conditions and fault mode.
- The health trend is a regression estimate, not a physical diagnostic.
- The maintenance outlook in the dashboard is a rough visual estimate, not a warranty or safety recommendation.
- `train_rj.py` is an experimental hyperparameter-search script and does not currently save a model package.
- The main dashboard requires `model/rf_model.pkl`; run `train_rf.py` first if the file is missing.

## 📚 References

- NASA Prognostics Data Repository — C-MAPSS
- Saxena, Goebel, Simon, and Eklund — _Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation_

## 📄 License

Add a license for the repository if it will be distributed publicly. Until then, keep dataset usage and redistribution in line with the original NASA data terms.
