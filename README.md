ExoHunt.AI — Exoplanet Classifier

ExoHunt.AI is a reproducible pipeline + Streamlit app that classifies exoplanet candidates from NASA public data (Kepler KOI, TESS TOI, K2 PandC).
It enforces an anti-leak filter (drops label-like fields) and reports predictions, per-class metrics (when labels exist), and SHAP-based explanations.

Data sources

Kepler KOI cumulative (data/raw/cumulative.csv)

TESS TOI (data/raw/toi.csv)

K2 Planets & Candidates (data/raw/k2pandc.csv)

All three are public tables from the NASA Exoplanet Archive. Files above are the raw CSVs used for training/testing in this prototype.

Quick start
# 1) Install
pip install -r requirements.txt

# 2) (Optional) Retrain a model on each table
python -m src.train.train_baseline --table cumulative
python -m src.train.train_baseline --table toi
python -m src.train.train_baseline --table k2pandc

# 3) Run the app
streamlit run app/streamlit_app.py

How to use the app

Select a model (xgb_cumulative.joblib, xgb_toi.joblib, xgb_k2pandc.joblib).

Upload a CSV that contains the expected numeric columns.

See predictions, class distribution, and (if GT labels are present) metrics.

Inspect Top candidates (threshold + pool selection) and SHAP feature importance.

Export CSVs and Save experiment to build the run history.

Anti-leak (label leakage guard)

Before modeling, columns whose names contain tokens like flag, disp, dispo, disposition, label, score, vet, notes, comment, etc. are dropped, plus table-specific fields (e.g., koi_score, koi_fpflag_*, default_flag). This avoids training on metadata that “gives away” the label.

Models

XGBoost (multi:softprob) inside a scikit-learn Pipeline

5-fold Stratified CV for evaluation

Preprocessing: median imputation + standard scaling (numeric features)

Outputs (examples)

outputs/top_candidates_cumulative.csv

outputs/top_candidates_toi.csv

outputs/top_candidates_k2pandc.csv

outputs/experiments.json (app history export)

Tech

Python · pandas · NumPy · scikit-learn · XGBoost · SHAP · Plotly · Streamlit · pyarrow · joblib

Disclaimer

Research prototype on public data. Probabilistic outputs are intended to prioritize follow-up, not to be definitive labels.
