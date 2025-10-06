from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ..app_utils.io_paths import RAW_DIR, MODELS_DIR, PROCESSED_DIR

LEAKY_TOKENS = [
    "flag", "disp", "dispo", "disposition", "label", "score",
    "qual", "quality", "default", "vet", "notes", "comment"
]

EXPLICIT_DROP = {
    "cumulative": [  # KOI (Kepler)
        "koi_score", "koi_fpflag_nt", "koi_fpflag_ss",
        "koi_fpflag_co", "koi_fpflag_ec"
    ],
    "toi": [  # TESS TOI
        # tfopwg_disp is string; it does not enter numeric set anyway
    ],
    "k2pandc": [  # K2 Planets & Candidates
        "default_flag"
    ],
}

def remove_leaky_columns(df, table):
    to_drop = set()
    for c in df.columns:
        lc = c.lower()
        if any(tok in lc for tok in LEAKY_TOKENS):
            to_drop.add(c)
    for c in EXPLICIT_DROP.get(table, []):
        if c in df.columns:
            to_drop.add(c)

    if to_drop:
        print(f"[anti-leak] Dropping {len(to_drop)} columns:", sorted(to_drop)[:15], "...")
        df = df.drop(columns=list(to_drop), errors="ignore")
    return df


LABEL_MAP_TOI = {
    "KP": "CONFIRMED", "CP": "CONFIRMED",
    "PC": "CANDIDATE", "APC": "CANDIDATE",
    "FP": "FALSE POSITIVE", "FA": "FALSE POSITIVE", "EB": "FALSE POSITIVE",
}
LABEL_ORDER = ["CONFIRMED", "CANDIDATE", "FALSE POSITIVE"]

def load_and_label(table: str) -> pd.DataFrame:
    path = RAW_DIR / f"{table}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Download first with download_nasa_tables.py")
    df = pd.read_csv(path)
    df = remove_leaky_columns(df, table)

    if table == "cumulative":
        df["label"] = df["koi_disposition"].astype(str).str.upper()
    elif table == "toi":
        col = "tfopwg_disp" if "tfopwg_disp" in df.columns else None
        if col is None:
            cands = [c for c in df.columns if "disp" in c.lower()]
            col = cands[0] if cands else None
        if col is None:
            raise ValueError("Could not find a disposition column in TOI")
        df["label"] = df[col].astype(str).str.upper().map(LABEL_MAP_TOI).fillna("CANDIDATE")
    elif table == "k2pandc":
        col = "archive_disposition" if "archive_disposition" in df.columns else None
        if col is None:
            for c in ["k2_archive_disposition", "disp", "disposition"]:
                if c in df.columns:
                    col = c; break
        if col is None:
            raise ValueError("Could not find a disposition column in k2pandc")
        df["label"] = df[col].astype(str).str.upper()
    else:
        raise ValueError(table)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if not any(tok in c.lower() for tok in ["rowid","id","index"])]
    X = df[num_cols].copy()
    y_text = df["label"].copy()
    y_text = y_text.where(y_text.isin(LABEL_ORDER))
    mask = y_text.notna()
    X, y_text = X[mask], y_text[mask]
    keep = [c for c in X.columns if X[c].isna().mean() <= 0.40]
    X = X[keep]
    label_to_int = {lab:i for i,lab in enumerate(LABEL_ORDER)}
    y = y_text.map(label_to_int).astype(int)
    out = X.copy(); out["label"] = y_text.values; out["y"] = y.values

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PROCESSED_DIR / f"{table}_numeric_with_label.parquet", index=False)
    (PROCESSED_DIR / f"{table}_meta.json").write_text(json.dumps({
        "table": table, "n_rows": int(out.shape[0]), "n_features": int(X.shape[1]),
        "features": X.columns.tolist(), "labels": LABEL_ORDER
    }, indent=2))
    return out

def build_pipeline(feature_names: list[str]) -> Pipeline:
    pre = ColumnTransformer([("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ]), feature_names)])
    model = XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        objective="multi:softprob", eval_metric="mlogloss",
        n_jobs=0, tree_method="hist",
    )
    return Pipeline([("pre", pre), ("clf", model)])

def train_one(table: str) -> Path:
    df = load_and_label(table)
    features = [c for c in df.columns if c not in ["label","y"]]
    X, y = df[features], df["y"].values
    pipe = build_pipeline(features)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipe, X, y, cv=cv, method="predict")
    print(f"\n=== METRICS (5-fold CV) — {table} ===")
    print(classification_report(y, y_pred, target_names=LABEL_ORDER, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y, y_pred))
    pipe.fit(X, y)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = MODELS_DIR / f"xgb_{table}.joblib"
    joblib.dump({"pipeline":pipe,"labels":LABEL_ORDER,"features":features,"table":table}, out)
    print(f"\nModel saved to: {out}")
    return out

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--table", choices=["cumulative","toi","k2pandc"], default="cumulative")
    args = p.parse_args(argv)
    train_one(args.table)

if __name__ == "__main__":
    main()
