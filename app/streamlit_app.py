import streamlit as st, pandas as pd, joblib, numpy as np, json
from pathlib import Path
from datetime import datetime
import plotly.express as px

st.set_page_config(page_title="ExoHunt.AI", layout="wide")
st.title("🔭 ExoHunt.AI — Exoplanet Classifier")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
EXP_PATH = ROOT / "data" / "processed" / "experiments.json"

def load_experiments():
    if EXP_PATH.exists():
        try:
            return json.loads(EXP_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []

def save_experiment(rec: dict):
    recs = load_experiments()
    recs.append(rec)
    EXP_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXP_PATH.write_text(json.dumps(recs, indent=2, ensure_ascii=False), encoding="utf-8")

# --- Model selector ---
st.sidebar.header("Model")
model_choice = st.sidebar.selectbox(
    "Select model",
    ["xgb_cumulative.joblib", "xgb_toi.joblib", "xgb_k2pandc.joblib"]
)
model_path = MODELS_DIR / model_choice
if not model_path.exists():
    st.info(
        "Selected model file not found.\n\n"
        "1) `python -m src.ingest.download_nasa_tables`\n"
        "2) `python -m src.train.train_baseline --table cumulative` (or toi/k2pandc)"
    )
    st.stop()

pack = joblib.load(model_path)
pipe   = pack["pipeline"]
labels = pack["labels"]            # ["CONFIRMED","CANDIDATE","FALSE POSITIVE"]
features = pack["features"]

tabs = st.tabs(["🔎 Classify", "🧾 History"])

with tabs[0]:
    st.write("**Expected numeric columns:**", len(features))
    with st.expander("Show columns"):
        st.code("\n".join(features), language="text")

    uploaded = st.file_uploader("Upload a CSV with at least those columns", type=["csv"])

    if uploaded:
        # --------------------------
        # PREDICTION
        # --------------------------
        df = pd.read_csv(uploaded)
        X = df.reindex(columns=features)
        preds = pipe.predict(X)
        probs = pipe.predict_proba(X)

        out = df.copy()
        out["prediction"] = [labels[i] for i in preds]
        for i, lab in enumerate(labels):
            out[f"proba_{lab}"] = probs[:, i]

        st.success("Predictions ready")
        show_only_pred = st.checkbox("Show only prediction columns", value=False)
        if show_only_pred:
            cols = [c for c in out.columns if c.startswith(("kep","koi","tic","toi","epic","pl_","sy_","st_"))] \
                   + ["prediction","proba_CONFIRMED","proba_CANDIDATE","proba_FALSE POSITIVE"]
            cols = [c for c in cols if c in out.columns]
            st.dataframe(out[cols].head(200), use_container_width=True)
        else:
            st.dataframe(out.head(50), use_container_width=True)

        csv_bytes = out.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv_bytes, "exohunt_predictions.csv", "text/csv")

        # --------------------------
        # PREDICTED CLASS DISTRIBUTION
        # --------------------------
        st.subheader("Predicted class distribution")
        counts = out["prediction"].value_counts().reindex(labels, fill_value=0)
        fig = px.bar(counts, labels={"index": "Class", "value": "Count"})
        st.plotly_chart(fig, use_container_width=True)

        # --------------------------
        # METRICS (if a ground-truth label exists in the CSV)
        # --------------------------
        from sklearn.metrics import classification_report
        gt = None
        if "koi_disposition" in df.columns:
            gt = df["koi_disposition"].astype(str).str.upper()
        elif "tfopwg_disp" in df.columns:
            map_toi = {"KP":"CONFIRMED","CP":"CONFIRMED","PC":"CANDIDATE","APC":"CANDIDATE",
                       "FP":"FALSE POSITIVE","FA":"FALSE POSITIVE","EB":"FALSE POSITIVE"}
            gt = df["tfopwg_disp"].astype(str).str.upper().map(map_toi)
        elif "archive_disposition" in df.columns:
            gt = df["archive_disposition"].astype(str).str.upper()

        report_txt = None
        if gt is not None:
            mask = gt.isin(labels)
            if mask.any():
                st.subheader("Metrics vs. ground truth in file")
                report_txt = classification_report(gt[mask], out.loc[mask, "prediction"], labels=labels, digits=4)
                st.text(report_txt)

        # --------------------------
        # TOP CANDIDATES (science prioritization)
        # --------------------------
        st.subheader("Top candidates with high probability of 'CONFIRMED'")
        idx_conf = labels.index("CONFIRMED")
        out["score_confirmed"] = probs[:, idx_conf]

        # Candidate pool selection
        pool_opt = st.radio(
            "Where to draw the candidate pool from?",
            ["Candidates from file (gt=CANDIDATE)", "Not confirmed by the model", "All"],
            horizontal=True,
        )
        if pool_opt.startswith("Candidates") and (gt is not None) and (gt == "CANDIDATE").any():
            pool = out[gt == "CANDIDATE"].copy()
        elif pool_opt.startswith("Not confirmed"):
            pool = out[out["prediction"] != "CONFIRMED"].copy()
        else:
            pool = out.copy()

        # Threshold and list size
        thr = st.slider("Minimum probability threshold for 'CONFIRMED'",
                        0.00, 0.99, 0.40, 0.01)
        topk = st.number_input("How many to show?", min_value=5, max_value=200, value=50, step=5)

        # Filter by threshold
        cand = pool[pool["score_confirmed"] >= thr].sort_values("score_confirmed", ascending=False).head(int(topk))

        # Fallback: show Top-N if nothing passes threshold
        if cand.empty:
            st.info("No candidates above the threshold. Showing Top-N by score (no threshold).")
            cand = pool.sort_values("score_confirmed", ascending=False).head(int(topk))

        # Columns to show
        cols_show = [c for c in cand.columns if c.startswith(("kep","koi","tic","toi","epic","pl_","sy_","st_"))] \
                    + ["prediction","proba_CONFIRMED","proba_CANDIDATE","proba_FALSE POSITIVE","score_confirmed"]
        cols_show = [c for c in cols_show if c in cand.columns]

        st.dataframe(cand[cols_show], use_container_width=True)
        st.download_button("Download Top candidates",
                           cand.to_csv(index=False).encode("utf-8"),
                           "exohunt_top_candidates.csv", "text/csv")

        # (Optional) view probability distribution in the pool
        with st.expander("Distribution of P(CONFIRMED) in the selected pool"):
            fig_hist = px.histogram(pool, x="score_confirmed", nbins=30,
                                    labels={"score_confirmed":"P(CONFIRMED)"},
                                    title="Probability distribution in the selected pool")
            st.plotly_chart(fig_hist, use_container_width=True)

        # --------------------------
        # EXPLAINABILITY (SHAP)
        # --------------------------
        st.subheader("Explainability (SHAP) — mean importance for 'CONFIRMED'")
        try:
            import shap
            pre = pipe.named_steps["pre"]; clf = pipe.named_steps["clf"]
            sample = df.reindex(columns=features).head(2000)
            Xtr = pre.transform(sample)
            if hasattr(Xtr, "toarray"): Xtr = Xtr.toarray()
            explainer = shap.TreeExplainer(clf)
            shap_values = explainer.shap_values(Xtr)
            if isinstance(shap_values, list):
                sv = shap_values[idx_conf]
            else:
                sv = shap_values[:, :, idx_conf]
            importances = pd.Series(np.mean(np.abs(sv), axis=0), index=features).sort_values(ascending=False).head(20)
            fig_imp = px.bar(importances[::-1], orientation="h",
                             labels={"value": "mean |SHAP|", "index": "Feature"})
            st.plotly_chart(fig_imp, use_container_width=True)
        except Exception as e:
            st.info(f"SHAP not available: {e}")

        # --------------------------
        # SAVE EXPERIMENT
        # --------------------------
        st.divider()
        exp_name = st.text_input("Experiment name", value=f"{model_choice} @ {uploaded.name}")
        if st.button("Save experiment"):
            rec = {
                "datetime": datetime.now().isoformat(timespec="seconds"),
                "model": model_choice,
                "file": uploaded.name,
                "n_rows": int(len(out)),
                "counts": counts.to_dict(),
                "threshold": float(thr),
                "topk": int(topk),
                "has_metrics": bool(report_txt),
                "report": report_txt or "",
            }
            save_experiment(rec)
            st.success("✅ Experiment saved to data/processed/experiments.json")

with tabs[1]:
    st.subheader("Experiment history")
    recs = load_experiments()
    if not recs:
        st.info("No experiments yet. Go back to *Classify* and use the button.")
    else:
        dfh = pd.DataFrame(recs)
        st.dataframe(dfh.sort_values("datetime", ascending=False), use_container_width=True)
        st.download_button("Download history (JSON)",
                           json.dumps(recs, indent=2, ensure_ascii=False).encode("utf-8"),
                           "experiments.json", "application/json")
