"""Fleet health dashboard: remaining useful life of every test engine, with maintenance alerts.

    streamlit run streamlit_app.py

Uses the predictions saved by run_experiments.py, so it needs no model training and no PyTorch.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
BLUE, INK2, GRID = "#257de0", "#666666", "#e7e7e7"
MODEL_NAMES = {
    "ridge": "Ridge regression", "hgb": "Gradient boosting", "cnn": "1D CNN", "ensemble": "GB + CNN ensemble",
    "pooled_hgb": "Gradient boosting (all data)", "pooled_cnn": "1D CNN (all data)",
    "pooled_ensemble": "GB + CNN ensemble (all data)",
}

st.set_page_config(page_title="Turbofan fleet health", layout="wide")


@st.cache_data
def load():
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    pred = pd.read_csv(ROOT / "results" / "test_predictions.csv.gz")
    return metrics, pred


metrics, pred = load()

st.title("Turbofan fleet health")
st.caption("Remaining useful life (RUL) predicted for 707 NASA C-MAPSS test engines that the models never saw "
           "during training. RUL is in cycles (flights) and capped at 125, as in the training target.")

with st.sidebar:
    subset = st.selectbox("Dataset", list(metrics["subsets"]),
                          format_func=lambda s: f"{s} · {metrics['subsets'][s]['info']['conditions']} condition(s), "
                                                f"{metrics['subsets'][s]['info']['fault_modes']}")
    res = metrics["subsets"][subset]
    tuned = res["maintenance"]["tuned"]["threshold"]
    threshold = st.slider("Plan an overhaul when predicted RUL is at or below", 5, 60,
                          int(round(sum(tuned) / len(tuned))), help="Default: the threshold tuned in the cost study")
    lead = st.slider("Watch list margin (cycles above the threshold)", 5, 50, 20)

sel = res["selected"]
m = res["models"][sel]["test"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model (chosen by cross-validation)", MODEL_NAMES[sel])
c2.metric("Test RMSE", f"{m['rmse']:.1f} cycles")
c3.metric("80% interval coverage", f"{res['intervals']['80']['test_coverage']:.0%}")
c4.metric("Cost saving vs fixed schedule", f"{res['maintenance']['saving_vs_fixed']:.0%}")

d = pred[pred["subset"] == subset]
last = d.groupby("engine_id").tail(1).copy()
last["status"] = "Healthy"
last.loc[last["pred"] <= threshold + lead, "status"] = "Watch"
last.loc[last["pred"] <= threshold, "status"] = "Plan overhaul"

left, right = st.columns([3, 2])
with right:
    st.subheader("Fleet at its latest cycle")
    counts = last["status"].value_counts().reindex(["Plan overhaul", "Watch", "Healthy"], fill_value=0)
    st.write(f"**{counts['Plan overhaul']}** plan overhaul · **{counts['Watch']}** watch · "
             f"**{counts['Healthy']}** healthy")
    table = (last.sort_values("pred")[["unit", "cycle", "pred", "lo80", "hi80", "rul_capped", "status"]]
             .rename(columns={"unit": "Engine", "cycle": "Cycles flown", "pred": "Predicted RUL",
                              "lo80": "80% low", "hi80": "80% high", "rul_capped": "True RUL", "status": "Status"}))
    st.dataframe(table, hide_index=True, height=420,
                 column_config={c: st.column_config.NumberColumn(format="%.0f")
                                for c in ["Predicted RUL", "80% low", "80% high", "True RUL"]})

with left:
    engines = last.sort_values("pred")["engine_id"].tolist()
    eid = st.selectbox("Engine", engines, format_func=lambda e: f"Engine {int(e.split('-')[1])}")
    e = d[d["engine_id"] == eid]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(e["cycle"], e["lo80"], e["hi80"], color=BLUE, alpha=0.12, lw=0, label="80% interval")
    ax.plot(e["cycle"], e["rul_capped"], color=INK2, lw=2, label="true RUL (capped)")
    ax.plot(e["cycle"], e["pred"], color=BLUE, lw=2, label="predicted RUL")
    ax.axhline(threshold, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.text(e["cycle"].min(), threshold + 2, f"overhaul threshold ({threshold})", color=INK2, fontsize=9)
    ax.set_xlabel("cycle (flight)")
    ax.set_ylabel("remaining useful life (cycles)")
    ax.set_ylim(0, 160)
    ax.grid(color=GRID)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    st.pyplot(fig)
    row = last[last["engine_id"] == eid].iloc[0]
    st.write(f"At cycle {int(row['cycle'])} the model predicts **{row['pred']:.0f} cycles** of remaining life "
             f"(80% interval {row['lo80']:.0f} to {row['hi80']:.0f}). NASA's true value: {row['rul_capped']:.0f}.")

st.subheader("How every model did on this dataset")
rows = [{"Model": MODEL_NAMES[k], "CV RMSE": v["cv"]["rmse"], "Test RMSE": v["test"]["rmse"],
         "Test MAE": v["test"]["mae"], "NASA score": v["test"]["nasa_score"]}
        for k, v in res["models"].items() if k in MODEL_NAMES]
st.dataframe(pd.DataFrame(rows).round(1), hide_index=True)
st.caption("CV: 5-fold cross-validation grouped by engine, scored on the last 150 cycles of held-out training "
           "engines. Test: last recorded cycle of every test engine. NASA score: asymmetric, punishes late "
           "predictions harder. Source code and method: see the README.")
