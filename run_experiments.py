"""Run every experiment in this project and save the results.

    python run_experiments.py            # full run (about 30 minutes on a 4-core laptop CPU)
    python run_experiments.py --quick    # small smoke test (FD001 only, few epochs)

Outputs
    results/metrics.json                 all numbers quoted in the README
    results/test_predictions.csv.gz      selected model, every test cycle, with 80% / 90% intervals
    results/oof_predictions.csv.gz       out-of-fold predictions of every model (training engines)
    models/<subset>.joblib               the selected model for each dataset
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from a fresh clone without installing

from pdm.conformal import BinnedConformal  # noqa: E402
from pdm.data import RUL_CAP, SUBSET_INFO, SUBSETS, engine_lives, load_all  # noqa: E402
from pdm.maintenance import Costs, compare  # noqa: E402
from pdm.metrics import coverage, mae, nasa_score, rmse  # noqa: E402
from pdm.pipeline import DECISION_ZONE, RULModel, assign_folds, cross_val_predict, decision_zone  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"
MODELS = ROOT / "models"
COST_RATIOS = [2, 3, 5, 7.5, 10, 15, 20, 30, 50]


def cached(name: str, fn):
    """Save expensive predictions so a re-run (e.g. after a plotting change) is instant."""
    path = CACHE / f"{name}.npz"
    if path.exists():
        d = np.load(path)
        return d["oof"], d["test"]
    t0 = time.time()
    oof, test = fn()
    np.savez_compressed(path, oof=oof, test=test)
    print(f"  {name:28s} {time.time() - t0:6.0f} s", flush=True)
    return oof, test


def run_model(train, test, folds, kind, name, **kw):
    def fn():
        oof = cross_val_predict(train, kind, folds, **kw)
        final = RULModel(kind, **kw).fit(train)
        joblib.dump(final, CACHE / f"{name}.joblib", compress=3)
        return oof, final.predict(test)
    return fn


def final_model(name, kind, data, **kw):
    """The model fitted on all training engines of `data` (saved while running the experiment)."""
    path = CACHE / f"{name}.joblib"
    if not path.exists():
        joblib.dump(RULModel(kind, **kw).fit(data), path, compress=3)
    return joblib.load(path)


def is_last(df: pd.DataFrame) -> np.ndarray:
    return (df.groupby("engine_id").cumcount(ascending=False) == 0).to_numpy()


def scores(df: pd.DataFrame, pred: np.ndarray, rows: np.ndarray) -> dict:
    y = df["rul_capped"].to_numpy(dtype=float)[rows]
    p = pred[rows]
    return {"rmse": rmse(y, p), "mae": mae(y, p), "nasa_score": nasa_score(y, p), "n": int(rows.sum())}


def main(quick: bool = False) -> None:
    global CACHE
    import torch

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    if quick:
        CACHE = RESULTS / "cache-quick"
    for d in (RESULTS, CACHE, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    cnn_kw = {"epochs": 3 if quick else 25}
    subsets = ("FD001",) if quick else SUBSETS

    train, test = load_all()
    train = train[train["subset"].isin(subsets)].reset_index(drop=True)
    test = test[test["subset"].isin(subsets)].reset_index(drop=True)
    folds = assign_folds(train, n_splits=5, seed=42)
    lives = engine_lives(train)
    train["life"] = train["engine_id"].map(lives)
    print(f"{train['engine_id'].nunique()} training engines ({len(train):,} cycles), "
          f"{test['engine_id'].nunique()} test engines ({len(test):,} cycles)")

    oof = pd.DataFrame(index=train.index)
    tst = pd.DataFrame(index=test.index)

    # E1: one model per dataset (Ridge, gradient boosting, CNN) + E2: regime-normalization ablation
    print("E1/E2  per-dataset models")
    for s in subsets:
        tr_m, te_m = (train["subset"] == s).to_numpy(), (test["subset"] == s).to_numpy()
        tr_s, te_s = train[tr_m], test[te_m]
        jobs = [("ridge", "ridge", {}), ("hgb", "hgb", {}), ("cnn", "cnn", cnn_kw)]
        if SUBSET_INFO[s]["conditions"] > 1:
            jobs.append(("hgb_no_regime_norm", "hgb", {"per_regime": False}))
        for col, kind, kw in jobs:
            o, t = cached(f"{s}_{col}", run_model(tr_s, te_s, folds, kind, f"{s}_{col}", **kw))
            oof.loc[tr_m, col], tst.loc[te_m, col] = o, t
    oof["ensemble"] = (oof["hgb"] + oof["cnn"]) / 2
    tst["ensemble"] = (tst["hgb"] + tst["cnn"]) / 2

    # E3: does more data help? One model trained on all engines of all datasets
    print("E3     pooled models (all datasets together)")
    for col, kind, kw in [("pooled_hgb", "hgb", {}), ("pooled_cnn", "cnn", cnn_kw)]:
        name = f"{'-'.join(subsets)}_{col}"
        o, t = cached(name, run_model(train, test, folds, kind, name, **kw))
        oof[col], tst[col] = o, t
    oof["pooled_ensemble"] = (oof["pooled_hgb"] + oof["pooled_cnn"]) / 2
    tst["pooled_ensemble"] = (tst["pooled_hgb"] + tst["pooled_cnn"]) / 2

    candidates = ["ridge", "hgb", "cnn", "ensemble", "pooled_hgb", "pooled_cnn", "pooled_ensemble"]
    last = is_last(test)
    dz = decision_zone(train)
    metrics = {"setup": {
        "rul_cap": RUL_CAP, "cv_folds": 5, "cv_scored_on": f"last {DECISION_ZONE} cycles of each held-out engine",
        "test_scored_on": "last recorded cycle of each test engine (NASA protocol)",
        "train_engines": int(train["engine_id"].nunique()), "train_cycles": int(len(train)),
        "test_engines": int(test["engine_id"].nunique()), "test_cycles": int(len(test)),
        "python": platform.python_version(), "quick": quick,
    }, "subsets": {}}

    test_out, models_used = [], {}
    for s in subsets:
        tr_m, te_m = (train["subset"] == s).to_numpy(), (test["subset"] == s).to_numpy()
        tr_s, te_s = train[tr_m], test[te_m]
        has_ablation = "hgb_no_regime_norm" in oof and oof.loc[tr_m, "hgb_no_regime_norm"].notna().all()
        cols = candidates + (["hgb_no_regime_norm"] if has_ablation else [])
        res = {"info": {**SUBSET_INFO[s], "train_engines": int(tr_s["engine_id"].nunique()),
                        "test_engines": int(te_s["engine_id"].nunique())}, "models": {}}
        for c in cols:
            res["models"][c] = {
                "cv": scores(tr_s, oof.loc[tr_m, c].to_numpy(), dz[tr_m]),
                "test": scores(te_s, tst.loc[te_m, c].to_numpy(), last[te_m]),
            }
        best = min(candidates, key=lambda c: res["models"][c]["cv"]["rmse"])
        res["selected"] = best
        models_used[s] = best

        # E4: prediction intervals, calibrated on out-of-fold errors, checked on the test set
        p_oof, p_test = oof.loc[tr_m, best].to_numpy(), tst.loc[te_m, best].to_numpy()
        y_oof = tr_s["rul_capped"].to_numpy(dtype=float)
        out = te_s[["subset", "engine_id", "unit", "cycle", "rul", "rul_capped"]].copy()
        out["pred"] = p_test
        res["intervals"] = {}
        for level in (80, 90):
            cal = BinnedConformal(alpha=1 - level / 100).fit(p_oof, y_oof)
            lo, hi = cal.interval(p_test)
            out[f"lo{level}"], out[f"hi{level}"] = lo, hi
            yl = te_s["rul_capped"].to_numpy(dtype=float)[last[te_m]]
            res["intervals"][str(level)] = {
                "test_coverage": coverage(yl, lo[last[te_m]], hi[last[te_m]]),
                "mean_width": float(np.mean(hi[last[te_m]] - lo[last[te_m]])),
                "half_width_by_bin": [round(float(q), 2) for q in cal.q_],
            }
        test_out.append(out)

        # E5: maintenance cost study on the training engines (they really ran to failure)
        traj = tr_s[["engine_id", "cycle", "life"]].assign(pred=p_oof)
        res["maintenance"] = compare(traj, Costs())
        res["sensitivity"] = []
        for r in COST_RATIOS:
            c = compare(traj, Costs(failure=float(r)))
            res["sensitivity"].append({"failure_cost": r, "saving_vs_fixed": c["saving_vs_fixed"],
                                       "saving_vs_run_to_failure": c["saving_vs_run_to_failure"]})
        metrics["subsets"][s] = res
        print(f"  {s}: selected {best:16s} CV RMSE {res['models'][best]['cv']['rmse']:5.2f}  "
              f"test RMSE {res['models'][best]['test']['rmse']:5.2f}  "
              f"80% coverage {res['intervals']['80']['test_coverage']:.0%}  "
              f"saving vs fixed {res['maintenance']['saving_vs_fixed']:.0%}")

    # whole fleet (all datasets together), using each dataset's selected model
    allp = pd.concat(test_out).loc[test.index]
    y_last = test["rul_capped"].to_numpy()[last]
    metrics["fleet"] = {"test": scores(test, allp["pred"].to_numpy(), last)}
    for level in (80, 90):
        lo, hi = allp[f"lo{level}"].to_numpy()[last], allp[f"hi{level}"].to_numpy()[last]
        metrics["fleet"][f"coverage{level}"] = coverage(y_last, lo, hi)
    metrics["selected_models"] = models_used
    strategies = ("Run to failure", "Fixed interval", "Predictive")
    fleet = {}
    for k in strategies:  # every dataset keeps its own tuned schedule / threshold; totals over all engines
        parts = [metrics["subsets"][s]["maintenance"][k] for s in subsets]
        cycles = sum(p["cycles_flown"] for p in parts)
        fleet[k] = {"failures": sum(p["failures"] for p in parts), "planned": sum(p["planned"] for p in parts),
                    "cycles_flown": cycles,
                    "cost_per_1000_cycles": 1000 * sum(p["total_cost"] for p in parts) / cycles}
    pred_cost = fleet["Predictive"]["cost_per_1000_cycles"]
    fleet["saving_vs_fixed"] = 1 - pred_cost / fleet["Fixed interval"]["cost_per_1000_cycles"]
    fleet["saving_vs_run_to_failure"] = 1 - pred_cost / fleet["Run to failure"]["cost_per_1000_cycles"]
    metrics["fleet"]["maintenance"] = fleet

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # 4 decimals keep every score exact when recomputed from this file (make_excel.py does that in Excel)
    allp.round(4).to_csv(RESULTS / "test_predictions.csv.gz", index=False)
    keep = ["subset", "engine_id", "cycle", "rul", "rul_capped", "life"]
    pd.concat([train[keep], oof.round(2)], axis=1).to_csv(RESULTS / "oof_predictions.csv.gz", index=False)
    print("saved results/metrics.json, results/test_predictions.csv.gz, results/oof_predictions.csv.gz")

    if quick:
        return
    # the selected model of each dataset, fitted on all its training engines, for reuse (see README)
    for s, best in models_used.items():
        pooled = best.startswith("pooled_")
        data = train if pooled else train[train["subset"] == s]
        prefix = f"{'-'.join(subsets)}_pooled" if pooled else s
        kinds = ["hgb", "cnn"] if best.endswith("ensemble") else [best.replace("pooled_", "")]
        fitted = [final_model(f"{prefix}_{k}", k, data, **(cnn_kw if k == "cnn" else {})) for k in kinds]
        joblib.dump({"subset": s, "selected": best, "models": fitted}, MODELS / f"{s}.joblib", compress=3)
    print("saved models/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fast smoke test on FD001 only")
    main(**vars(ap.parse_args()))
