"""Draw every figure in results/figures from the saved results.

    python run_experiments.py   # first: trains the models and writes results/
    python make_figures.py
"""
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from a fresh clone without installing

from pdm.conditions import RegimeNormalizer  # noqa: E402
from pdm.data import RUL_CAP, SENSORS, SUBSETS, load_subset  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# palette: categorical slots in fixed order, recessive chrome, text in ink colours only
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BLUE_LIGHT, NEUTRAL = "#9dc8f7", "#cfcfcf"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]

MODEL_LABELS = {
    "ridge": "Ridge regression",
    "hgb": "Gradient boosting",
    "cnn": "1D CNN",
    "ensemble": "GB + CNN ensemble",
    "pooled_hgb": "Gradient boosting, all data",
    "pooled_cnn": "1D CNN, all data",
    "pooled_ensemble": "GB + CNN ensemble, all data",
}
DATASET_LABELS = {
    "FD001": "FD001 · 1 condition, 1 fault",
    "FD002": "FD002 · 6 conditions, 1 fault",
    "FD003": "FD003 · 1 condition, 2 faults",
    "FD004": "FD004 · 6 conditions, 2 faults",
}

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1.0,
    "axes.labelcolor": INK2,
    "axes.titlesize": 12.5,
    "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 10.5,
    "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "figure.facecolor": SURFACE,
    "savefig.dpi": 200,
    "savefig.facecolor": SURFACE,
})


def title(fig, text: str, sub: str | None = None, y: float = 0.985) -> None:
    fig.text(0.012, y, text, fontsize=15, fontweight="semibold", color=INK, va="top")
    if sub:
        fig.text(0.012, y - 0.055, sub, fontsize=11, color=INK2, va="top")


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print("wrote", FIGURES / name)


def _px(ax):
    """Data units per pixel along x and y (the axes limits must be final)."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    return 1 / abs(x1 - x0), 1 / abs(y1 - y0)


def hbar(ax, y, length, thickness, color, radius_px=8):
    """Horizontal bar, square at the baseline, rounded at the data end."""
    ux, uy = _px(ax)
    rx = min(radius_px * ux, length / 2)
    ax.add_patch(FancyBboxPatch((0, y - thickness / 2), length, thickness, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=(radius_px * uy) / rx if rx else 1, fc=color, ec="none", zorder=2))
    ax.add_patch(Rectangle((0, y - thickness / 2), rx, thickness, fc=color, ec="none", zorder=2))


def vbar(ax, x, height, thickness, color, radius_px=8):
    """Vertical bar, square at the baseline, rounded at the data end."""
    ux, uy = _px(ax)
    ry = min(radius_px * uy, height / 2)
    rx = radius_px * ux
    ax.add_patch(FancyBboxPatch((x - thickness / 2, 0), thickness, height, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=ry / rx, fc=color, ec="none", zorder=2))
    ax.add_patch(Rectangle((x - thickness / 2, 0), thickness, ry, fc=color, ec="none", zorder=2))


def load_results():
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    test = pd.read_csv(RESULTS / "test_predictions.csv.gz")
    return metrics, test


# 0 ─ hero image for the README and social previews (2400 × 1256 px) ─────────────────────────
def fig_hero(metrics, test):
    fleet = metrics["fleet"]
    mt = fleet["maintenance"]
    life_pred = mt["Predictive"]["cycles_flown"] / mt["Run to failure"]["cycles_flown"]
    life_fixed = mt["Fixed interval"]["cycles_flown"] / mt["Run to failure"]["cycles_flown"]
    fig = plt.figure(figsize=(12, 6.28))
    fig.text(0.045, 0.885, "PREDICTIVE MAINTENANCE  ·  NASA C-MAPSS TURBOFAN DATA", fontsize=10, color=INK2,
             fontweight="semibold")
    fig.text(0.045, 0.835, "Predicting jet-engine\nfailures before\nthey happen", fontsize=31, fontweight="semibold",
             color=INK, va="top", linespacing=1.12)
    fig.text(0.045, 0.49, f"Remaining-useful-life models trained on {metrics['setup']['train_engines']} engines\n"
             f"({metrics['setup']['train_cycles']:,} flights), turned into maintenance decisions.",
             fontsize=12.5, color=INK2, va="top", linespacing=1.45)
    tiles = [
        (f"{fleet['test']['rmse']:.1f}",
         f"cycles error (RMSE) on\n{metrics['setup']['test_engines']} unseen test engines"),
        (f"{mt['saving_vs_fixed']:.0%}", "lower maintenance cost\nthan the best fixed schedule"),
        (f"{life_pred:.0%}", f"of engine life used, vs {life_fixed:.0%}\nwith a fixed schedule"),
    ]
    for i, (value, label) in enumerate(tiles):
        x = 0.045 + i * 0.158
        fig.text(x, 0.29, value, fontsize=25, fontweight="semibold", color=INK)
        fig.text(x, 0.24, label, fontsize=9.5, color=INK2, va="top", linespacing=1.35)

    d = test[test["subset"] == "FD004"]
    e = d[d["engine_id"] == pick_engine(d)]
    ax = fig.add_axes([0.575, 0.15, 0.39, 0.66])
    ax.fill_between(e["cycle"], e["lo80"], e["hi80"], color=BLUE, alpha=0.12, lw=0)
    ax.plot(e["cycle"], e["rul_capped"], color=INK2)
    ax.plot(e["cycle"], e["pred"], color=BLUE)
    end = e.iloc[-1]
    ax.scatter([end["cycle"]], [end["pred"]], s=60, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=4)
    ax.set_ylim(0, 165)
    ax.set_xlim(0, e["cycle"].max() * 1.02)
    ax.set_xlabel("cycle (flight)")
    ax.set_ylabel("remaining useful life (cycles)")
    ax.set_title(f"FD004 test engine {int(end['unit'])}: 6 flight regimes, 2 fault modes", fontsize=11.5)
    ax.plot([], [], color=INK2, label="true remaining life")
    ax.plot([], [], color=BLUE, label="predicted")
    ax.fill_between([], [], [], color=BLUE, alpha=0.12, lw=0, label="80% interval")
    ax.legend(loc="lower left", fontsize=10, handlelength=1.6)
    save(fig, "hero.png")


# 1 ─ flight regimes hide wear; per-regime normalisation reveals it ─────────────────────────────
def fig_regimes():
    train, _ = load_subset("FD002")
    lives = train.groupby("engine_id")["cycle"].max()
    eid = (lives - lives.median()).abs().idxmin()  # a typical engine: median life
    e = train[train["engine_id"] == eid]
    z = RegimeNormalizer(SENSORS).fit(train).transform(e)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.74, wspace=0.22)
    title(fig, "Flight conditions hide engine wear. Normalizing per flight regime reveals it.",
          f"LPT outlet temperature (sensor T50) of one FD002 engine, every flight until failure at cycle {len(e)}")
    a, b = axes
    a.scatter(e["cycle"], e["s4"], s=14, color=BLUE, edgecolor=SURFACE, linewidth=0.6, zorder=3)
    a.set_title("Raw reading: jumps between 6 flight regimes")
    a.set_xlabel("cycle (flight)")
    a.set_ylabel("T50 (°R)")
    smooth = z["s4"].rolling(15, min_periods=1).mean()
    b.scatter(z["cycle"], z["s4"], s=14, color=BLUE_LIGHT, edgecolor=SURFACE, linewidth=0.6, zorder=2)
    b.plot(z["cycle"], smooth, color=BLUE, zorder=3)
    b.set_title("Normalized per regime: the wear trend appears")
    b.set_xlabel("cycle (flight)")
    b.set_ylabel("standard deviations from regime mean")
    b.annotate("15-flight average", (z["cycle"].iloc[-25], smooth.iloc[-25]), xytext=(-150, 32),
               textcoords="offset points", color=INK2, fontsize=10,
               arrowprops={"arrowstyle": "-", "color": INK2, "lw": 1})
    save(fig, "regimes.png")


# 2 ─ test error of every model on every dataset ───────────────────────────────────────────────
def fig_models(metrics):
    order = list(MODEL_LABELS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True)
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.07, top=0.84, wspace=0.55, hspace=0.35)
    title(fig, "Prediction error on unseen test engines (RMSE in cycles, lower is better)",
          "Blue: the model chosen by cross-validation on training engines only. The test set was never used to choose.")
    xmax = max(metrics["subsets"][s]["models"][m]["test"]["rmse"] for s in SUBSETS for m in order) * 1.18
    for ax, s in zip(axes.ravel(), SUBSETS, strict=True):
        res = metrics["subsets"][s]
        ax.set_xlim(0, xmax)
        ax.set_ylim(len(order) - 0.4, -0.6)
        ax.set_yticks(range(len(order)), [MODEL_LABELS[m] for m in order], fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_title(DATASET_LABELS[s])
        ax.spines["left"].set_visible(False)
        for i, m in enumerate(order):
            v = res["models"][m]["test"]["rmse"]
            hbar(ax, i, v, 0.56, BLUE if m == res["selected"] else NEUTRAL)
            ax.text(v + xmax * 0.015, i, f"{v:.1f}", va="center", fontsize=10,
                    color=INK if m == res["selected"] else INK2,
                    fontweight="semibold" if m == res["selected"] else "normal")
    for ax in axes[1]:
        ax.set_xlabel("test RMSE (cycles)")
    save(fig, "model_comparison.png")


# 3 ─ does more data help? one model per dataset vs one model on all 709 engines ───────────────
def fig_more_data(metrics):
    rows = [(s, m) for s in SUBSETS for m in ("hgb", "cnn")]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.27, right=0.9, bottom=0.12, top=0.8)
    title(fig, "More data: one model per dataset vs one model trained on all 709 engines",
          "Cross-validation error (RMSE, last 150 cycles of held-out engines). Lower is better.")
    for i, (s, m) in enumerate(rows):
        sep = metrics["subsets"][s]["models"][m]["cv"]["rmse"]
        pool = metrics["subsets"][s]["models"][f"pooled_{m}"]["cv"]["rmse"]
        ax.plot([sep, pool], [i, i], color=GRID, lw=3, zorder=1, solid_capstyle="butt")
        ax.scatter([sep], [i], s=70, color=NEUTRAL, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.scatter([pool], [i], s=70, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=4)
        d = pool - sep
        ax.text(1.01, i, f"{d:+.1f}", transform=ax.get_yaxis_transform(), va="center", fontsize=10.5,
                color=INK if d < 0 else INK2, fontweight="semibold" if d < 0 else "normal")
    ax.set_yticks(range(len(rows)), [f"{s}  {MODEL_LABELS[m]}" for s, m in rows])
    ax.set_ylim(len(rows) - 0.5, -0.7)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("cross-validation RMSE (cycles)")
    ax.scatter([], [], s=70, color=NEUTRAL, label="trained on its own dataset")
    ax.scatter([], [], s=70, color=BLUE, label="trained on all 709 engines")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.5)
    ax.text(1.01, -0.95, "change", transform=ax.get_yaxis_transform(), fontsize=10, color=INK2)
    save(fig, "more_data.png")


def pick_engine(df: pd.DataFrame) -> str:
    """Longest-running test engine that ends within 25 cycles of failure (chosen by length, not accuracy)."""
    last = df.groupby("engine_id").agg(n=("cycle", "size"), rul=("rul", "last"))
    near = last[last["rul"] <= 25]
    return (near if len(near) else last).sort_values(["n", "rul"], ascending=[False, True]).index[0]


# 4 ─ predicted remaining life with 80% intervals, one engine per dataset ─────────────────────
def fig_trajectories(test):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.08, top=0.8, wspace=0.12, hspace=0.42)
    title(fig, "Predicted remaining useful life with 80% prediction intervals",
          "One unseen test engine per dataset: the longest-running one that ends within 25 cycles of failure")
    for ax, s in zip(axes.ravel(), SUBSETS, strict=True):
        d = test[test["subset"] == s]
        e = d[d["engine_id"] == pick_engine(d)]
        ax.fill_between(e["cycle"], e["lo80"], e["hi80"], color=BLUE, alpha=0.12, lw=0, label="80% interval")
        ax.plot(e["cycle"], e["rul_capped"], color=INK2, label=f"true RUL (capped at {RUL_CAP})")
        ax.plot(e["cycle"], e["pred"], color=BLUE, label="predicted RUL")
        ax.set_title(f"{s} · engine {int(e['unit'].iloc[0])}")
        ax.set_ylim(0, 160)
        ax.set_xlim(0, e["cycle"].max() + 2)
    for ax in axes[1]:
        ax.set_xlabel("cycle (flight)")
    for ax in axes[:, 0]:
        ax.set_ylabel("remaining useful life (cycles)")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=3, handlelength=1.6)
    save(fig, "rul_trajectories.png")


# 5 ─ predicted vs true RUL at the last cycle, all 707 test engines ──────────────────────────
def fig_scatter(metrics, test):
    last = test.groupby("engine_id").tail(1)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 9.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.07, top=0.85, wspace=0.1, hspace=0.2)
    title(fig, "Predicted vs true remaining life for all 707 test engines",
          "Each dot is one engine at its last recorded cycle. Dashed line: perfect prediction.")
    for ax, s in zip(axes.ravel(), SUBSETS, strict=True):
        d = last[last["subset"] == s]
        sel = metrics["subsets"][s]["selected"]
        r = metrics["subsets"][s]["models"][sel]["test"]["rmse"]
        ax.plot([0, RUL_CAP + 5], [0, RUL_CAP + 5], ls=(0, (6, 4)), lw=1.5, color=INK2, zorder=1)
        ax.scatter(d["rul_capped"], d["pred"], s=18, color=BLUE, edgecolor=SURFACE, linewidth=0.7, zorder=3)
        ax.set_title(f"{s} · {len(d)} engines · RMSE {r:.1f}")
        ax.set_xlim(-3, 133)
        ax.set_ylim(-3, 133)
        ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel("true RUL (cycles, capped at 125)")
    for ax in axes[:, 0]:
        ax.set_ylabel("predicted RUL (cycles)")
    save(fig, "pred_vs_true.png")


# 6 ─ maintenance cost: fixed schedule vs prediction-driven ──────────────────────────────────
def fig_maintenance(metrics):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.78)
    title(fig, "Maintenance cost per 1,000 flights: fixed schedule vs prediction-driven",
          "Failure = 10× a planned overhaul, 10 flights lead time. "
          "Tuned on half of the engines, scored on the other half.")
    ymax = max(metrics["subsets"][s]["maintenance"]["Fixed interval"]["cost_per_1000_cycles"] for s in SUBSETS) * 1.2
    ax.set_xlim(-0.6, len(SUBSETS) - 0.4)
    ax.set_ylim(0, ymax)
    labels = []
    for i, s in enumerate(SUBSETS):
        m = metrics["subsets"][s]["maintenance"]
        for dx, key, color in ((-0.1, "Fixed interval", NEUTRAL), (0.1, "Predictive", BLUE)):
            v = m[key]["cost_per_1000_cycles"]
            vbar(ax, i + dx, v, 0.17, color)
            ax.text(i + dx, v + ymax * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=10.5,
                    color=INK if key == "Predictive" else INK2)
        labels.append(f"{s}\n{m['saving_vs_fixed']:.0%} lower cost")
    ax.set_xticks(range(len(SUBSETS)), labels)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("cost per 1,000 flights")
    ax.bar([0], [0], color=NEUTRAL, label="fixed interval (best possible schedule)")
    ax.bar([0], [0], color=BLUE, label="prediction-driven")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2)
    save(fig, "maintenance_cost.png")


# 7 ─ is the saving robust to the cost assumption? ───────────────────────────────────────────
def fig_sensitivity(metrics):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.13, top=0.78)
    title(fig, "The saving holds across a wide range of failure costs",
          "Saving vs the best fixed schedule: positive for every dataset from 2× to 50×. "
          "On FD001 it shrinks when failures get very expensive.")
    for s, color in zip(SUBSETS, SERIES, strict=True):
        sens = metrics["subsets"][s]["sensitivity"]
        x = [p["failure_cost"] for p in sens]
        y = [100 * p["saving_vs_fixed"] for p in sens]
        ax.plot(x, y, color=color, label=s, zorder=3)
        ax.scatter(x[-1:], y[-1:], s=60, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
    ax.set_xscale("log")
    ticks = [2, 3, 5, 10, 20, 50]
    ax.set_xticks(ticks, [f"{t}×" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, None)
    ax.axvline(10, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(10.4, ax.get_ylim()[1] * 0.06, "base case", color=INK2, fontsize=10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("cost of an in-service failure, relative to a planned overhaul")
    ax.set_ylabel("cost saving vs fixed schedule")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=4)
    save(fig, "cost_sensitivity.png")


def main():
    metrics, test = load_results()
    fig_hero(metrics, test)
    fig_regimes()
    fig_models(metrics)
    fig_more_data(metrics)
    fig_trajectories(test)
    fig_scatter(metrics, test)
    fig_maintenance(metrics)
    fig_sensitivity(metrics)


if __name__ == "__main__":
    main()
