"""Turn RUL predictions into maintenance decisions and compare what they cost.

Three strategies are simulated on engines that really ran to failure:

1. Run to failure  every engine runs until it breaks (always an unplanned failure).
2. Fixed interval  every engine is overhauled at the same age T (the classic schedule).
3. Predictive      overhaul when the predicted RUL first drops to a threshold h; the work
                   happens `lead_time` cycles later. If the engine fails first, it is a failure.

Cost is measured per 1000 cycles flown (total cost / cycles flown). Servicing early is cheap
per event but throws away useful life, which shows up as fewer cycles flown.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Costs:
    planned: float = 1.0   # one planned overhaul (normalised to 1)
    failure: float = 10.0  # one in-service failure: repair, downtime, secondary damage
    lead_time: int = 10    # cycles between the decision and the overhaul


def _result(name: str, failures: int, planned: int, cycles: float, costs: Costs, **extra) -> dict:
    total = failures * costs.failure + planned * costs.planned
    return {"strategy": name, "failures": int(failures), "planned": int(planned),
            "cycles_flown": float(cycles), "total_cost": float(total),
            "cost_per_1000_cycles": float(1000.0 * total / cycles), **extra}


def run_to_failure(lives, costs: Costs) -> dict:
    lives = np.asarray(lives)
    return _result("Run to failure", len(lives), 0, lives.sum(), costs)


def fixed_interval(lives, interval: int, costs: Costs) -> dict:
    lives = np.asarray(lives)
    fail = lives <= interval
    cycles = np.where(fail, lives, interval).sum()
    return _result("Fixed interval", fail.sum(), (~fail).sum(), cycles, costs, interval=int(interval))


def tune_fixed_interval(lives, costs: Costs) -> int:
    lives = np.asarray(lives)
    candidates = range(20, int(lives.max()) + 1)
    return min(candidates, key=lambda T: fixed_interval(lives, T, costs)["cost_per_1000_cycles"])


def _engines(traj: pd.DataFrame, signal: str) -> list:
    """Per engine: cycles, running minimum of the signal, and total life."""
    out = []
    for _, e in traj.groupby("engine_id", sort=False):
        out.append((e["cycle"].to_numpy(), np.minimum.accumulate(e[signal].to_numpy(dtype=float)),
                    int(e["life"].iloc[0])))
    return out


def _simulate(engines: list, threshold: float, costs: Costs) -> dict:
    failures = planned = 0
    cycles, unused = 0.0, []
    for cyc, runmin, life in engines:
        i = np.searchsorted(-runmin, -threshold, side="left")  # first cycle with prediction <= threshold
        if i < len(cyc) and cyc[i] + costs.lead_time < life:
            at = int(cyc[i] + costs.lead_time)
            planned += 1
            cycles += at
            unused.append(life - at)
        else:
            failures += 1
            cycles += life
    return _result("Predictive", failures, planned, cycles, costs, threshold=float(threshold),
                   mean_unused_life=float(np.mean(unused)) if unused else 0.0)


def predictive(traj: pd.DataFrame, threshold: float, costs: Costs, signal: str = "pred") -> dict:
    """traj: one row per engine and cycle (sorted by cycle) with columns engine_id, cycle, life and `signal`."""
    return _simulate(_engines(traj, signal), threshold, costs)


def tune_threshold(traj: pd.DataFrame, costs: Costs, signal: str = "pred") -> float:
    engines = _engines(traj, signal)
    return min(range(1, 101), key=lambda h: _simulate(engines, h, costs)["cost_per_1000_cycles"])


def compare(traj: pd.DataFrame, costs: Costs, signal: str = "pred", seed: int = 0) -> dict:
    """Tune each strategy on half of the engines and evaluate it on the other half, then swap.

    No strategy is ever judged on the engines it was tuned on.
    """
    lives = traj.groupby("engine_id")["life"].first()
    perm = np.random.default_rng(seed).permutation(lives.index.to_numpy())
    halves = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
    parts = {"Run to failure": [], "Fixed interval": [], "Predictive": []}
    tuned = {"interval": [], "threshold": []}
    for tune_ids, eval_ids in [(halves[0], halves[1]), (halves[1], halves[0])]:
        T = tune_fixed_interval(lives.loc[tune_ids].to_numpy(), costs)
        h = tune_threshold(traj[traj["engine_id"].isin(tune_ids)], costs, signal)
        tuned["interval"].append(int(T))
        tuned["threshold"].append(float(h))
        parts["Run to failure"].append(run_to_failure(lives.loc[eval_ids].to_numpy(), costs))
        parts["Fixed interval"].append(fixed_interval(lives.loc[eval_ids].to_numpy(), T, costs))
        parts["Predictive"].append(predictive(traj[traj["engine_id"].isin(eval_ids)], h, costs, signal))
    out = {}
    for name, ps in parts.items():
        cycles = sum(p["cycles_flown"] for p in ps)
        total = sum(p["total_cost"] for p in ps)
        out[name] = {"failures": sum(p["failures"] for p in ps), "planned": sum(p["planned"] for p in ps),
                     "cycles_flown": cycles, "life_used": cycles / lives.sum(), "total_cost": total,
                     "cost_per_1000_cycles": 1000.0 * total / cycles}
    pred = out["Predictive"]["cost_per_1000_cycles"]
    out["tuned"] = tuned
    out["engines"] = int(len(lives))
    out["saving_vs_fixed"] = 1 - pred / out["Fixed interval"]["cost_per_1000_cycles"]
    out["saving_vs_run_to_failure"] = 1 - pred / out["Run to failure"]["cost_per_1000_cycles"]
    return out
