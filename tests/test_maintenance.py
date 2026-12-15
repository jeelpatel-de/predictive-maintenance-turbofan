import numpy as np
import pandas as pd
import pytest

from pdm.maintenance import Costs, compare, fixed_interval, predictive, run_to_failure


def trajectories(lives, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for i, life in enumerate(lives):
        cycle = np.arange(1, life + 1)
        parts.append(pd.DataFrame({"engine_id": f"E{i:03d}", "cycle": cycle, "life": life,
                                   "pred": life - cycle + rng.normal(0, noise, life)}))
    return pd.concat(parts, ignore_index=True)


def test_run_to_failure_cost():
    r = run_to_failure([100, 200], Costs(failure=10))
    assert r["failures"] == 2
    assert r["cost_per_1000_cycles"] == pytest.approx(1000 * 20 / 300)


def test_fixed_interval_counts_failures_before_the_interval():
    r = fixed_interval([100, 150, 200], interval=150, costs=Costs())
    assert (r["failures"], r["planned"]) == (2, 1)
    assert r["cycles_flown"] == 100 + 150 + 150


def test_perfect_predictions_avoid_every_failure():
    traj = trajectories([120, 150, 200])
    r = predictive(traj, threshold=15, costs=Costs(lead_time=10))
    assert r["failures"] == 0
    assert r["mean_unused_life"] == pytest.approx(5)  # acts at RUL 15, overhaul 10 cycles later


def test_threshold_shorter_than_lead_time_means_failures():
    traj = trajectories([120, 150, 200])
    assert predictive(traj, threshold=5, costs=Costs(lead_time=10))["failures"] == 3


def test_good_predictions_beat_a_fixed_schedule():
    lives = np.random.default_rng(4).integers(130, 360, 80)
    out = compare(trajectories(lives, noise=3.0), Costs())
    assert out["saving_vs_fixed"] > 0.2
    assert out["Predictive"]["failures"] <= out["Fixed interval"]["failures"]
