import numpy as np
import pandas as pd

from pdm.conditions import REGIMES, RegimeNormalizer, assign_regime


def test_assign_regime_exact_and_noisy():
    rng = np.random.default_rng(1)
    ops = np.repeat(REGIMES, 20, axis=0)
    noisy = ops + rng.normal(0, [0.005, 0.0005, 0.0], size=ops.shape)
    df = pd.DataFrame(noisy, columns=["op1", "op2", "op3"])
    np.testing.assert_array_equal(assign_regime(df), np.repeat(np.arange(6), 20))


def test_per_regime_normalization_removes_regime_offsets():
    rng = np.random.default_rng(2)
    regime = rng.integers(0, 6, 3000)
    df = pd.DataFrame(REGIMES[regime], columns=["op1", "op2", "op3"])
    df["s2"] = 500 + 40 * regime + rng.normal(0, 1, len(df))  # regime shifts the level by up to 200
    z = RegimeNormalizer(["s2"]).fit(df).transform(df)
    stats = z.groupby("regime")["s2"].agg(["mean", "std"])
    np.testing.assert_allclose(stats["mean"], 0, atol=1e-9)
    np.testing.assert_allclose(stats["std"], 1, atol=1e-9)
    glob = RegimeNormalizer(["s2"], per_regime=False).fit(df).transform(df)
    assert glob.groupby("regime")["s2"].mean().abs().max() > 1  # global scaling leaves the offsets in


def test_unseen_regime_falls_back_to_global_stats():
    df = pd.DataFrame(REGIMES[[0, 0, 0, 1, 1, 1]], columns=["op1", "op2", "op3"])
    df["s2"] = [1.0, 2.0, 3.0, 11.0, 12.0, 13.0]
    norm = RegimeNormalizer(["s2"]).fit(df)
    new = pd.DataFrame(REGIMES[[5]], columns=["op1", "op2", "op3"]).assign(s2=7.0)
    out = norm.transform(new)
    assert out["regime"].item() == 5
    assert np.isfinite(out["s2"].item())
