import numpy as np
import pandas as pd

from pdm.data import SENSORS
from pdm.features import SLOPE_WIN, add_features, feature_columns


def test_feature_count():
    assert len(feature_columns(SENSORS)) == 1 + 5 * len(SENSORS)


def test_no_look_ahead(fleet):
    """Features at cycle t must not change when the future (cycles > t) is removed."""
    full = add_features(fleet, SENSORS)
    cut = fleet[fleet["cycle"] <= 40]
    part = add_features(cut, SENSORS)
    cols = feature_columns(SENSORS)
    merged = full.merge(part, on=["engine_id", "cycle"], suffixes=("_full", "_part"))
    for c in cols:
        if c == "cycle":
            continue
        np.testing.assert_allclose(merged[f"{c}_full"], merged[f"{c}_part"], atol=1e-9, err_msg=c)


def test_slope_matches_least_squares():
    cycles = np.arange(1, 51)
    df = pd.DataFrame({"engine_id": "FD001-001", "cycle": cycles, "s2": 3.0 * cycles + np.sin(cycles)})
    for s in SENSORS[1:]:
        df[s] = 0.0
    out = add_features(df, SENSORS)
    for t in (10, 30, 50):
        seg = df[(df["cycle"] > t - SLOPE_WIN) & (df["cycle"] <= t)]
        expected = np.polyfit(seg["cycle"], seg["s2"], 1)[0]
        assert abs(out.loc[out["cycle"] == t, "s2_slope"].item() - expected) < 1e-9


def test_engines_do_not_mix(fleet):
    """The first cycle of every engine has no history, so its rolling std must be 0."""
    out = add_features(fleet, SENSORS)
    first = out[out["cycle"] == 1]
    assert (first[[f"{s}_std" for s in SENSORS]].to_numpy() == 0).all()
    assert (first[[f"{s}_slope" for s in SENSORS]].to_numpy() == 0).all()
