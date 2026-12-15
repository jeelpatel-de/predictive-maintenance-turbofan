"""Turn noisy per-cycle sensor readings into features that describe each engine's recent history.

For every sensor:
  - value     the current (normalized) reading
  - mean      rolling mean over the last 10 cycles (smoothed level)
  - std       rolling standard deviation over the last 10 cycles (instability)
  - slope     least-squares slope over the last 20 cycles (how fast it is drifting)
  - ewm       exponentially weighted mean, span 30 cycles (long-term trend)
Every window looks only backwards in time, so a feature never uses future data.
"""
import pandas as pd

MEAN_WIN = 10
SLOPE_WIN = 20
EWM_SPAN = 30


def _rolling_slope(df: pd.DataFrame, s: str, window: int) -> pd.Series:
    """Vectorized rolling least-squares slope of sensor `s` against cycle number (per engine)."""
    t = df["cycle"].astype(float)
    y = df[s].astype(float)
    tmp = pd.DataFrame({"eid": df["engine_id"], "t": t, "y": y, "ty": t * y, "tt": t * t})
    gs = tmp.groupby("eid", sort=False)
    sums = gs[["t", "y", "ty", "tt"]].rolling(window, min_periods=1).sum()
    sums = sums.reset_index(level=0, drop=True).sort_index()
    n = gs["y"].rolling(window, min_periods=1).count().reset_index(level=0, drop=True).sort_index()
    den = n * sums["tt"] - sums["t"] ** 2
    slope = (n * sums["ty"] - sums["t"] * sums["y"]) / den.where(den > 0)
    return slope.where(n >= 3, 0.0).fillna(0.0)


def add_features(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    g = df.groupby("engine_id", sort=False)
    new = {}
    for s in sensors:
        new[f"{s}_mean"] = g[s].rolling(MEAN_WIN, min_periods=1).mean().reset_index(level=0, drop=True)
        new[f"{s}_std"] = (g[s].rolling(MEAN_WIN, min_periods=2).std()
                           .reset_index(level=0, drop=True).fillna(0.0))
        new[f"{s}_slope"] = _rolling_slope(df, s, SLOPE_WIN)
        new[f"{s}_ewm"] = g[s].transform(lambda v: v.ewm(span=EWM_SPAN, adjust=False).mean())
    feats = pd.DataFrame(new).sort_index()
    return pd.concat([df, feats], axis=1)


def feature_columns(sensors: list[str]) -> list[str]:
    cols = ["cycle"]
    for s in sensors:
        cols += [s, f"{s}_mean", f"{s}_std", f"{s}_slope", f"{s}_ewm"]
    return cols

