"""Flight regimes and per-regime sensor normalization.

FD002 and FD004 mix six flight regimes (altitude, Mach number, throttle). A sensor reading
jumps by far more between regimes than it drifts from wear, which hides the degradation
signal. Standardizing every sensor *within its regime* removes the regime effect, much like
non-dimensionalizing a measurement before comparing test points.
"""
import numpy as np
import pandas as pd

# The six C-MAPSS operating points: altitude (kft), Mach number, throttle resolver angle (deg).
REGIMES = np.array([
    [0.0, 0.00, 100.0],
    [10.0, 0.25, 100.0],
    [20.0, 0.70, 100.0],
    [25.0, 0.62, 60.0],
    [35.0, 0.84, 100.0],
    [42.0, 0.84, 100.0],
])
_SCALE = np.array([42.0, 0.84, 40.0])


def assign_regime(df: pd.DataFrame) -> np.ndarray:
    """Index (0-5) of the nearest operating point for every row."""
    ops = df[["op1", "op2", "op3"]].to_numpy(dtype=float) / _SCALE
    d = ((ops[:, None, :] - (REGIMES / _SCALE)[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


class RegimeNormalizer:
    """Z-score each sensor using the mean and std of its own flight regime (fit on training data only)."""

    def __init__(self, sensors: list[str], per_regime: bool = True):
        self.sensors = list(sensors)
        self.per_regime = per_regime

    def fit(self, df: pd.DataFrame) -> "RegimeNormalizer":
        x = df[self.sensors].astype(float)
        self.global_mean_ = x.mean()
        self.global_std_ = x.std().clip(lower=1e-6)
        self.stats_ = {}
        if self.per_regime:
            regime = assign_regime(df)
            for r in np.unique(regime):
                xr = x[regime == r]
                self.stats_[int(r)] = (xr.mean(), xr.std().clip(lower=1e-6))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["regime"] = assign_regime(df)
        x = out[self.sensors].astype(float)
        z = (x - self.global_mean_) / self.global_std_
        if self.per_regime:
            for r, (m, s) in self.stats_.items():
                mask = (out["regime"] == r).to_numpy()
                z.loc[mask] = (x.loc[mask] - m) / s
        out[self.sensors] = z
        return out
