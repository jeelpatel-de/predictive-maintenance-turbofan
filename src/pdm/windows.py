"""Sliding windows of sensor history for the convolutional network.

Each sample is the last WINDOW cycles of the normalized sensors, shape (channels, WINDOW).
Early in life an engine has fewer than WINDOW cycles, so its first reading is repeated
(left padding). Every cycle therefore gets a prediction, which the maintenance study needs.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOW = 30


def make_windows(df: pd.DataFrame, sensors: list[str], window: int = WINDOW) -> np.ndarray:
    """Return float32 array (n_rows, n_sensors, window), aligned with df sorted by engine and cycle."""
    df = df.sort_values(["engine_id", "cycle"])
    out = []
    for _, e in df.groupby("engine_id", sort=True):
        x = e[sensors].to_numpy(dtype=np.float32)
        padded = np.vstack([np.repeat(x[:1], window - 1, axis=0), x])
        out.append(sliding_window_view(padded, window, axis=0))  # (T, C, window)
    return np.ascontiguousarray(np.concatenate(out, axis=0))
