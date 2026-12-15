"""Prediction intervals with (binned) split-conformal calibration.

Errors are small near failure and large early in life, so one interval width for all
predictions would be either too wide or too narrow. Residuals from engines the model did
not train on are grouped by the size of the prediction, and each group gets its own width.
"""
import numpy as np

BIN_EDGES = (0.0, 25.0, 50.0, 75.0, 100.0, np.inf)


class BinnedConformal:
    def __init__(self, alpha: float = 0.2, bin_edges=BIN_EDGES):
        self.alpha = alpha
        self.bin_edges = np.asarray(bin_edges, dtype=float)

    def _bin(self, y_pred) -> np.ndarray:
        return np.clip(np.digitize(np.asarray(y_pred, dtype=float), self.bin_edges[1:-1]), 0,
                       len(self.bin_edges) - 2)

    def fit(self, y_pred, y_true) -> "BinnedConformal":
        y_pred, y_true = np.asarray(y_pred, dtype=float), np.asarray(y_true, dtype=float)
        resid = np.abs(y_true - y_pred)
        b = self._bin(y_pred)
        self.q_ = np.zeros(len(self.bin_edges) - 1)
        overall = np.quantile(resid, 1 - self.alpha)
        for k in range(len(self.q_)):
            r = resid[b == k]
            if len(r) < 30:
                self.q_[k] = overall
                continue
            level = min(1.0, np.ceil((len(r) + 1) * (1 - self.alpha)) / len(r))
            self.q_[k] = np.quantile(r, level)
        return self

    def interval(self, y_pred) -> tuple[np.ndarray, np.ndarray]:
        y_pred = np.asarray(y_pred, dtype=float)
        q = self.q_[self._bin(y_pred)]
        return np.clip(y_pred - q, 0, None), y_pred + q
