"""Train one model end to end (normalize -> features or windows -> fit) and predict.

Everything that learns from data (normalization statistics, model weights) is fitted inside
`RULModel.fit`, so cross-validation refits all of it for every fold and nothing leaks from the
engines being scored.
"""
import numpy as np
import pandas as pd

from .conditions import RegimeNormalizer
from .data import SENSORS
from .features import add_features, feature_columns
from .models import CNNRegressor, clip_rul, make_tabular
from .windows import make_windows

MODEL_KINDS = ("ridge", "hgb", "cnn")
CNN_CHANNELS = SENSORS  # adding engine age as an extra channel was tried and did not help in CV
DECISION_ZONE = 150  # cross-validation is scored on the last 150 cycles of each engine


def _check_sorted(df: pd.DataFrame) -> None:
    key = df["engine_id"].astype(str) + "|" + df["cycle"].astype(str).str.zfill(4)
    if not key.is_monotonic_increasing:
        raise ValueError("rows must be sorted by engine_id and cycle")


class RULModel:
    def __init__(self, kind: str, per_regime: bool = True, seed: int = 0, **cnn_kwargs):
        if kind not in MODEL_KINDS:
            raise ValueError(f"unknown model {kind!r}, expected one of {MODEL_KINDS}")
        self.kind = kind
        self.per_regime = per_regime
        self.seed = seed
        self.cnn_kwargs = cnn_kwargs

    def _inputs(self, df: pd.DataFrame):
        _check_sorted(df)
        z = self.norm_.transform(df)
        if self.kind == "cnn":
            return make_windows(z, CNN_CHANNELS)
        return add_features(z, SENSORS)[feature_columns(SENSORS)]

    def fit(self, train: pd.DataFrame) -> "RULModel":
        self.norm_ = RegimeNormalizer(SENSORS, per_regime=self.per_regime).fit(train)
        X = self._inputs(train)
        y = train["rul_capped"].to_numpy(dtype=float)
        if self.kind == "cnn":
            self.model_ = CNNRegressor(seed=self.seed, **self.cnn_kwargs).fit(X, y, train["engine_id"].to_numpy())
        else:
            self.model_ = make_tabular(self.kind, seed=self.seed).fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return clip_rul(self.model_.predict(self._inputs(df)))


def assign_folds(engines: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> dict:
    """engine_id -> fold number. Engines are shuffled within each subset, so every fold
    holds about the same share of each dataset (stratified by subset, grouped by engine)."""
    rng = np.random.default_rng(seed)
    folds = {}
    for _, ids in engines.groupby("subset")["engine_id"]:
        ids = rng.permutation(np.unique(ids.to_numpy()))
        folds.update({e: i % n_splits for i, e in enumerate(ids)})
    return folds


def cross_val_predict(train: pd.DataFrame, kind: str, folds: dict, **model_kwargs) -> np.ndarray:
    """Out-of-fold prediction for every row: each engine is predicted by a model that never saw it."""
    fold = train["engine_id"].map(folds).to_numpy()
    oof = np.full(len(train), np.nan)
    for k in np.unique(fold):
        m = RULModel(kind, **model_kwargs).fit(train[fold != k])
        oof[fold == k] = m.predict(train[fold == k])
    return oof


def decision_zone(df: pd.DataFrame) -> np.ndarray:
    """Mask of the rows within the last DECISION_ZONE cycles of a run-to-failure engine."""
    return (df["rul"] < DECISION_ZONE).to_numpy()
