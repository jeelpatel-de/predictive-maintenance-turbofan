import math

import numpy as np

from pdm.conformal import BinnedConformal
from pdm.metrics import coverage, nasa_score, rmse


def test_rmse():
    assert rmse([0, 0], [3, 4]) == math.sqrt(12.5)


def test_nasa_score_punishes_late_predictions_more():
    late = nasa_score([50], [60])   # predicted 10 cycles more life than the engine has
    early = nasa_score([50], [40])  # predicted 10 cycles less
    assert late == math.exp(1) - 1
    assert early == math.exp(10 / 13) - 1
    assert late > early


def test_conformal_coverage_on_heteroscedastic_errors():
    rng = np.random.default_rng(3)
    n = 20000
    pred = rng.uniform(0, 125, n)
    y = pred + rng.normal(0, 2 + 0.15 * pred)  # errors grow with predicted RUL
    cal = BinnedConformal(alpha=0.2).fit(pred[: n // 2], y[: n // 2])
    lo, hi = cal.interval(pred[n // 2:])
    assert abs(coverage(y[n // 2:], lo, hi) - 0.8) < 0.02
    assert cal.q_[0] < cal.q_[-1]  # narrower intervals close to failure
