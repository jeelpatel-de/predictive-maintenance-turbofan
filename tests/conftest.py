import numpy as np
import pandas as pd
import pytest

from pdm.data import SENSORS


@pytest.fixture
def fleet() -> pd.DataFrame:
    """Small synthetic run-to-failure fleet: sensors drift upwards as the engine wears out."""
    rng = np.random.default_rng(0)
    rows = []
    for unit, life in enumerate([60, 80, 100, 120], start=1):
        for cycle in range(1, life + 1):
            wear = cycle / life
            row = {"subset": "FD001", "engine_id": f"FD001-{unit:03d}", "unit": unit, "cycle": cycle,
                   "op1": 0.0, "op2": 0.0, "op3": 100.0, "rul": life - cycle}
            for i, s in enumerate(SENSORS):
                row[s] = 100 + i + 5 * wear ** 2 + rng.normal(0, 0.1)
            rows.append(row)
    df = pd.DataFrame(rows)
    df["rul_capped"] = df["rul"].clip(upper=125)
    return df
