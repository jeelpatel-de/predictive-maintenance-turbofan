import numpy as np
import pytest

from pdm.data import DATA_DIR, SENSORS, load_subset
from pdm.windows import make_windows


def test_windows_shape_padding_and_alignment(fleet):
    w = make_windows(fleet, SENSORS, window=30)
    assert w.shape == (len(fleet), len(SENSORS), 30)
    first = fleet.iloc[0][SENSORS].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(w[0], np.repeat(first[:, None], 30, axis=1))  # left padding
    np.testing.assert_allclose(w[:, :, -1], fleet[SENSORS].to_numpy(dtype=np.float32))  # newest reading last


@pytest.mark.skipif(not any(DATA_DIR.glob("train_FD001.txt*")), reason="NASA data not present")
def test_fd001_shapes_and_targets():
    train, test = load_subset("FD001")
    assert train["engine_id"].nunique() == 100 and test["engine_id"].nunique() == 100
    assert len(train) == 20631
    assert (train.groupby("engine_id")["rul"].min() == 0).all()  # every training engine runs to failure
    assert train["rul_capped"].max() == 125
    assert (test.groupby("engine_id")["rul"].min() > 0).all()  # test engines stop before failure


def test_cnn_learns_a_simple_trend(fleet):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from pdm.models import CNNRegressor

    z = fleet.copy()
    z[SENSORS] = (z[SENSORS] - z[SENSORS].mean()) / z[SENSORS].std()
    X = make_windows(z, SENSORS, window=30)
    y = fleet["rul_capped"].to_numpy(dtype=float)
    m = CNNRegressor(epochs=30, batch_size=64, val_fraction=0.25).fit(X, y, fleet["engine_id"].to_numpy())
    err = np.sqrt(np.mean((m.predict(X) - y) ** 2))
    assert err < np.std(y)  # beats predicting the mean
