"""The three model families compared in this project.

- Ridge regression on the engineered features (linear baseline)
- Histogram gradient boosting on the engineered features (strong tabular model)
- A 1D convolutional network that reads the raw (normalized) sensor history directly

PyTorch is imported only inside the CNN, so the rest of the package (and the tests) run without it.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import RUL_CAP

TABULAR_MODELS = ("ridge", "hgb")


def make_tabular(name: str, seed: int = 0):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "hgb":
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, random_state=seed,
        )
    raise ValueError(f"unknown model {name!r}")


def clip_rul(pred) -> np.ndarray:
    return np.clip(np.asarray(pred, dtype=float), 0.0, RUL_CAP)


def _build_cnn(n_channels: int, window: int, head: str = "flatten", dropout: float = 0.3):
    import torch.nn as nn

    convs = [
        nn.Conv1d(n_channels, 32, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
    ]
    if head == "gap":  # global average pooling: far fewer weights, less overfitting
        return nn.Sequential(*convs, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
                             nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    return nn.Sequential(*convs, nn.Flatten(), nn.Dropout(dropout),
                         nn.Linear(64 * window, 64), nn.ReLU(), nn.Linear(64, 1))


class CNNRegressor:
    """1D CNN on windows of shape (channels, window). Trained with MSE on RUL / RUL_CAP.

    10% of the training engines are held out to pick the best epoch (early stopping),
    so the test set is never used for any training decision.
    """

    def __init__(self, epochs: int = 20, batch_size: int = 512, lr: float = 2e-3,
                 weight_decay: float = 1e-4, val_fraction: float = 0.1, seed: int = 0,
                 head: str = "flatten", dropout: float = 0.3):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.seed = seed
        self.head = head
        self.dropout = dropout

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> "CNNRegressor":
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        engines = np.unique(groups)
        val_engines = rng.choice(engines, size=max(1, int(len(engines) * self.val_fraction)), replace=False)
        is_val = np.isin(groups, val_engines)
        Xt = torch.from_numpy(X[~is_val])
        yt = torch.from_numpy((y[~is_val] / RUL_CAP).astype(np.float32))[:, None]
        Xv = torch.from_numpy(X[is_val])
        yv = y[is_val]

        self.net_ = _build_cnn(X.shape[1], X.shape[2], self.head, self.dropout)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = int(np.ceil(len(Xt) / self.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, epochs=self.epochs, steps_per_epoch=steps)
        loss_fn = torch.nn.MSELoss()
        best, best_state, self.history_ = np.inf, None, []
        gen = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net_.train()
            order = torch.randperm(len(Xt), generator=gen)
            for i in range(steps):
                idx = order[i * self.batch_size:(i + 1) * self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net_(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                sched.step()
            val_rmse = float(np.sqrt(np.mean((self._predict_tensor(Xv) - yv) ** 2)))
            self.history_.append(val_rmse)
            if val_rmse < best:
                best = val_rmse
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
        self.net_.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin(self.history_)) + 1
        return self

    def _predict_tensor(self, X) -> np.ndarray:
        import torch

        self.net_.eval()
        X = torch.as_tensor(X)
        with torch.no_grad():
            out = [self.net_(X[i:i + 4096]).numpy().ravel() for i in range(0, len(X), 4096)]
        return clip_rul(np.concatenate(out) * RUL_CAP)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._predict_tensor(X)
