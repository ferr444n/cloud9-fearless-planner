"""Walk-forward evaluation: train on everything before a month, test on that month.

Random splits would leak the future meta into training and flatter the model. Walk-forward
mirrors how the tool is used: trained on past games, predicting the next ones.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

EPS = 1e-9


@dataclass(frozen=True)
class Metrics:
    games: int
    log_loss: float
    brier: float
    accuracy: float
    calibration_error: float  # expected calibration error over 10 equal-width bins

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        return {f"{prefix}{k}": float(v) for k, v in self.__dict__.items()}


def metrics(y: np.ndarray, p: np.ndarray) -> Metrics:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(
        abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean()
        for b in range(10)
        if (bins == b).any()
    )
    return Metrics(
        games=len(y),
        log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        brier=float(np.mean((p - y) ** 2)),
        accuracy=float(np.mean((p > 0.5) == (y == 1))),
        calibration_error=float(ece),
    )


def walk_forward_folds(
    df: pd.DataFrame, min_train_games: int
) -> Iterator[tuple[str, pd.Index, pd.Index]]:
    """Yield (month, train_index, test_index): train on all earlier months."""
    for month in sorted(df["month"].unique()):
        train = df.index[df["month"] < month]
        test = df.index[df["month"] == month]
        if len(train) >= min_train_games and len(test):
            yield month, train, test


# A model is a function: (train frame, test frame) -> P(blue wins) for each test row.
Model = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def walk_forward_predict(df: pd.DataFrame, model: Model, min_train_games: int = 300) -> pd.Series:
    """Out-of-sample prediction for every game in a test month (NaN for the warm-up period)."""
    out = pd.Series(np.nan, index=df.index)
    for _, train, test in walk_forward_folds(df, min_train_games):
        out.loc[test] = model(df.loc[train], df.loc[test])
    return out
