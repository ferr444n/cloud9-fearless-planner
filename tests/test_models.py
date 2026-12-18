import warnings

import numpy as np
import pandas as pd
import pytest

from fearless.models.dataset import ALL_FEATURES, CHAMPION_PREFIX, LABEL
from fearless.models.evaluate import metrics, walk_forward_folds, walk_forward_predict
from fearless.models.win import calibration_table, evaluate_all, features_for

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


def synthetic(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """Games where the winner depends on Elo only, spread over 12 months."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(size=n) for f in ALL_FEATURES})
    df["elo_diff"] = rng.normal(0, 150, size=n)
    df["game_number"] = rng.integers(1, 4, size=n)
    df["first_pick_is_blue"] = rng.integers(0, 2, size=n)
    p = 1 / (1 + 10 ** (-df["elo_diff"] / 400))
    df[LABEL] = (rng.random(n) < p).astype(int)
    df["month"] = [f"2026-{1 + i * 12 // n:02d}" for i in range(n)]
    df["min_games_before"] = 20
    df[CHAMPION_PREFIX + "Azir"] = rng.choice([-1, 0, 1], size=n)
    return df


def test_metrics_perfect_and_coin_flip():
    y = np.array([1, 0, 1, 0])
    perfect = metrics(y, np.array([1.0, 0.0, 1.0, 0.0]))
    assert perfect.accuracy == 1.0
    assert perfect.brier == pytest.approx(0.0, abs=1e-12)  # probabilities are clipped from 0/1
    assert perfect.log_loss < 1e-6
    coin = metrics(y, np.full(4, 0.5))
    assert coin.log_loss == pytest.approx(np.log(2))
    assert coin.brier == pytest.approx(0.25)
    assert coin.calibration_error == pytest.approx(0.0)


def test_walk_forward_never_trains_on_the_test_month_or_later():
    df = synthetic()
    folds = list(walk_forward_folds(df, min_train_games=100))
    assert folds, "expected at least one fold"
    for month, train, test in folds:
        assert (df.loc[train, "month"] < month).all()
        assert (df.loc[test, "month"] == month).all()


def test_walk_forward_leaves_warm_up_unpredicted():
    df = synthetic()
    preds = walk_forward_predict(df, lambda tr, te: np.full(len(te), 0.5), min_train_games=300)
    assert preds[df["month"] == "2026-01"].isna().all()
    assert preds[df["month"] == "2026-12"].notna().all()


def test_models_learn_elo_signal_and_share_the_same_test_games():
    df = synthetic()
    models = ("elo_raw", "elo_logistic", "logistic")
    results = {r.name: r for r in evaluate_all(df, min_train_games=300, models=models)}
    games = {r.metrics.games for r in results.values()}
    assert len(games) == 1  # every model scored on the same games
    for r in results.values():
        assert r.metrics.log_loss < np.log(2)  # better than a coin flip
        assert r.metrics.accuracy > 0.55


def test_champion_model_adds_champion_columns():
    df = synthetic()
    assert features_for("logistic", df) == ALL_FEATURES
    assert features_for("champions", df) == [*ALL_FEATURES, CHAMPION_PREFIX + "Azir"]


def test_calibration_table_bins():
    rng = np.random.default_rng(1)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(int)
    table = calibration_table(y, p, bins=5)
    assert len(table) == 5
    assert table["games"].sum() == 500
    assert (abs(table["predicted"] - table["actual"]) < 0.15).all()
