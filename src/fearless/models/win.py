"""Win model: P(blue side wins | teams, draft, series context).

Candidates, simplest first; each is evaluated walk-forward on the same games:
- `elo_raw`: the Elo formula as-is (no training) - the baseline from the feature pipeline
- `elo_logistic`: logistic regression on the Elo difference (learns the blue-side edge)
- `logistic`: logistic regression on Elo + draft + context features
- `champions`: the same plus one column per champion (+1 blue pick, -1 red pick)
- `boosted`: gradient-boosted trees on Elo + draft + context features

Regularization strength is chosen by time-ordered cross-validation *inside* each training window,
so the test month is never used to tune anything.

A model is only promoted (saved for the planner) if it beats the better Elo model on log loss.
Trained models are derived from licensed data: they stay under `data/` (git-ignored) and are
used only inside this project during the hackathon.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from fearless.models.dataset import ALL_FEATURES, ELO_FEATURES, LABEL, champion_columns
from fearless.models.evaluate import Metrics, metrics, walk_forward_predict

MIN_PRIOR_GAMES = 10  # evaluate only games where both teams have history (as the Elo baseline)


def make_estimator(name: str) -> Pipeline | None:
    if name == "elo_raw":
        return None
    if name == "elo_logistic":
        return make_pipeline(StandardScaler(), LogisticRegression())
    if name in ("logistic", "champions"):
        return make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(
                alphas=np.logspace(-1, 4, 11), cv=TimeSeriesSplit(4),
                scoring="neg_log_loss", max_iter=5000,
            ),
        )  # fmt: skip
    if name == "boosted":
        return make_pipeline(
            HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.03, max_iter=200, l2_regularization=1.0,
                min_samples_leaf=40, random_state=0,
            )
        )  # fmt: skip
    raise ValueError(f"unknown model {name!r}")


FEATURES_BY_MODEL = {
    "elo_raw": ELO_FEATURES,
    "elo_logistic": ELO_FEATURES,
    "logistic": ALL_FEATURES,
    "champions": ALL_FEATURES,  # + champion columns, added from the data
    "boosted": ALL_FEATURES,
}
MODELS = tuple(FEATURES_BY_MODEL)
ELO_MODELS = ("elo_raw", "elo_logistic")


def features_for(name: str, df: pd.DataFrame) -> list[str]:
    extra = champion_columns(df) if name == "champions" else []
    return FEATURES_BY_MODEL[name] + extra


def predict_fn(name: str):
    def run(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        features = features_for(name, train)
        if name == "elo_raw":
            return 1.0 / (1.0 + 10 ** (-test["elo_diff"].to_numpy() / 400.0))
        est = make_estimator(name)
        est.fit(train[features], train[LABEL])
        return est.predict_proba(test[features])[:, 1]

    return run


@dataclass
class Result:
    name: str
    metrics: Metrics
    predictions: pd.Series = field(repr=False)


def evaluate_all(
    df: pd.DataFrame, min_train_games: int = 300, models: tuple[str, ...] = MODELS
) -> list[Result]:
    preds = {name: walk_forward_predict(df, predict_fn(name), min_train_games) for name in models}
    # Same games for every model: predicted by all, both teams with enough history
    mask = pd.concat(preds.values(), axis=1).notna().all(axis=1)
    mask &= df["min_games_before"] >= MIN_PRIOR_GAMES
    y = df.loc[mask, LABEL].to_numpy()
    return [Result(n, metrics(y, p[mask].to_numpy()), p[mask]) for n, p in preds.items()]


def fit_final(name: str, df: pd.DataFrame) -> Pipeline:
    est = make_estimator(name)
    est.fit(df[features_for(name, df)], df[LABEL])
    return est


def logistic_coefficients(est: Pipeline, features: list[str]) -> dict[str, float]:
    """Standardized coefficients: effect of one standard deviation of each feature (log-odds)."""
    model = est[-1]
    return dict(zip(features, model.coef_[0].round(4).tolist(), strict=True))


def draft_scorer_export(
    est: Pipeline, features: list[str], df: pd.DataFrame, result: Result, baseline: Result
) -> dict:
    """Weights of a fitted logistic pipeline in raw feature units, for the planner's scorer.

    The model was fit on standardized features (x - mean) / scale, so the effect of one raw unit
    of a feature is coef / scale. The standardized intercept is the log-odds for blue when every
    feature is at its mean, i.e. the blue-side edge (draft differences average about zero).
    """
    scaler, model = est[0], est[-1]
    raw = model.coef_[0] / scaler.scale_
    return {
        "model": "logistic",
        "purpose": "ranking draft options within a game; not a better win predictor than Elo",
        "trained_on_games": int(len(df)),
        "trained_until": df["started_at"].max().isoformat(),
        "weights": {f: float(w) for f, w in zip(features, raw, strict=True)},
        "blue_side_log_odds": float(model.intercept_[0]),
        "walk_forward": result.metrics.as_dict(),
        "elo_baseline": {"model": baseline.name, **baseline.metrics.as_dict()},
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 5) -> pd.DataFrame:
    df = pd.DataFrame({"p": p, "y": y})
    df["bin"] = pd.qcut(df["p"], bins, duplicates="drop")
    out = df.groupby("bin", observed=True).agg(predicted=("p", "mean"), actual=("y", "mean"),
                                               games=("y", "size"))  # fmt: skip
    return out.reset_index(drop=True).round(3)
