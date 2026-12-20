"""Pick and ban prediction: which champion will a team pick (or ban) next?

Each decision is a choice among the legal champions. Models score every candidate, and a softmax
over the candidates of one decision gives probabilities (a conditional logit, the standard model
for choices). Evaluated walk-forward by month, like the win model.

Decisions come from one chronological pass over all games: features are as of just before each
game (`iter_with_state`), from games that had finished by then.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from fearless.features.build import iter_with_state, load_games
from fearless.features.candidates import FEATURES, RATE_FLOOR, DraftView, GameBlocks
from fearless.features.state import FeatureConfig

KINDS = ("pick", "ban")
EPS = 1e-12


@dataclass
class Decisions:
    """All decisions of one kind. Rows of `x` are candidates; decision d owns rows
    starts[d]:starts[d+1], and `chosen[r]` marks the champion actually picked or banned."""

    kind: str
    x: np.ndarray
    chosen: np.ndarray
    starts: np.ndarray
    meta: pd.DataFrame  # one row per decision: game_id, started_at, month, team_id, step, champion

    def subset(self, decisions: np.ndarray) -> Decisions:
        """Decisions by position (sorted), with their candidate rows."""
        rows = np.concatenate(
            [np.arange(self.starts[d], self.starts[d + 1]) for d in decisions]
        ) if len(decisions) else np.array([], dtype=int)  # fmt: skip
        sizes = self.starts[decisions + 1] - self.starts[decisions]
        return Decisions(
            self.kind,
            self.x[rows],
            self.chosen[rows],
            np.concatenate([[0], np.cumsum(sizes)]),
            self.meta.iloc[decisions].reset_index(drop=True),
        )

    def between(self, a: int, b: int) -> Decisions:
        """Decisions a to b - 1, without copying their rows."""
        rows = slice(self.starts[a], self.starts[b])
        return Decisions(
            self.kind,
            self.x[rows],
            self.chosen[rows],
            self.starts[a : b + 1] - self.starts[a],
            self.meta.iloc[a:b].reset_index(drop=True),
        )

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.starts)


def champion_names(con: duckdb.DuckDBPyConnection) -> list[str]:
    return sorted(
        {n for (n,) in con.execute("select name from champions").fetchall()}
        | {
            n
            for (n,) in con.execute(
                "select distinct champion_name from draft_actions where champion_name is not null"
            ).fetchall()
        }
    )


def build_decisions(
    con: duckdb.DuckDBPyConnection,
    config: FeatureConfig | None = None,
    freeze_at: datetime | None = None,
) -> dict[str, Decisions]:
    """`freeze_at`: from then on, predict with what was known at that moment (no data refresh)."""
    games, steps = load_games(con)
    names = champion_names(con)
    series_bans: dict[tuple[str, str], tuple[str, ...]] = defaultdict(tuple)
    locked: dict[str, set[str]] = defaultdict(set)  # series -> champions picked in earlier games

    xs = {k: [] for k in KINDS}
    chosen = {k: [] for k in KINDS}
    meta = {k: [] for k in KINDS}
    for game, state in iter_with_state(games, config, freeze_at):
        frozen = freeze_at is not None and game.started_at >= freeze_at
        now, patch = game.started_at, game.patch
        if frozen:  # as the live app does between refreshes
            now, patch = state.last_update, state.last_patch
        lineups = {t: state.lineup(game, t) for t in (game.blue_team, game.red_team)}
        released = game.patch_released if patch == game.patch else None
        blocks = GameBlocks(names, state, now, patch, lineups, released)
        used: set[str] = set()
        picks: dict[str, list[str]] = {game.blue_team: [], game.red_team: []}
        series_locked = frozenset(locked[game.series_id])
        for s in steps[game.game_id]:
            if s.champion is None:
                continue  # skipped ban: no decision to learn from
            opp = game.opponent(s.team_id)
            view = DraftView(
                team=s.team_id,
                opponent=opp,
                kind=s.type,
                step=s.step,
                team_picks=tuple(picks[s.team_id]),
                opp_picks=tuple(picks[opp]),
                unavailable=series_locked | used,
                slot=s.slot,
                team_series_bans=series_bans[game.series_id, s.team_id],
                opp_series_bans=series_bans[game.series_id, opp],
            )
            x, idx = blocks.candidates(view)
            hit = np.array([names[i] == s.champion for i in idx])
            if hit.sum() == 1:  # the champion was legal (always, in validated games)
                xs[s.type].append(x.astype(np.float32))
                chosen[s.type].append(hit)
                meta[s.type].append(
                    (game.game_id, game.series_id, game.started_at, s.team_id, s.step, s.champion,
                     len(idx))
                )  # fmt: skip
            used.add(s.champion)
            if s.type == "pick":
                picks[s.team_id].append(s.champion)
        locked[game.series_id] |= set(picks[game.blue_team]) | set(picks[game.red_team])
        for team, banned in game.bans.items():
            series_bans[game.series_id, team] += banned

    out = {}
    for k in KINDS:
        m = pd.DataFrame(
            meta[k],
            columns=[
                "game_id",
                "series_id",
                "started_at",
                "team_id",
                "step",
                "champion",
                "candidates",
            ],
        )
        m["month"] = pd.to_datetime(m["started_at"], utc=True).dt.strftime("%Y-%m")
        sizes = m["candidates"].to_numpy()
        out[k] = Decisions(
            k,
            np.vstack(xs[k]),
            np.concatenate(chosen[k]),
            np.concatenate([[0], np.cumsum(sizes)]),
            m,
        )
    return out


# --- probabilities within each decision ------------------------------------------------------


def group_softmax(scores: np.ndarray, starts: np.ndarray) -> np.ndarray:
    sizes = np.diff(starts)
    m = np.maximum.reduceat(scores, starts[:-1])
    e = np.exp(scores - np.repeat(m, sizes))
    return e / np.repeat(np.add.reduceat(e, starts[:-1]), sizes)


def group_normalize(p: np.ndarray, starts: np.ndarray) -> np.ndarray:
    sizes = np.diff(starts)
    return p / np.repeat(np.add.reduceat(p, starts[:-1]), sizes)


# --- models: fit(train) -> predict(test) -> probability per candidate row --------------------


def uniform(train: Decisions, test: Decisions) -> np.ndarray:
    return np.repeat(1.0 / test.sizes, test.sizes)


def popularity(train: Decisions, test: Decisions) -> np.ndarray:
    """The champions everyone picks and bans most: presence, as of the game."""
    pick_rate = np.exp(test.x[:, FEATURES.index("log_pick_rate")])
    ban_rate = np.exp(test.x[:, FEATURES.index("log_ban_rate")])
    presence = pick_rate + ban_rate - 2 * RATE_FLOOR  # undo the floor added before the log
    return group_normalize(np.clip(presence, 0, None) + 1e-3, test.starts)


@dataclass
class ConditionalLogit:
    """Linear score per candidate, softmax within each decision, L2 penalty `alpha`.

    Fit by Newton's method on standardized features: the problem is convex, so it lands on the one
    best solution in a few steps. There is no intercept: a constant shifts every candidate equally
    and cancels in the softmax.
    """

    alpha: float = 1.0
    columns: list[int] | None = None  # positions in FEATURES to use; None = all
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    coef_: np.ndarray | None = None

    @property
    def features(self) -> list[str]:
        return FEATURES if self.columns is None else [FEATURES[i] for i in self.columns]

    def _take(self, x: np.ndarray) -> np.ndarray:
        return x if self.columns is None else x[:, self.columns]

    def fit(self, d: Decisions, start: np.ndarray | None = None) -> ConditionalLogit:
        """`start`: weights to begin from, such as last month's. Only changes the speed."""
        x = self._take(d.x)
        self.mean_ = x.mean(axis=0, dtype=np.float64)
        self.scale_ = x.std(axis=0, dtype=np.float64)
        self.scale_[self.scale_ < 1e-9] = 1.0
        z = ((x - self.mean_) / self.scale_).astype(x.dtype)
        w = np.zeros(z.shape[1]) if start is None else start.copy()
        loss = self._loss(z, d, w)
        for _ in range(50):
            grad, curve = self._slopes(z, d, w)
            step = np.linalg.solve(curve, -grad)
            size = 1.0
            while (new := self._loss(z, d, w + size * step)) > loss + 1e-6 and size > 1e-4:
                size /= 2
            w, loss = w + size * step, new
            if np.abs(size * step).max() < 1e-4:
                break
        self.coef_ = w
        return self

    def _loss(self, z: np.ndarray, d: Decisions, w: np.ndarray) -> float:
        s = (z @ w.astype(z.dtype)).astype(np.float64)
        m = np.maximum.reduceat(s, d.starts[:-1])
        total = np.add.reduceat(np.exp(s - np.repeat(m, d.sizes)), d.starts[:-1])
        return float((m + np.log(total)).sum() - s[d.chosen].sum() + 0.5 * self.alpha * w @ w)

    def _slopes(self, z: np.ndarray, d: Decisions, w: np.ndarray, block: int = 2000):
        """Gradient and second derivatives of the loss, some decisions at a time to save memory."""
        grad, curve = self.alpha * w, self.alpha * np.eye(len(w))
        p = group_softmax((z @ w.astype(z.dtype)).astype(np.float64), d.starts)
        for i in range(0, len(d.starts) - 1, block):
            starts = d.starts[i : i + block + 1]
            rows = slice(starts[0], starts[-1])
            zi, pi = z[rows].astype(np.float64), p[rows]
            weighted = zi * pi[:, None]
            mean = np.add.reduceat(weighted, starts[:-1] - starts[0], axis=0)
            grad = grad + mean.sum(axis=0) - zi[d.chosen[rows]].sum(axis=0)
            curve = curve + zi.T @ weighted - mean.T @ mean
        return grad, curve

    def scores(self, x: np.ndarray) -> np.ndarray:
        return ((self._take(x) - self.mean_) / self.scale_) @ self.coef_

    def predict(self, d: Decisions) -> np.ndarray:
        return group_softmax(self.scores(d.x), d.starts)

    def standardized_weights(self) -> dict[str, float]:
        return {f: float(w) for f, w in zip(self.features, self.coef_, strict=True)}

    def raw_weights(self) -> dict[str, float]:
        """Weights in raw feature units: score = sum(w * x) (+ a constant that cancels)."""
        return {f: float(w) for f, w in zip(self.features, self.coef_ / self.scale_, strict=True)}


def conditional_logit(train: Decisions, test: Decisions) -> np.ndarray:
    return ConditionalLogit().fit(train).predict(test)


def boosted(train: Decisions, test: Decisions, negatives: int = 20, seed: int = 0) -> np.ndarray:
    """Gradient-boosted trees on candidate rows (chosen vs not), normalized within each decision.

    Trains on the chosen row plus `negatives` random others per decision, to keep it fast.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(seed)
    keep = []
    for a, b in zip(train.starts[:-1], train.starts[1:], strict=True):
        rows = np.arange(a, b)
        pos = rows[train.chosen[a:b]]
        neg = rows[~train.chosen[a:b]]
        keep.append(pos)
        keep.append(rng.choice(neg, size=min(negatives, len(neg)), replace=False))
    keep = np.concatenate(keep)
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
        early_stopping=False, random_state=seed,
    )  # fmt: skip
    model.fit(train.x[keep], train.chosen[keep].astype(int))
    p = model.predict_proba(test.x)[:, 1]
    return group_normalize(np.clip(p, EPS, None), test.starts)


MODELS = {
    "uniform": uniform,
    "popularity": popularity,
    "conditional_logit": conditional_logit,
    "boosted": boosted,
}


# --- evaluation -------------------------------------------------------------------------------


@dataclass(frozen=True)
class PickMetrics:
    decisions: int
    log_loss: float  # mean -ln P(actual champion)
    top1: float
    top5: float
    top10: float
    top5_expected: float  # probability the model gives its top 5: should match `top5`
    candidates: float  # average number of legal candidates

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        return {f"{prefix}{k}": float(v) for k, v in self.__dict__.items()}


def pick_metrics(d: Decisions, p: np.ndarray) -> PickMetrics:
    """Top-k with ties broken at random (expected value), so equal scores earn no credit."""
    above, tied, chosen_p, top5_mass = [], [], [], []
    for a, b in zip(d.starts[:-1], d.starts[1:], strict=True):
        probs = p[a:b]
        mine = probs[d.chosen[a:b]][0]
        chosen_p.append(mine)
        top5_mass.append(np.sort(probs)[-5:].sum())
        above.append(int((probs > mine).sum()))
        tied.append(int((probs == mine).sum()))  # includes the chosen champion itself
    above, tied = np.array(above), np.array(tied)

    def top(k: int) -> float:
        return float(np.mean(np.clip(k - above, 0, tied) / tied))

    return PickMetrics(
        decisions=len(above),
        log_loss=float(-np.mean(np.log(np.clip(chosen_p, EPS, None)))),
        top1=top(1),
        top5=top(5),
        top10=top(10),
        top5_expected=float(np.mean(top5_mass)),
        candidates=float(d.sizes.mean()),
    )


def walk_forward(
    d: Decisions, models: dict | None = None, min_train_decisions: int = 3000
) -> dict[str, PickMetrics]:
    """Train on all earlier months, predict each month; every model scored on the same decisions."""
    models = models or MODELS
    preds = {name: [] for name in models}
    tested = []
    months = d.meta["month"].to_numpy()
    for month in sorted(set(months)):
        train_idx = np.flatnonzero(months < month)
        test_idx = np.flatnonzero(months == month)
        if len(train_idx) < min_train_decisions or not len(test_idx):
            continue
        train, test = d.subset(train_idx), d.subset(test_idx)
        tested.append(test)
        for name, model in models.items():
            preds[name].append(model(train, test))
    if not tested:
        return {}
    all_test = _concat(tested)
    return {name: pick_metrics(all_test, np.concatenate(p)) for name, p in preds.items()}


def _concat(parts: list[Decisions]) -> Decisions:
    sizes = np.concatenate([p.sizes for p in parts])
    return Decisions(
        parts[0].kind,
        np.vstack([p.x for p in parts]),
        np.concatenate([p.chosen for p in parts]),
        np.concatenate([[0], np.cumsum(sizes)]),
        pd.concat([p.meta for p in parts], ignore_index=True),
    )


def export(
    models: dict[str, ConditionalLogit],
    results: dict[str, dict[str, PickMetrics]],
    champions: list[str],
    trained_until: str,
) -> dict:
    """JSON-able weights for the API (no scikit-learn/scipy needed to serve)."""
    return {
        "model": "conditional_logit",
        "trained_until": trained_until,
        "champions": champions,
        "kinds": {
            kind: {
                "features": m.features,
                "weights": m.raw_weights(),
                "walk_forward": {name: r.as_dict() for name, r in results[kind].items()},
            }
            for kind, m in models.items()
        },
    }
