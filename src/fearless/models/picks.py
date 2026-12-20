"""Pick and ban prediction: which champion will a team pick (or ban) next?

Each decision is a choice among the legal champions. Models score every candidate, and a softmax
over the candidates of one decision gives probabilities (a conditional logit, the standard model
for choices). Evaluated walk-forward by month, like the win model.

Decisions come from one chronological pass over all games: features are as of just before each
game (`iter_with_state`), and role shares are counted only from earlier games.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fearless.features.build import iter_with_state, load_games
from fearless.features.candidates import FEATURES, RATE_FLOOR, DraftView, GameBlocks
from fearless.features.state import FeatureConfig
from fearless.planner.roles import RoleModel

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

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.starts)


def load_roles(con: duckdb.DuckDBPyConnection) -> dict[str, list[tuple[str, str]]]:
    """game_id -> [(champion, role)] for players with a known role."""
    out: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for gid, champ, role in con.execute(
        "select game_id, champion, role from player_games where role is not null and champion <> ''"
    ).fetchall():
        out[gid].append((champ, role))
    return out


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
    roles_by_game = load_roles(con)
    names = champion_names(con)
    roles = RoleModel({})  # filled game by game: only earlier games count
    locked: dict[str, set[str]] = defaultdict(set)  # series -> champions picked in earlier games

    xs = {k: [] for k in KINDS}
    chosen = {k: [] for k in KINDS}
    meta = {k: [] for k in KINDS}
    for game, state in iter_with_state(games, config, freeze_at):
        frozen = freeze_at is not None and game.started_at >= freeze_at
        now, patch = game.started_at, game.patch
        if frozen:  # as the live app does between refreshes
            now, patch = state.last_update, state.last_patch
        blocks = GameBlocks(names, state, roles, now, patch)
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
            )
            x, idx = blocks.candidates(view)
            hit = np.array([names[i] == s.champion for i in idx])
            if hit.sum() == 1:  # the champion was legal (always, in validated games)
                xs[s.type].append(x)
                chosen[s.type].append(hit)
                meta[s.type].append(
                    (game.game_id, game.started_at, s.team_id, s.step, s.champion, len(idx))
                )  # fmt: skip
            used.add(s.champion)
            if s.type == "pick":
                picks[s.team_id].append(s.champion)
        locked[game.series_id] |= set(picks[game.blue_team]) | set(picks[game.red_team])
        for champ, role in () if frozen else roles_by_game.get(game.game_id, ()):
            roles.add(champ, role)

    out = {}
    for k in KINDS:
        m = pd.DataFrame(
            meta[k],
            columns=["game_id", "started_at", "team_id", "step", "champion", "candidates"],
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

    Fit by L-BFGS on standardized features. There is no intercept: a constant shifts every
    candidate equally and cancels in the softmax.
    """

    alpha: float = 1.0
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    coef_: np.ndarray | None = None

    def fit(self, d: Decisions) -> ConditionalLogit:
        self.mean_ = d.x.mean(axis=0)
        self.scale_ = d.x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        z = (d.x - self.mean_) / self.scale_
        starts, sizes = d.starts, d.sizes
        x_chosen = z[d.chosen].sum(axis=0)

        def loss_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            s = z @ w
            m = np.maximum.reduceat(s, starts[:-1])
            e = np.exp(s - np.repeat(m, sizes))
            total = np.add.reduceat(e, starts[:-1])
            p = e / np.repeat(total, sizes)
            loss = -(s[d.chosen].sum() - (m + np.log(total)).sum()) + 0.5 * self.alpha * w @ w
            grad = -(x_chosen - z.T @ p) + self.alpha * w
            return loss, grad

        res = minimize(loss_grad, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
        self.coef_ = res.x
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean_) / self.scale_) @ self.coef_

    def predict(self, d: Decisions) -> np.ndarray:
        return group_softmax(self.scores(d.x), d.starts)

    def standardized_weights(self) -> dict[str, float]:
        return {f: float(w) for f, w in zip(FEATURES, self.coef_, strict=True)}

    def raw_weights(self) -> dict[str, float]:
        """Weights in raw feature units: score = sum(w * x) (+ a constant that cancels)."""
        return {f: float(w) for f, w in zip(FEATURES, self.coef_ / self.scale_, strict=True)}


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
                "weights": m.raw_weights(),
                "walk_forward": {name: r.as_dict() for name, r in results[kind].items()},
            }
            for kind, m in models.items()
        },
    }
