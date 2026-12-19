"""Predict a team's next pick or ban in a live draft.

Uses the conditional logit exported by `fearless-train-picks` (plain weights in JSON) on the same
features as training (`features/candidates.py`), computed from the state after the last game in
the warehouse. Needs numpy only: no scikit-learn or scipy in the API image.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from fearless.draft import DRAFT_ORDER, Game, Series
from fearless.features.build import load_games
from fearless.features.candidates import FEATURES, DraftView, GameBlocks
from fearless.features.state import FeatureState
from fearless.planner.roles import ROLES, RoleModel


@dataclass(frozen=True)
class Prediction:
    champion: str
    probability: float
    role: str | None  # picks: the role it would fill; bans: the role it denies the opponent


@dataclass(frozen=True)
class NextAction:
    """What `team` is expected to do at its next draft step."""

    team: str
    kind: str  # pick | ban
    step: int  # 1-20
    on_the_clock: bool  # False: other steps come first, so the draft will have changed by then
    options: list[Prediction]
    known_team: bool  # False: no games in the data, so only the meta and roles are used


def next_step_for(game: Game, team: str, kind: str | None = None) -> tuple[int, str] | None:
    """(step 1-20, "pick" | "ban") of `team`'s next action in this draft, or None if it's done.

    With `kind`, its next pick or its next ban, skipping the other.
    """
    for i in range(len(game.actions), len(DRAFT_ORDER)):
        slot, action = DRAFT_ORDER[i]
        if game.drafter(slot) == team and kind in (None, action.value):
            return i + 1, action.value
    return None


class PickPredictor:
    def __init__(
        self,
        weights: dict[str, dict[str, float]],
        names: list[str],
        state: FeatureState,
        roles: RoleModel,
        team_ids: dict[str, str],
    ) -> None:
        """weights: kind -> feature -> weight in raw feature units."""
        for kind, w in weights.items():
            if set(w) != set(FEATURES):
                raise ValueError(f"{kind} weights don't match the features: retrain the pick model")
        self.weights = {k: np.array([w[f] for f in FEATURES]) for k, w in weights.items()}
        self.team_ids = team_ids
        self.state = state
        self.blocks = GameBlocks(names, state, roles, state.last_update, state.last_patch)

    @classmethod
    def from_files(cls, model_path: Path, warehouse_path: Path) -> PickPredictor:
        model = json.loads(model_path.read_text())
        if not warehouse_path.exists():  # DuckDB would raise its own error type
            raise FileNotFoundError(warehouse_path)
        with duckdb.connect(str(warehouse_path), read_only=True) as con:
            games, _ = load_games(con)
            team_ids = {
                name: tid
                for tid, name in con.execute(
                    "select t.team_id, t.name from teams t join team_snapshot using (team_id)"
                ).fetchall()
            }
            roles = RoleModel({})
            for champ, role, n in con.execute(
                "select champion, role, games from champion_roles"
            ).fetchall():
                roles.add(champ, role, float(n))
        state = FeatureState()
        for game in games:
            state.update(game)
        weights = {kind: m["weights"] for kind, m in model["kinds"].items()}
        return cls(weights, model["champions"], state, roles, team_ids)

    def predict(
        self, series: Series, team: str, limit: int = 10, kind: str | None = None
    ) -> NextAction | None:
        """`team`'s next action in the current game, or None if it has none left.

        `kind` asks for its next "pick" or "ban" specifically.
        """
        game = series.current_game
        upcoming = next_step_for(game, team, kind) if game else None
        if upcoming is None:
            return None
        step, kind = upcoming
        opponent = series.team_b if team == series.team_a else series.team_a
        # A ban is aimed at the opponent: champions the opponent can't pick aren't worth banning.
        locked = series.locked_for(opponent if kind == "ban" else team)
        view = DraftView(
            team=self.team_ids.get(team, team),
            opponent=self.team_ids.get(opponent, opponent),
            kind=kind,
            step=step,
            team_picks=game.picks(team),
            opp_picks=game.picks(opponent),
            unavailable=locked | game.used_champions(),
        )
        x, idx = self.blocks.candidates(view)
        scores = x @ self.weights[kind]
        p = np.exp(scores - scores.max()) if len(scores) else scores
        p = p / p.sum() if len(p) else p
        order = np.argsort(-p, kind="stable")[:limit]
        role_picks = view.team_picks if kind == "pick" else view.opp_picks
        slots = self.blocks.roles.slots(list(role_picks)) if len(role_picks) < len(ROLES) else {}
        options = []
        for i in order:
            champion = self.blocks.names[idx[i]]
            fit = self.blocks.roles.fit(list(role_picks), champion, slots=slots)
            options.append(Prediction(champion, round(float(p[i]), 4), fit.role if fit else None))
        return NextAction(
            team=team,
            kind=kind,
            step=step,
            on_the_clock=step == len(game.actions) + 1,
            options=options,
            known_team=self.state.team_games(view.team) > 0,
        )
