"""Predict a team's next pick or ban in a live draft.

Uses the conditional logit exported by `fearless-train-picks` (plain weights in JSON) on the same
features as training (`features/candidates.py`), computed from the state after the last game in
the warehouse. Needs numpy only: no scikit-learn or scipy in the API image.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np

from fearless.draft import DRAFT_ORDER, Game, Series
from fearless.features.build import current_state, load_games
from fearless.features.candidates import FEATURES, DraftView, GameBlocks
from fearless.features.state import FeatureState, GameRecord
from fearless.planner.roles import ROLES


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


Lineups = dict[str, dict[str, str]]  # team -> role -> player ID


_TEST_ACCOUNT = re.compile(r"(?:[A-Z]{0,5}[ _-]?Test|test|TEST)[ _-]?\d*")


def is_test_account(name: str) -> bool:
    """GRID sometimes records a player under a placeholder such as "LECTest1"."""
    return bool(_TEST_ACCOUNT.fullmatch(name))


def replace_test_accounts(state: FeatureState, games: list[GameRecord]) -> None:
    """In the last lineups, put the team's last real player of that role instead. The games of the
    test account stay its own: the data doesn't say who was playing."""
    player = state.player
    tests = {p for p, name in player.names.items() if is_test_account(name)}
    for team, lineup in player.lineups.items():
        for role in [r for r, p in lineup.items() if p in tests]:
            del lineup[role]
            for g in reversed(games):
                line = player.roles_in(g)[team].get(role) if team in g.players else None
                if line and line.player_id not in tests:
                    lineup[role] = line.player_id
                    break


class PickPredictor:
    def __init__(
        self,
        weights: dict[str, dict[str, float]],
        names: list[str],
        state: FeatureState,
        team_ids: dict[str, str],
        released: datetime | None = None,
    ) -> None:
        """weights: kind -> feature -> weight in raw feature units. A kind may use only some of the
        features. `released`: when the notes of the latest patch came out."""
        for kind, w in weights.items():
            if not w or not set(w) <= set(FEATURES):
                raise ValueError(f"{kind} weights don't match the features: retrain the pick model")
        self.weights = {k: np.array([w.get(f, 0.0) for f in FEATURES]) for k, w in weights.items()}
        self.names = names
        self.released = released
        self.team_ids = team_ids
        self.state = state
        self._blocks: dict[str, GameBlocks] = {}
        self.blocks = self.blocks_for({})

    def blocks_for(self, lineups: Lineups) -> GameBlocks:
        """Features with these players, by team ID. Teams not given play their last lineup."""
        key = json.dumps(lineups, sort_keys=True)
        if key not in self._blocks:
            if len(self._blocks) >= 8:  # a coach trying lineups: keep the default and the new one
                self._blocks = {"{}": self._blocks["{}"]}
            self._blocks[key] = GameBlocks(
                self.names, self.state, self.state.last_update, self.state.last_patch,
                lineups, self.released,
            )  # fmt: skip
        return self._blocks[key]

    def lineups(self, teams: dict[str, dict[str, str]]) -> Lineups:
        """By team ID: the last lineups, with the players the coach changed (by team name)."""
        return {
            self.team_ids[t]: self.state.player.lineups.get(self.team_ids[t], {}) | changed
            for t, changed in teams.items()
            if t in self.team_ids and changed
        }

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
        for kind, m in model["kinds"].items():
            if list(m["weights"]) != m.get("features"):
                raise ValueError(f"{kind} weights don't match the features: retrain the pick model")
        weights = {kind: m["weights"] for kind, m in model["kinds"].items()}
        state = current_state(games)
        replace_test_accounts(state, games)
        released = {g.patch: g.patch_released for g in games}.get(state.last_patch)
        return cls(weights, model["champions"], state, team_ids, released)

    def predict(
        self,
        series: Series,
        team: str,
        limit: int = 10,
        kind: str | None = None,
        lineups: Lineups | None = None,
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
            slot="first" if game.first_pick_team == team else "second",
            team_series_bans=tuple(c for g in series.games[:-1] for c in g.bans(team)),
            opp_series_bans=tuple(c for g in series.games[:-1] for c in g.bans(opponent)),
        )
        blocks = self.blocks_for(lineups or {})
        x, idx = blocks.candidates(view)
        scores = x @ self.weights[kind]
        p = np.exp(scores - scores.max()) if len(scores) else scores
        p = p / p.sum() if len(p) else p
        order = np.argsort(-p, kind="stable")[:limit]
        role_picks = view.team_picks if kind == "pick" else view.opp_picks
        slots = blocks.slots(role_picks) if len(role_picks) < len(ROLES) else {}
        options = []
        for i in order:
            champion = self.names[idx[i]]
            fit = blocks.roles.fit(list(role_picks), champion, slots=slots)
            options.append(Prediction(champion, round(float(p[i]), 4), fit.role if fit else None))
        return NextAction(
            team=team,
            kind=kind,
            step=step,
            on_the_clock=step == len(game.actions) + 1,
            options=options,
            known_team=self.state.team_games(view.team) > 0,
        )
