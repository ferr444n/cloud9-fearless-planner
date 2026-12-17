"""Fearless Draft rules engine.

Models a best-of-N League of Legends series drafted under tournament draft rules,
with optional Fearless restrictions carried between games:

- HARD: a champion picked in any earlier game is unavailable to *both* teams.
- SOFT: a champion picked in an earlier game is unavailable only to the team that picked it.
- OFF: standard tournament draft, nothing carries over.

Bans never carry over between games. Teams are tracked by name, not by side,
because sides can change from game to game.

All state objects are immutable: every action returns a new state, which makes the
engine safe to use from search code (the planner explores many branches).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum


class Side(StrEnum):
    BLUE = "blue"
    RED = "red"


class ActionType(StrEnum):
    BAN = "ban"
    PICK = "pick"


class FearlessMode(StrEnum):
    HARD = "hard"
    SOFT = "soft"
    OFF = "off"


# Standard professional tournament draft: 20 steps.
DRAFT_ORDER: tuple[tuple[Side, ActionType], ...] = (
    # Ban phase 1
    (Side.BLUE, ActionType.BAN),
    (Side.RED, ActionType.BAN),
    (Side.BLUE, ActionType.BAN),
    (Side.RED, ActionType.BAN),
    (Side.BLUE, ActionType.BAN),
    (Side.RED, ActionType.BAN),
    # Pick phase 1
    (Side.BLUE, ActionType.PICK),
    (Side.RED, ActionType.PICK),
    (Side.RED, ActionType.PICK),
    (Side.BLUE, ActionType.PICK),
    (Side.BLUE, ActionType.PICK),
    (Side.RED, ActionType.PICK),
    # Ban phase 2
    (Side.RED, ActionType.BAN),
    (Side.BLUE, ActionType.BAN),
    (Side.RED, ActionType.BAN),
    (Side.BLUE, ActionType.BAN),
    # Pick phase 2
    (Side.RED, ActionType.PICK),
    (Side.BLUE, ActionType.PICK),
    (Side.BLUE, ActionType.PICK),
    (Side.RED, ActionType.PICK),
)


class DraftError(ValueError):
    """Raised when an action breaks the draft or series rules."""


@dataclass(frozen=True)
class DraftAction:
    side: Side
    type: ActionType
    champion: str | None  # None = skipped ban (allowed in pro play); picks require a champion


@dataclass(frozen=True)
class Game:
    blue_team: str
    red_team: str
    actions: tuple[DraftAction, ...] = ()
    winner: str | None = None

    @property
    def draft_complete(self) -> bool:
        return len(self.actions) == len(DRAFT_ORDER)

    @property
    def next_step(self) -> tuple[Side, ActionType] | None:
        return None if self.draft_complete else DRAFT_ORDER[len(self.actions)]

    def team_on(self, side: Side) -> str:
        return self.blue_team if side is Side.BLUE else self.red_team

    def picks(self, team: str) -> tuple[str, ...]:
        side = Side.BLUE if team == self.blue_team else Side.RED
        return tuple(
            a.champion
            for a in self.actions
            if a.side is side and a.type is ActionType.PICK and a.champion is not None
        )

    def used_champions(self) -> frozenset[str]:
        """Champions already banned or picked in this game (unavailable to both teams)."""
        return frozenset(a.champion for a in self.actions if a.champion is not None)


@dataclass(frozen=True)
class Series:
    team_a: str
    team_b: str
    best_of: int = 5
    mode: FearlessMode = FearlessMode.HARD
    games: tuple[Game, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.best_of not in (1, 3, 5):
            raise DraftError("best_of must be 1, 3 or 5")
        if self.team_a == self.team_b:
            raise DraftError("teams must have different names")

    # --- series status -------------------------------------------------------

    @property
    def wins_needed(self) -> int:
        return self.best_of // 2 + 1

    def wins(self, team: str) -> int:
        return sum(1 for g in self.games if g.winner == team)

    @property
    def winner(self) -> str | None:
        for team in (self.team_a, self.team_b):
            if self.wins(team) >= self.wins_needed:
                return team
        return None

    @property
    def current_game(self) -> Game | None:
        if self.games and self.games[-1].winner is None:
            return self.games[-1]
        return None

    # --- fearless restrictions ----------------------------------------------

    def locked_for(self, team: str) -> frozenset[str]:
        """Champions this team cannot pick because of earlier games in the series."""
        self._check_team(team)
        if self.mode is FearlessMode.OFF:
            return frozenset()
        finished = [g for g in self.games if g.winner is not None]
        if self.mode is FearlessMode.HARD:
            return frozenset(
                c for g in finished for t in (g.blue_team, g.red_team) for c in g.picks(t)
            )
        return frozenset(c for g in finished for c in g.picks(team))

    def available(self, team: str, champion_pool: frozenset[str] | set[str]) -> frozenset[str]:
        """Champions from the pool that `team` could legally pick right now."""
        used = self.current_game.used_champions() if self.current_game else frozenset()
        return frozenset(champion_pool) - self.locked_for(team) - used

    # --- transitions (each returns a new Series) -----------------------------

    def start_game(self, blue_team: str) -> Series:
        if self.winner is not None:
            raise DraftError(f"series is over, {self.winner} won")
        if self.current_game is not None:
            raise DraftError("finish the current game before starting another")
        self._check_team(blue_team)
        red_team = self.team_b if blue_team == self.team_a else self.team_a
        return replace(self, games=(*self.games, Game(blue_team=blue_team, red_team=red_team)))

    def act(self, champion: str | None) -> Series:
        game = self._require_game()
        step = game.next_step
        if step is None:
            raise DraftError("draft is complete, record the result")
        side, action_type = step
        team = game.team_on(side)

        if champion is None:
            if action_type is ActionType.PICK:
                raise DraftError("a pick needs a champion")
        else:
            if champion in game.used_champions():
                raise DraftError(f"{champion} is already banned or picked in this game")
            if action_type is ActionType.PICK and champion in self.locked_for(team):
                raise DraftError(f"{champion} is locked for {team} by Fearless rules")

        new_game = replace(game, actions=(*game.actions, DraftAction(side, action_type, champion)))
        return replace(self, games=(*self.games[:-1], new_game))

    def record_result(self, winner: str) -> Series:
        game = self._require_game()
        if not game.draft_complete:
            raise DraftError("draft is not complete")
        self._check_team(winner)
        return replace(self, games=(*self.games[:-1], replace(game, winner=winner)))

    # --- helpers --------------------------------------------------------------

    def _require_game(self) -> Game:
        game = self.current_game
        if game is None:
            raise DraftError("no game in progress, call start_game first")
        return game

    def _check_team(self, team: str) -> None:
        if team not in (self.team_a, self.team_b):
            raise DraftError(f"unknown team {team!r}")
