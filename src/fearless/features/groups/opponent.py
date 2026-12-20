"""What a team tends to pick and ban, by moment of the draft and by opponent."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import numpy as np

from fearless.features.groups.tables import Table, shrink

PHASE1_LAST_STEP = 12
PRIOR = 5.0  # games that went like the team's usual drafts
PHASE_WEIGHT = {1: 0.6, 2: 0.4}  # six of ten picks, and of ten bans, come in phase 1
FIRST_PICK_STEP = 7


def phase(step: int) -> int:
    return 1 if step <= PHASE1_LAST_STEP else 2


class OpponentGroup:
    def __init__(self, half_life_days: float) -> None:
        self.recent = Table(half_life_days)
        self.totals = Table(half_life_days)  # column 0: games under the same key
        self.versus = Table()  # (team, opponent, pick | ban)
        self.versus_games: dict[tuple[str, str], int] = defaultdict(int)

    def _rate(self, key: tuple, usual: np.ndarray, now: datetime) -> np.ndarray:
        games = self.totals.row(key[:1] + key[2:], now)[0]
        return shrink(self.recent.row(key, now), games, usual, PRIOR)

    def in_phase(self, team: str, kind: str, p: int, usual: np.ndarray, now: datetime):
        """Share of the team's games with this pick or ban in draft phase `p`."""
        return self._rate((team, kind, "phase", p), usual * PHASE_WEIGHT[p], now)

    def in_slot(self, team: str, kind: str, slot: str, usual: np.ndarray, now: datetime):
        """The same, when drafting first or second."""
        return self._rate((team, kind, "slot", slot), usual, now)

    def first_picks(self, team: str, usual: np.ndarray, now: datetime):
        """Share of its first picks of the whole draft."""
        return self._rate((team, "pick", "first"), usual / 5, now)

    def against(self, team: str, opponent: str, kind: str, usual: np.ndarray, now: datetime):
        """The same, against this opponent only."""
        games = self.versus_games.get((team, opponent), 0)
        return shrink(self.versus.row((team, opponent, kind), now), games, usual, PRIOR)

    def received(self, team: str, usual: np.ndarray, now: datetime):
        """Share of the team's games where its opponents banned each champion."""
        return self._rate((team, "ban", "received"), usual, now)

    def update(self, game, columns, now: datetime) -> None:
        for team in (game.blue_team, game.red_team):
            slot = "first" if team == game.first_pick_team else "second"
            for key in (("phase", 1), ("phase", 2), ("slot", slot), ("received",)):
                self.totals.add((team, *key), 0, 1.0, now)
            if slot == "first":
                self.totals.add((team, "first"), 0, 1.0, now)
            self.versus_games[(team, game.opponent(team))] += 1
        for s in game.actions:
            if s.champion is None:
                continue
            c, opponent = columns[s.champion], game.opponent(s.team_id)
            slot = "first" if s.team_id == game.first_pick_team else "second"
            self.recent.add((s.team_id, s.type, "phase", phase(s.step)), c, 1.0, now)
            self.recent.add((s.team_id, s.type, "slot", slot), c, 1.0, now)
            self.versus.add((s.team_id, opponent, s.type), c, 1.0, now)
            if s.step == FIRST_PICK_STEP:
                self.recent.add((s.team_id, "pick", "first"), c, 1.0, now)
            if s.type == "ban":
                self.recent.add((opponent, "ban", "received"), c, 1.0, now)
