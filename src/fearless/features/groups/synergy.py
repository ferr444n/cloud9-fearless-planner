"""Champions that go together, lane matchups, and player duos.

A pair's lift is its results minus what was expected from the team's strength and each champion
alone, so a strong team's favourite pair doesn't look like synergy. Affinity is how much more often
teams pick two champions together (or one into the other) than by chance.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import numpy as np

from fearless.features.groups.tables import Table, shrink

# Roles that play together most; other pairs say little and add noise
PAIRS = frozenset(frozenset(p) for p in (("BOT", "SUPPORT"), ("JUNGLE", "MID"), ("JUNGLE", "TOP")))
LIFT_PRIOR = 20.0  # games that went as expected
AFFINITY_PRIOR = 10.0
DUO_PRIOR = 30.0
FLOOR = 0.01


def expected_win(team: float, champion: float, other: float) -> float:
    """Win chance from team strength plus what two champions add on their own."""
    return min(max(team + champion + other, 0.05), 0.95)


class SynergyGroup:
    def __init__(self) -> None:
        self.games, self.wins, self.lift = Table(), Table(), Table()
        # ("with", role, other role, champion) | ("into", role, opposing champion) -> champions
        self._duo_games: dict[frozenset, int] = defaultdict(int)
        self._duo_lift: dict[frozenset, float] = defaultdict(float)

    def lifts(self, key: tuple, now: datetime) -> np.ndarray:
        return shrink(self.lift.row(key, now), self.games.row(key, now), 0.0, LIFT_PRIOR)

    def affinity(self, key: tuple, role_share: np.ndarray, now: datetime) -> np.ndarray:
        n = self.games.row(key, now)
        share = shrink(n, n.sum(), role_share, AFFINITY_PRIOR)
        return np.log((share + FLOOR) / (role_share + FLOOR))

    def duo(self, lineup: dict[str, str]) -> float:
        """How much better the lineup's pairs of players do together than their teams' ratings."""
        total = 0.0
        for pair in PAIRS:
            players = frozenset(lineup[r] for r in pair if r in lineup)
            if len(players) == 2:
                total += self._duo_lift.get(players, 0.0) / (
                    self._duo_games.get(players, 0) + DUO_PRIOR
                )
        return total

    def update(
        self, game, roles: dict, strength: dict[str, float], win_rate, columns, now: datetime
    ) -> None:
        """`strength`: each team's win chance before the game. `win_rate`: per champion column."""
        if not game.winner:
            return
        for team, lines in roles.items():
            won = float(game.winner == team)
            rivals = roles.get(game.opponent(team), {})
            for role, x in lines.items():
                if not x.champion:
                    continue
                c = columns[x.champion]
                own = win_rate[c] - 0.5
                for mate_role, mate in lines.items():
                    if not mate.champion or frozenset((role, mate_role)) not in PAIRS:
                        continue
                    key = ("with", role, mate_role, mate.champion)
                    other = win_rate[columns[mate.champion]] - 0.5
                    self.games.add(key, c, 1.0, now)
                    self.wins.add(key, c, won, now)
                    self.lift.add(key, c, won - expected_win(strength[team], own, other), now)
                rival = rivals.get(role)
                if rival and rival.champion:
                    key = ("into", role, rival.champion)
                    other = 0.5 - win_rate[columns[rival.champion]]
                    self.games.add(key, c, 1.0, now)
                    self.wins.add(key, c, won, now)
                    self.lift.add(key, c, won - expected_win(strength[team], own, other), now)
            for pair in PAIRS:
                players = frozenset(lines[r].player_id for r in pair if r in lines)
                if len(players) == 2:
                    self._duo_games[players] += 1
                    self._duo_lift[players] += won - strength[team]
