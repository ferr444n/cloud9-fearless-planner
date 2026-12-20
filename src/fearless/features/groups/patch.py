"""Champions on the current patch, and how early they go in the draft."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import numpy as np

from fearless.features.groups.tables import Table, shrink

RATE_PRIOR = 15.0  # a patch starts as if the previous one's rates had held for this many games
WIN_PRIOR = 20.0
PRIORITY_PRIOR = 5.0
FRESH_DAYS = 7.0
PICK_STEPS = (7, 8, 9, 10, 11, 12, 17, 18, 19, 20)
BAN_STEPS = (1, 2, 3, 4, 5, 6, 13, 14, 15, 16)


def patch_order(patch: str) -> tuple[int, int]:
    major, minor = patch.split(".")[:2]
    return int(major), int(minor)


def earliness(step: int) -> float:
    """1 for the first pick (or ban) of the draft, 0 for the last."""
    steps = PICK_STEPS if step in PICK_STEPS else BAN_STEPS
    return 1 - steps.index(step) / (len(steps) - 1)


class PatchGroup:
    def __init__(self, half_life_days: float) -> None:
        self.games: dict[str, int] = defaultdict(int)
        self.first_seen: dict[str, datetime] = {}
        self.picks, self.bans, self.wins = Table(), Table(), Table()  # by patch
        self.early, self.times = Table(half_life_days), Table(half_life_days)  # by pick | ban

    def rates(self, patch: str | None, now: datetime) -> tuple[np.ndarray, ...]:
        """(pick rate, ban rate, win rate) on `patch`. Each patch starts from the one before it, so
        a patch without games yet has the previous one's values."""
        pick = ban = np.zeros_like(self.picks.row(None, now))
        win = np.full_like(pick, 0.5)
        limit = patch_order(patch) if patch else (999, 0)
        for p in sorted(self.games, key=patch_order):
            if patch_order(p) > limit:
                break
            n = float(self.games[p])
            picks = self.picks.row(p, now)
            pick = shrink(picks, n, pick, RATE_PRIOR)
            ban = shrink(self.bans.row(p, now), n, ban, RATE_PRIOR)
            win = shrink(self.wins.row(p, now), picks, win, WIN_PRIOR)
        return pick, ban, win

    def priority(self, kind: str, now: datetime) -> np.ndarray:
        """How early a champion is usually picked or banned: 1 first, 0 last."""
        times = self.times.row(kind, now)
        return shrink(self.early.row(kind, now), times, 0.5, PRIORITY_PRIOR)

    def age_days(self, patch: str | None, released: datetime | None, now: datetime) -> float:
        """Days since the patch notes; without them, since the first game we saw on the patch."""
        start = released or self.first_seen.get(patch)
        return max((now - start).total_seconds() / 86400.0, 0.0) if start else 0.0

    def update(self, game, columns, now: datetime) -> None:
        for s in game.actions:
            if s.champion is not None:
                self.early.add(s.type, columns[s.champion], earliness(s.step), now)
                self.times.add(s.type, columns[s.champion], 1.0, now)
        if not game.patch:
            return
        self.games[game.patch] += 1
        self.first_seen.setdefault(game.patch, game.started_at)
        for team in (game.blue_team, game.red_team):
            for c in game.picks.get(team, ()):
                self.picks.add(game.patch, columns[c], 1.0, now)
                self.wins.add(game.patch, columns[c], float(game.winner == team), now)
            for c in game.bans.get(team, ()):
                self.bans.add(game.patch, columns[c], 1.0, now)
