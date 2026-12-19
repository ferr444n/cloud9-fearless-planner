"""Which roles a team's picks fill, and which role a candidate would take.

Champion role shares come from the warehouse (`champion_roles`, inferred in `ingest/roles.py`).
Picks are assigned to roles by the most likely assignment (at most 5! = 120 to try), so flex picks
such as Poppy (support or jungle) adapt to the rest of the draft.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations

ROLES = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
MIN_ROLE_SHARE = 0.10  # a candidate must have played its assigned role in >= 10% of its games
PRIOR_GAMES = 1.0  # spread evenly over the five roles: unseen champions can take any role


@dataclass(frozen=True)
class RoleFit:
    role: str
    share: float  # how often this champion plays this role
    assignment: dict[str, str]  # champion -> role, for the picks plus the candidate


class RoleModel:
    def __init__(self, games: dict[str, dict[str, float]]) -> None:
        """games: champion -> role -> number of games in that role."""
        self.games = games

    def share(self, champion: str, role: str) -> float:
        by_role = self.games.get(champion, {})
        total = sum(by_role.values())
        return (by_role.get(role, 0.0) + PRIOR_GAMES / len(ROLES)) / (total + PRIOR_GAMES)

    def assign(self, picks: list[str]) -> tuple[dict[str, str], float]:
        """Most likely champion -> role assignment and its log-probability."""
        if len(picks) > len(ROLES):
            raise ValueError("a team has at most five picks")
        return _assign_within(self, picks, list(ROLES))

    def open_roles(self, picks: list[str]) -> list[str]:
        taken = set(self.assign(picks)[0].values())
        return [r for r in ROLES if r not in taken]

    def slots(self, picks: list[str]) -> dict[str, tuple[float, dict[str, str]]]:
        """For each role a new champion could take: the best assignment of `picks` to the
        other roles, and its log-probability. Computed once per draft state, then `fit` is cheap.

        Picks may move to make room, but only to roles they really play (or already hold).
        """
        if len(picks) >= len(ROLES):
            return {}
        current = self.assign(picks)[0]

        def allowed(champion: str, r: str) -> bool:
            return current.get(champion) == r or self.share(champion, r) >= MIN_ROLE_SHARE

        out = {}
        for r in ROLES:
            assignment, score = _assign_within(self, picks, [x for x in ROLES if x != r], allowed)
            if score > -math.inf:
                out[r] = (score, assignment)
        return out

    def fit(
        self,
        picks: list[str],
        candidate: str,
        role: str | None = None,
        slots: dict[str, tuple[float, dict[str, str]]] | None = None,
    ) -> RoleFit | None:
        """The role `candidate` takes next to `picks`, or None if it would play off-role.

        With `role`, only that role is allowed for the candidate. Pass `slots(picks)` when
        fitting many candidates against the same picks.
        """
        slots = self.slots(picks) if slots is None else slots
        best = None
        for r, (score, assignment) in slots.items():
            if role and r != role:
                continue
            share = self.share(candidate, r)
            if share < MIN_ROLE_SHARE:
                continue
            total = score + math.log(share)
            if best is None or total > best[0]:
                best = (total, RoleFit(r, share, {**assignment, candidate: r}))
        return best[1] if best else None

    def add(self, champion: str, role: str, games: float = 1.0) -> None:
        """Count a game (used to build role shares as of a date, game by game)."""
        by_role = self.games.setdefault(champion, {})
        by_role[role] = by_role.get(role, 0.0) + games


def _assign_within(
    model: RoleModel, picks: list[str], roles: list[str], allowed=None
) -> tuple[dict, float]:
    """Best assignment of `picks` to distinct `roles`; score -inf if none is allowed."""
    best, best_score = {}, -math.inf if picks else 0.0
    for perm in permutations(roles, len(picks)):
        if allowed and not all(allowed(c, r) for c, r in zip(picks, perm, strict=True)):
            continue
        score = sum(math.log(model.share(c, r)) for c, r in zip(picks, perm, strict=True))
        if score > best_score:
            best, best_score = dict(zip(picks, perm, strict=True)), score
    return best, best_score
