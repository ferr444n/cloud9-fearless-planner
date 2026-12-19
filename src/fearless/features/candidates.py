"""Features of every candidate champion for a team's next pick or ban.

Shared by training (`models/picks.py`) and serving (`planner/predict.py`), so the model sees
exactly the same features in both: no train/serve skew.

All features are from the acting team's point of view ("team"), against "opp":
- meta, as of the game: pick rate, ban rate, win rate (minus 50%)
- habits: share of recent games where the team, and the opponent, picked or banned it
- roles: how well it fits a role the team still has open, and the same for the opponent
  (a ban often targets what the opponent still needs)
- this patch: how far pick and ban rates on the current patch have moved from the long-run rates
- phase 1 (steps 1-12) versions of the main rates: early bans and picks follow the meta more

Rates enter as logs. The model is a softmax, so a score is a log-probability: "twice as popular,
twice as likely" is linear in the log of the rate, not in the rate. On the walk-forward test this
cut log loss from 3.36 to 3.31 for picks and from 3.39 to 3.24 for bans (DEVLOG, Dec 19).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from fearless.features.state import FeatureState
from fearless.planner.roles import MIN_ROLE_SHARE, ROLES, RoleModel

FEATURES = [
    "log_pick_rate",
    "log_ban_rate",
    "win_rate",
    "log_team_pick_share",
    "log_team_ban_share",
    "log_opp_pick_share",
    "log_opp_ban_share",
    "log_team_role_fit",
    "log_opp_role_fit",
    "phase1_log_pick_rate",
    "phase1_log_ban_rate",
    "phase1_log_team_pick_share",
    "phase1_log_opp_pick_share",
    "patch_pick_shift",
    "patch_ban_shift",
]
RATE_FLOOR = 0.01  # added before taking logs, so "never" is rare rather than impossible
ROLE_FLOOR = 0.02
PHASE1_LAST_STEP = 12


@dataclass(frozen=True)
class DraftView:
    """One decision: `team` is about to make a `kind` ("pick" or "ban") at `step` (1-20)."""

    team: str
    opponent: str
    kind: str
    step: int
    team_picks: tuple[str, ...]
    opp_picks: tuple[str, ...]
    unavailable: frozenset[str]  # Fearless locks + everything picked or banned in this game


class GameBlocks:
    """Per-game feature blocks: computed once per game, reused for its 20 decisions."""

    def __init__(
        self,
        names: list[str],
        state: FeatureState,
        roles: RoleModel,
        now: datetime,
        patch: str | None = None,
    ) -> None:
        self.names = names
        self.state = state
        self.roles = roles
        self.now = now
        stats = [state.champion(c, now) for c in names]
        rates = np.array([[s.pick_rate, s.ban_rate] for s in stats])
        win_rate = np.array([s.win_rate - 0.5 for s in stats])
        self.meta = np.column_stack([np.log(rates + RATE_FLOOR), win_rate])
        on_patch = np.array([state.patch_rates(c, patch, now) for c in names])
        self.patch_shift = np.log(on_patch + RATE_FLOOR) - self.meta[:, :2]
        self.share = np.array([[roles.share(c, r) for r in ROLES] for c in names])
        self.log_share = np.log(self.share)
        self._teams: dict[str, np.ndarray] = {}
        self._slots: dict[tuple[str, ...], dict] = {}

    def team(self, team_id: str) -> np.ndarray:
        """(n, 2): log share of the team's recent games where it picked / banned each champion."""
        if team_id not in self._teams:
            rows = []
            for c in self.names:
                s = self.state.team_champion(team_id, c, self.now)
                rows.append([s.pick_share, s.ban_share])
            self._teams[team_id] = np.log(np.array(rows) + RATE_FLOOR)
        return self._teams[team_id]

    def role_fit(self, picks: tuple[str, ...]) -> np.ndarray:
        """(n,): log share of the role each champion would take next to `picks` (0 if none)."""
        if picks not in self._slots:
            self._slots[picks] = self.roles.slots(list(picks))
        slots = self._slots[picks]
        best = np.full(len(self.names), -np.inf)
        share = np.zeros(len(self.names))
        for r, (score, _) in slots.items():
            j = ROLES.index(r)
            ok = self.share[:, j] >= MIN_ROLE_SHARE
            total = np.where(ok, score + self.log_share[:, j], -np.inf)
            better = total > best
            best = np.where(better, total, best)
            share = np.where(better, self.share[:, j], share)
        return np.log(share + ROLE_FLOOR)

    def candidates(self, view: DraftView) -> tuple[np.ndarray, np.ndarray]:
        """Feature matrix (k, len(FEATURES)) and the champion indexes of the k legal candidates."""
        idx = np.array([i for i, c in enumerate(self.names) if c not in view.unavailable])
        if len(idx) == 0:
            return np.zeros((0, len(FEATURES))), idx
        meta, team, opp = self.meta, self.team(view.team), self.team(view.opponent)
        rates = np.column_stack([meta[:, :2], team[:, 0], opp[:, 0]])
        phase1 = float(view.step <= PHASE1_LAST_STEP)
        x = np.column_stack(
            [
                meta,
                team,
                opp,
                self.role_fit(view.team_picks),
                self.role_fit(view.opp_picks),
                phase1 * rates,
                self.patch_shift,
            ]
        )[idx]
        return x, idx
