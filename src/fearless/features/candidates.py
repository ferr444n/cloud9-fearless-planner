"""Features of every candidate champion for a team's next pick or ban.

Shared by training (`models/picks.py`) and serving (`planner/predict.py`), so the model sees
exactly the same features in both: no train/serve skew.

All features are from the acting team's point of view ("team"), against "opp". `GROUPS` lists them:
- base: meta rates, habits of both teams, how well the champion fits roles still open on either
  side, shift of the rates on this patch, and phase 1 (steps 1-12) versions of the main rates
- patch: rates that start from the previous patch, win rate on it, how early champions go
- player: how much the player who would get the champion plays it, and the same for the opponent
- synergy: how it goes with the team's picks and into the opponent's, and the same for the opponent
- opponent: both teams' habits by phase, draft slot, opponent and earlier in this series

Rates enter as logs. The model is a softmax, so a score is a log-probability: "twice as popular,
twice as likely" is linear in the log of the rate, not in the rate. On the walk-forward test this
cut log loss from 3.36 to 3.31 for picks and from 3.39 to 3.24 for bans (DEVLOG, Dec 19).

A value that is the same for every champion (days since the patch, how narrow a player's pool is)
cancels out in a softmax. Those only enter multiplied by something that differs by champion.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from fearless.features.groups.opponent import FIRST_PICK_STEP, PHASE1_LAST_STEP, phase
from fearless.features.groups.patch import FRESH_DAYS
from fearless.features.groups.synergy import PAIRS
from fearless.features.groups.tables import SIZE
from fearless.features.state import FeatureState
from fearless.planner.roles import MIN_ROLE_SHARE, ROLES

GROUPS: dict[str, list[str]] = {
    "base": [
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
    ],
    "patch": [
        "prev_patch_pick_shift",
        "prev_patch_ban_shift",
        "patch_win_rate",
        "fresh_patch_pick_shift",
        "fresh_patch_ban_shift",
        "pick_priority",
        "ban_priority",
        "phase1_pick_priority",
    ],
    "player": [
        "player_excess",
        "player_log_games",
        "player_win_edge",
        "player_lane_edge",
        "player_excess_x_pool",
        "player_pocket",
        "player_knows_rare",
        "opp_player_excess",
        "opp_player_log_games",
        "opp_player_win_edge",
        "opp_player_lane_edge",
        "opp_player_excess_x_pool",
        "opp_player_pocket",
    ],
    "synergy": [
        "pair_affinity",
        "pair_lift",
        "counter_affinity",
        "counter_lift",
        "opp_pair_affinity",
        "opp_pair_lift",
        "opp_counter_affinity",
        "opp_counter_lift",
    ],
    "opponent": [
        "phase_shift",
        "slot_shift",
        "first_pick_shift",
        "versus_shift",
        "opp_versus_shift",
        "log_team_received_bans",
        "log_opp_received_bans",
        "banned_in_series",
        "opp_banned_in_series",
        "phase1_flex",
        "opp_ban_target",
    ],
}
FEATURES = [f for names in GROUPS.values() for f in names]
RATE_FLOOR = 0.01  # added before taking logs, so "never" is rare rather than impossible
ROLE_FLOOR = 0.02
RARE_GAMES = 3.0  # recent pro games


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
    slot: str = "first"  # drafts first | second
    team_series_bans: tuple[str, ...] = ()  # in earlier games of this series
    opp_series_bans: tuple[str, ...] = ()


class GameBlocks:
    """Per-game feature blocks: computed once per game, reused for its 20 decisions."""

    def __init__(
        self,
        names: list[str],
        state: FeatureState,
        now: datetime,
        patch: str | None = None,
        lineups: dict[str, dict[str, str]] | None = None,
        released: datetime | None = None,
    ) -> None:
        """`lineups`: team -> role -> player ID. Without one, the team's last lineup."""
        self.names = names
        self.state = state
        self.roles = state.roles
        self.now = now
        self.lineups = lineups or {}
        self.columns = state.columns.columns(names)
        self.where = {c: i for i, c in enumerate(names)}
        stats = [state.champion(c, now) for c in names]
        rates = np.array([[s.pick_rate, s.ban_rate] for s in stats])
        self.win_rate = np.array([s.win_rate for s in stats])
        self.presence = rates.sum(axis=1)
        self.recent_games = np.array([s.games for s in stats])
        self.meta = np.column_stack([np.log(rates + RATE_FLOOR), self.win_rate - 0.5])
        on_patch = np.array([state.patch_rates(c, patch, now) for c in names])
        self.patch_shift = np.log(on_patch + RATE_FLOOR) - self.meta[:, :2]
        self.share = np.array([[self.roles.share(c, r) for r in ROLES] for c in names])
        self.log_share = np.log(self.share)
        self.flex = 1 - self.share.max(axis=1)
        self.patch_block, self.patch_presence = self._patch(patch, released)
        self.pro_win_rate = np.full(SIZE, 0.5)
        self.pro_win_rate[self.columns] = self.win_rate
        self._teams: dict[str, np.ndarray] = {}
        self._slots: dict[tuple[str, ...], dict] = {}
        self._fits: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
        self._players: dict[str, dict[str, np.ndarray]] = {}
        self._together: dict[tuple, np.ndarray] = {}
        self._habits: dict[tuple, np.ndarray] = {}

    # --- base -------------------------------------------------------------------------

    def team(self, team_id: str) -> np.ndarray:
        """(n, 2): log share of the team's recent games where it picked / banned each champion."""
        if team_id not in self._teams:
            rows = []
            for c in self.names:
                s = self.state.team_champion(team_id, c, self.now)
                rows.append([s.pick_share, s.ban_share])
            self._teams[team_id] = np.log(np.array(rows) + RATE_FLOOR)
        return self._teams[team_id]

    def slots(self, picks: tuple[str, ...]) -> dict:
        if picks not in self._slots:
            self._slots[picks] = self.roles.slots(list(picks))
        return self._slots[picks]

    def fit(self, picks: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Role each champion would take next to `picks` (index in ROLES, 5 if none), and the log
        share of its games in that role."""
        if picks not in self._fits:
            best = np.full(len(self.names), -np.inf)
            share, role = np.zeros(len(self.names)), np.full(len(self.names), len(ROLES))
            for r, (score, _) in self.slots(picks).items():
                j = ROLES.index(r)
                ok = self.share[:, j] >= MIN_ROLE_SHARE
                total = np.where(ok, score + self.log_share[:, j], -np.inf)
                better = total > best
                best = np.where(better, total, best)
                share = np.where(better, self.share[:, j], share)
                role = np.where(better, j, role)
            self._fits[picks] = role, np.log(share + ROLE_FLOOR)
        return self._fits[picks]

    # --- patch ------------------------------------------------------------------------

    def _patch(self, patch: str | None, released: datetime | None) -> tuple[np.ndarray, np.ndarray]:
        group = self.state.patch
        pick, ban, win = (r[self.columns] for r in group.rates(patch, self.now))
        shift = np.log(np.column_stack([pick, ban]) + RATE_FLOOR) - self.meta[:, :2]
        fresh = np.exp(-group.age_days(patch, released, self.now) / FRESH_DAYS)
        early = [group.priority(k, self.now)[self.columns] - 0.5 for k in ("pick", "ban")]
        return np.column_stack([shift, win - 0.5, fresh * self.patch_shift, *early]), pick + ban

    # --- player -----------------------------------------------------------------------

    def lineup(self, team_id: str) -> dict[str, str]:
        return self.lineups.get(team_id) or self.state.player.lineups.get(team_id, {})

    def players(self, team_id: str) -> dict[str, np.ndarray]:
        """value -> (6, n): a row per role, and zeros for a champion that fits no open role."""
        if team_id not in self._players:
            lineup, presence = self.lineup(team_id), np.zeros(SIZE)
            presence[self.columns] = self.presence
            rows: dict[str, list[np.ndarray]] = {
                k: [] for k in ("excess", "games", "win", "lane", "pool", "pocket", "share")
            }
            for role in ROLES:
                c = self.state.player.comfort(lineup.get(role), role, self.pro_win_rate, self.now)
                rows["excess"].append(c.excess)
                rows["games"].append(np.log1p(c.games))
                rows["win"].append(c.win_edge)
                rows["lane"].append(c.lane_edge)
                rows["pool"].append(c.excess * c.concentration)
                rows["pocket"].append(c.pocket(presence))
                rows["share"].append(c.share)
            zero = np.zeros(len(self.names))
            self._players[team_id] = {
                k: np.vstack([*(r[self.columns] for r in v), zero]) for k, v in rows.items()
            }
        return self._players[team_id]

    # --- synergy ----------------------------------------------------------------------

    def together(self, mates: tuple[str, ...], rivals: tuple[str, ...]) -> np.ndarray:
        """(n, 4): affinity and lift with the team's picks, then into the opposing laner."""
        key = (mates, rivals)
        if key not in self._together:
            out = np.zeros((len(self.names), 4))
            role, _ = self.fit(mates)
            across = {r: c for c, r in self.roles.assign(list(rivals))[0].items()}
            for r, (_, assignment) in self.slots(mates).items():
                mine = role == ROLES.index(r)
                if not mine.any():
                    continue
                share = self._role_share(r)
                for mate, mate_role in assignment.items():
                    if frozenset((r, mate_role)) in PAIRS:
                        out[mine, :2] += self._pair(("with", r, mate_role, mate), share)[mine]
                if r in across:
                    out[mine, 2:] += self._pair(("into", r, across[r]), share)[mine]
            self._together[key] = out
        return self._together[key]

    def _role_share(self, role: str) -> np.ndarray:
        row = self.state.player.by_role.row(role, self.now)
        return row / max(row.sum(), 1.0)

    def _pair(self, key: tuple, share: np.ndarray) -> np.ndarray:
        group = self.state.synergy
        pair = group.affinity(key, share, self.now), group.lifts(key, self.now)
        return np.column_stack(pair)[self.columns]

    # --- opponent ---------------------------------------------------------------------

    def habits(self, team: str, opp: str, kind: str, step: int, slot: str) -> np.ndarray:
        """(n, 4): how the team's share changes with the phase, the slot, its first pick and this
        opponent. 0 = as always."""
        key = (team, opp, kind, phase(step), slot, step == FIRST_PICK_STEP)
        if key not in self._habits:
            group, now = self.state.opponent, self.now
            usual = self._full(team, kind)
            log_usual = np.log(usual + RATE_FLOOR)
            first = np.zeros(SIZE)
            if step == FIRST_PICK_STEP:
                first = np.log(group.first_picks(team, usual, now) + RATE_FLOOR) - log_usual
            in_phase = group.in_phase(team, kind, phase(step), usual, now)
            shifts = [
                np.log(in_phase + RATE_FLOOR) - log_usual,
                np.log(group.in_slot(team, kind, slot, usual, now) + RATE_FLOOR) - log_usual,
                first,
                np.log(group.against(team, opp, kind, usual, now) + RATE_FLOOR) - log_usual,
            ]
            self._habits[key] = np.column_stack(shifts)[self.columns]
        return self._habits[key]

    def received(self, team: str) -> np.ndarray:
        key = (team, "received")
        if key not in self._habits:
            usual = np.zeros(SIZE)
            usual[self.columns] = (np.exp(self.meta[:, 1]) - RATE_FLOOR) / 2
            rate = self.state.opponent.received(team, usual, self.now)
            self._habits[key] = np.log(rate + RATE_FLOOR)[self.columns]
        return self._habits[key]

    def _full(self, team: str, kind: str) -> np.ndarray:
        out = np.zeros(SIZE)
        out[self.columns] = np.exp(self.team(team)[:, 0 if kind == "pick" else 1]) - RATE_FLOOR
        return out

    def _flags(self, champions: tuple[str, ...]) -> np.ndarray:
        out = np.zeros(len(self.names))
        for c in champions:
            if c in self.where:
                out[self.where[c]] += 1
        return out

    # --- all --------------------------------------------------------------------------

    def candidates(self, view: DraftView) -> tuple[np.ndarray, np.ndarray]:
        """Feature matrix (k, len(FEATURES)) and the champion indexes of the k legal candidates."""
        idx = np.array([i for i, c in enumerate(self.names) if c not in view.unavailable])
        if len(idx) == 0:
            return np.zeros((0, len(FEATURES))), idx
        meta, team, opp = self.meta, self.team(view.team), self.team(view.opponent)
        rates = np.column_stack([meta[:, :2], team[:, 0], opp[:, 0]])
        phase1 = float(view.step <= PHASE1_LAST_STEP)
        (role, fit), (opp_role, opp_fit) = self.fit(view.team_picks), self.fit(view.opp_picks)
        every = np.arange(len(self.names))
        mine, theirs = self.players(view.team), self.players(view.opponent)
        rare = self.recent_games < RARE_GAMES
        player = [mine[k][role, every] for k in ("excess", "games", "win", "lane", "pool",
                                                 "pocket")]  # fmt: skip
        opp_player = [theirs[k][opp_role, every] for k in ("excess", "games", "win", "lane", "pool",
                                                           "pocket")]  # fmt: skip
        habits = self.habits(view.team, view.opponent, view.kind, view.step, view.slot)
        # The opponent's bans when we ban or pick: what it fears from us
        feared = self.habits(view.opponent, view.team, "ban", view.step, "first")[:, 3]
        x = np.column_stack(
            [
                meta,
                team,
                opp,
                fit,
                opp_fit,
                phase1 * rates,
                self.patch_shift,
                self.patch_block,
                phase1 * self.patch_block[:, -2],
                *player,
                rare * player[1],
                *opp_player,
                self.together(view.team_picks, view.opp_picks),
                self.together(view.opp_picks, view.team_picks),
                habits,
                feared,
                self.received(view.team),
                self.received(view.opponent),
                self._flags(view.team_series_bans),
                self._flags(view.opp_series_bans),
                phase1 * self.flex,
                np.maximum(opp_player[0], 0) * self.patch_presence,
            ]
        )[idx]
        return x, idx
