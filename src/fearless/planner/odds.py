"""Win chance of a draft, pick by pick.

It starts from team strength (Elo) and side. Each pick then moves it by what the draft scorer says
that pick is worth against an average champion the team could have taken at that moment. Bans don't
move it directly: they change what can still be picked.

`fearless-check-draft` tests this number on past games.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from fearless.draft import ActionType, Series
from fearless.planner.scorer import DraftScorer, _sigmoid


@dataclass(frozen=True)
class Pick:
    step: int
    team: str
    champion: str
    available: frozenset[str]  # what the team could have picked, this champion included


@dataclass(frozen=True)
class PickEffect:
    step: int
    team: str
    champion: str
    points: float  # change in OUR win chance, in percentage points
    reasons: dict[str, float]  # label -> points for the team that picked it


@dataclass(frozen=True)
class DraftOdds:
    start: float  # before the draft: team strength and side
    now: float
    log_odds: float  # what the picks so far add for us
    picks: list[PickEffect] = field(default_factory=list)


def draft_odds(
    scorer: DraftScorer, us: str, them: str, side: str, picks: Iterable[Pick]
) -> DraftOdds:
    base = scorer.base_log_odds(us, them, side)
    shift, effects = 0.0, []
    picked: dict[str, list[str]] = {us: [], them: []}
    for p in picks:
        sign, other = (1, them) if p.team == us else (-1, us)
        edge = scorer.pick_edge(p.team, other, p.champion, p.available, picked[p.team])
        before = _sigmoid(base + shift)
        shift += sign * edge.edge
        slope = before * (1 - before) * 100
        effects.append(
            PickEffect(
                step=p.step,
                team=p.team,
                champion=p.champion,
                points=(_sigmoid(base + shift) - before) * 100,
                reasons={k: v * slope for k, v in edge.parts.items()},
            )
        )
        picked[p.team].append(p.champion)
    return DraftOdds(_sigmoid(base), _sigmoid(base + shift), shift, effects)


def series_odds(scorer: DraftScorer, s: Series, us: str) -> DraftOdds | None:
    """Win chance for the draft in progress, or None between games."""
    game = s.current_game
    if game is None:
        return None
    them = s.team_b if us == s.team_a else s.team_a
    names = frozenset(scorer.snapshot.champions)
    free = {t: names - s.locked_for(t) for t in (us, them)}
    picks, used = [], set()
    for step, a in enumerate(game.actions, 1):
        if a.champion is None:
            continue
        if a.type is ActionType.PICK:
            picks.append(Pick(step, a.team, a.champion, free[a.team] - used))
        used.add(a.champion)
    return draft_odds(scorer, us, them, game.side_of(us).value, picks)
