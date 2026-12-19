"""What the draft board shows, worked out from the series and the models.

The templates only print this: no draft logic in HTML.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fearless.draft import DRAFT_ORDER, Game, Series
from fearless.planner.predict import PickPredictor, next_step_for
from fearless.planner.roles import MIN_ROLE_SHARE, ROLES
from fearless.planner.scorer import DraftScorer

ROLE_NAMES = {"TOP": "Top", "JUNGLE": "Jungle", "MID": "Mid", "BOT": "Bot", "SUPPORT": "Support"}
OPTIONS_SHOWN = 8
LIKELY_PICKS = 30  # ban ideas come from the opponent's this many most likely next picks

# scorer reason -> (wording when it helps, wording when it hurts); None = not worth saying
_REASONS: dict[str, tuple[str | None, str | None]] = {
    "champion strength": ("strong right now", "weak right now"),
    "how contested it is": (None, "heavily contested"),
    "team's results with it": ("good results with it", "poor results with it"),
    "opponent usually bans it": ("they usually ban it", None),
    "team comfort": ("played often", "rarely played"),
    "unfamiliar pick": (None, None),
}


@dataclass(frozen=True)
class Cell:
    """One of the 20 draft steps."""

    step: int
    side: str  # blue | red
    kind: str  # pick | ban
    champion: str | None
    role: str | None
    state: str  # done | now | next


@dataclass(frozen=True)
class Row:
    """One suggested or predicted champion."""

    champion: str
    role: str | None
    chance: int | None = None  # percent: how likely the team is to do it
    points: float | None = None  # win chance points against an average pick
    note: str = ""


@dataclass(frozen=True)
class Panel:
    title: str
    help: str
    rows: list[Row] = field(default_factory=list)
    clickable: bool = False  # this panel's team and action are on the clock
    empty: str = ""


def version(s: Series) -> str:
    """Changes with every action. Forms send it back, to catch stale pages and double clicks."""
    if not s.games:
        return "0"
    last = s.games[-1]
    return f"{len(s.games)}.{len(last.actions)}.{int(last.winner is not None)}"


def champion_key(name: str) -> str:
    """ "Kai'Sa", "kaisa" and "KAI SA" are the same champion."""
    return "".join(ch for ch in name.casefold() if ch.isalnum())


def find_champion(text: str, names: list[str]) -> str | None:
    """The champion a coach typed: the full name, or the start of it if only one fits."""
    key = champion_key(text)
    if not key:
        return None
    exact = [n for n in names if champion_key(n) == key]
    starts = [n for n in names if champion_key(n).startswith(key)]
    if exact:
        return exact[0]
    return starts[0] if len(starts) == 1 else None


def legal_champions(s: Series, names: list[str]) -> list[str]:
    """Champions worth choosing from now. For a ban: what the opponent could still pick."""
    game = s.current_game
    if game is None or game.next_step is None:
        return []
    slot, action = game.next_step
    team = game.drafter(slot)
    target = team if action.value == "pick" else _other(s, team)
    return sorted(s.available(target, frozenset(names)))


def _other(s: Series, team: str) -> str:
    return s.team_b if team == s.team_a else s.team_a


def draft_cells(game: Game, roles: dict[str, str]) -> list[Cell]:
    cells = []
    for i, (slot, action) in enumerate(DRAFT_ORDER):
        done = i < len(game.actions)
        champion = game.actions[i].champion if done else None
        cells.append(
            Cell(
                step=i + 1,
                side=game.side_of(game.drafter(slot)).value,
                kind=action.value,
                champion=champion,
                role=ROLE_NAMES.get(roles.get(champion, "")) if action.value == "pick" else None,
                state="done" if done else "now" if i == len(game.actions) else "next",
            )
        )
    return cells


def _note(reasons: dict[str, float], moves: dict[str, str]) -> str:
    """The two strongest reasons, good ones first, and any pick that changes role."""
    strongest = []
    for label, points in sorted(reasons.items(), key=lambda kv: -abs(kv[1])):
        text = _REASONS.get(label, (None, None))[0 if points > 0 else 1]
        if text and abs(points) >= 0.2 and len(strongest) < 2:
            strongest.append((points < 0, text))
    parts = [f"but {t}" if bad and i else t for i, (bad, t) in enumerate(sorted(strongest))]
    parts += [f"{champ} moves to {ROLE_NAMES[r].lower()}" for champ, r in moves.items()]
    return ", ".join(parts)


def our_panel(
    s: Series, us: str, scorer: DraftScorer | None, predictor: PickPredictor | None
) -> Panel | None:
    """Our next action: best picks, or the opponent's likely picks when we are banning."""
    game = s.current_game
    upcoming = next_step_for(game, us)
    if upcoming is None:
        return None
    step, kind = upcoming
    on_clock = step == len(game.actions) + 1
    them = _other(s, us)
    if scorer is None:
        return Panel("Suggestions", "", empty="Suggestions need the draft scorer. Train it first.")
    names = frozenset(scorer.snapshot.champions)

    def ranked(team: str, limit: int):
        return scorer.rank(
            team, _other(s, team), s.available(team, names), side=game.side_of(team).value,
            limit=limit, picked=game.picks(team),
        ).options  # fmt: skip

    if kind == "pick":
        rows = [
            Row(o.champion, ROLE_NAMES.get(o.role), points=o.win_points,
                note=_note(o.reasons, o.moves))
            for o in ranked(us, OPTIONS_SHOWN)
        ]  # fmt: skip
        return Panel(
            "Our best picks",
            "Points of win chance against an average pick.",
            rows,
            on_clock,
            "No champion fits our open roles.",
        )
    if predictor is None:
        return Panel("Worth banning", "", empty="Ban ideas need the pick model. Train it first.")
    # A ban is worth the chance they pick the champion times what it gives them.
    likely = predictor.predict(s, them, limit=LIKELY_PICKS, kind="pick")
    value = {o.champion: o for o in ranked(them, 1000)}
    threats = [
        (p.probability * value[p.champion].win_points, p)
        for p in (likely.options if likely else [])
        if p.champion in value and value[p.champion].win_points >= 0.1
    ]
    rows = [
        Row(
            p.champion,
            ROLE_NAMES.get(p.role),
            chance=round(p.probability * 100),
            points=value[p.champion].win_points,
        )
        for _, p in sorted(threats, key=lambda t: -t[0])[:OPTIONS_SHOWN]
    ]
    return Panel(
        "Worth banning",
        "Likely picks that help them: how likely, and the win chance points they gain.",
        rows,
        on_clock,
        "None of their likely picks stands out.",
    )


def their_panel(s: Series, us: str, predictor: PickPredictor | None) -> Panel | None:
    them = _other(s, us)
    if next_step_for(s.current_game, them) is None:
        return None
    if predictor is None:
        return Panel(
            "Their next move", "", empty="Predictions need the pick model. Train it first."
        )
    result = predictor.predict(s, them, limit=OPTIONS_SHOWN)
    help_text = "How likely each one is, from their past drafts and open roles."
    if not result.known_team:
        help_text = "No past games for this team, so this only uses the current meta."
    return Panel(
        f"Their likely next {result.kind}",
        help_text,
        [
            Row(p.champion, ROLE_NAMES.get(p.role), chance=round(p.probability * 100))
            for p in result.options
        ],
        result.on_the_clock,
    )


def board(s: Series, us: str, scorer: DraftScorer | None, predictor: PickPredictor | None) -> dict:
    """Everything the board template needs."""
    them = _other(s, us)
    game = s.current_game
    view = {
        "series": s,
        "us": us,
        "them": them,
        "version": version(s),
        "game_number": len(s.games) if game else len(s.games) + 1,
        "game": game,
        "past": [g for g in s.games if g.winner is not None],
        "can_undo": bool(s.games),
    }
    if game is None:
        return view
    role_model = scorer.snapshot.roles if scorer else None
    roles: dict[str, str] = {}
    if role_model:
        for team in (us, them):
            roles |= role_model.assign(list(game.picks(team)))[0]
    names = sorted(scorer.snapshot.champions) if scorer else []
    legal = legal_champions(s, names)
    view |= {
        "cells": draft_cells(game, roles),
        "win_chance": None,
        "our": our_panel(s, us, scorer, predictor),
        "their": their_panel(s, us, predictor),
        "champions": [
            (c, [r for r in ROLES if role_model and role_model.share(c, r) >= MIN_ROLE_SHARE])
            for c in legal
        ],
        "role_names": ROLE_NAMES,
    }
    if scorer:
        odds = scorer.rank(us, them, set(), side=game.side_of(us).value)
        view["win_chance"] = round(odds.base_win_probability * 100)
    if game.next_step:
        slot, action = game.next_step
        view["turn"] = {"team": game.drafter(slot), "kind": action.value}
    return view
