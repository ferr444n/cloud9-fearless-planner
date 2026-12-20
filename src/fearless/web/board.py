"""What the draft board shows, worked out from the series and the models.

The web app only displays this: no draft rules or model logic in the browser.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from zlib import crc32

from fearless.assets import image_key
from fearless.draft import DRAFT_ORDER, Game, Series
from fearless.patches import Change, News, news_since, order
from fearless.planner.explain import Fact, facts
from fearless.planner.odds import DraftOdds, series_odds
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
    points: float | None = None  # win chance points this pick gave the team that made it


@dataclass(frozen=True)
class Row:
    """One suggested or predicted champion."""

    champion: str
    role: str | None
    chance: int | None = None  # percent: how likely the team is to do it
    points: float | None = None  # win chance points against an average pick
    note: str = ""
    why: list[Fact] = field(default_factory=list)  # the records behind the points
    news: News | None = None  # changes since the patch our statistics stop at


@dataclass(frozen=True)
class Panel:
    title: str
    help: str
    rows: list[Row] = field(default_factory=list)
    clickable: bool = False  # this panel's team and action are on the clock
    empty: str = ""


def version(s: Series) -> str:
    """Changes with every action. Sent back by the app, to catch stale screens and double clicks."""
    if not s.games:
        return "0"
    last = s.games[-1]
    content = [(g.blue_team, g.first_pick_team, g.winner, [a.champion for a in g.actions])
               for g in s.games]  # fmt: skip
    # The checksum tells an undone and replaced pick from the original
    check = crc32(repr(content).encode())
    return f"{len(s.games)}.{len(last.actions)}.{int(last.winner is not None)}.{check:08x}"


def _other(s: Series, team: str) -> str:
    return s.team_b if team == s.team_a else s.team_a


def draft_cells(
    game: Game, roles: dict[str, str], us: str = "", odds: DraftOdds | None = None
) -> list[Cell]:
    # Effects are from our side; a pick's own points are from the side of the team that made it
    points = (
        {p.step: round(p.points if p.team == us else -p.points, 1) for p in odds.picks}
        if odds
        else {}
    )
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
                points=points.get(i + 1),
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
    s: Series,
    us: str,
    scorer: DraftScorer | None,
    predictor: PickPredictor | None,
    odds: DraftOdds | None = None,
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
            draft_log_odds=(odds.log_odds if team == us else -odds.log_odds) if odds else 0.0,
        ).options  # fmt: skip

    def why(team: str, o) -> list[Fact]:
        return facts(scorer.snapshot, team, _other(s, team), o.champion, o.reasons)

    if kind == "pick":
        rows = [
            Row(o.champion, ROLE_NAMES.get(o.role), points=o.win_points,
                note=_note(o.reasons, o.moves), why=why(us, o))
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
            why=why(them, value[p.champion]),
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


def _status(s: Series) -> str:
    game = s.current_game
    if game is None:
        return "over" if s.winner else "setup"  # setup: choose sides for the next game
    return "result" if game.draft_complete else "draft"


def board(
    s: Series,
    us: str,
    scorer: DraftScorer | None,
    predictor: PickPredictor | None,
    changes: dict[str, dict[str, list[Change]]] | None = None,
) -> dict:
    """Everything the board shows, as JSON-able data."""
    them = _other(s, us)
    game = s.current_game
    view = {
        "version": version(s),
        "status": _status(s),
        "us": us,
        "them": them,
        "best_of": s.best_of,
        "mode": s.mode.value,
        "score": [s.wins(us), s.wins(them)],
        "winner": s.winner,
        "game_number": len(s.games) if game else len(s.games) + 1,
        "can_undo": bool(s.games),
        "past": [
            {"winner": g.winner, "ours": list(g.picks(us)), "theirs": list(g.picks(them))}
            for g in s.games
            if g.winner is not None
        ],
        "sides": None,
        "cells": [],
        "turn": None,
        "win_chance": None,
        "data": None,
        "ours": None,
        "theirs": None,
        "champions": [],
    }
    data_patch = predictor.state.last_patch if predictor else None
    if predictor:
        latest = max(changes, key=order) if changes else None
        view["data"] = {
            "patch": data_patch,
            "until": predictor.state.last_update.date().isoformat(),
            "behind": latest
            if latest and data_patch and order(latest) > order(data_patch)
            else None,
        }
    if game is None:
        return view
    news = news_since(changes or {}, data_patch)

    def with_news(panel: Panel) -> Panel:
        rows = [replace(r, news=news.get(image_key(r.champion))) for r in panel.rows]
        return replace(panel, rows=rows)

    odds = series_odds(scorer, s, us) if scorer else None
    role_model = scorer.snapshot.roles if scorer else None
    roles: dict[str, str] = {}
    if role_model:
        for team in (us, them):
            roles |= role_model.assign(list(game.picks(team)))[0]
    view |= {
        "sides": {"blue": game.blue_team, "red": game.red_team, "first": game.first_pick_team},
        "cells": [asdict(c) for c in draft_cells(game, roles, us, odds)],
    }
    if scorer:
        view["win_chance"] = {
            "before": round(odds.start * 100, 1),
            "now": round(odds.now * 100, 1),
        }
    if game.next_step is None:
        return view
    slot, action = game.next_step
    team = game.drafter(slot)
    ours = our_panel(s, us, scorer, predictor, odds)
    theirs = their_panel(s, us, predictor)
    names = sorted(scorer.snapshot.champions) if scorer else []
    used = game.used_champions()
    # For a ban, "locked" means the opponent can't pick it, so banning it would be wasted.
    locked = s.locked_for(team if action.value == "pick" else _other(s, team))
    return view | {
        "turn": {"team": team, "kind": action.value, "step": len(game.actions) + 1},
        "ours": asdict(with_news(ours)) if ours else None,
        "theirs": asdict(with_news(theirs)) if theirs else None,
        "champions": [
            {
                "name": c,
                "roles": [
                    ROLE_NAMES[r]
                    for r in ROLES
                    if role_model and role_model.share(c, r) >= MIN_ROLE_SHARE
                ],
                "state": "used" if c in used else "locked" if c in locked else "open",
            }
            for c in names
        ],
    }
