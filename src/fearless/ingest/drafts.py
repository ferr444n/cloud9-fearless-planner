"""Turn raw feed actions into full 20-step drafts and validate each series with the engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from fearless.draft import DRAFT_ORDER, ActionType, DraftError, DraftSlot, FearlessMode, Series
from fearless.ingest.feed import FeedDrafts, RawDraftAction


class GameStatus(StrEnum):
    OK = "ok"  # draft complete and validated by the engine within its series
    UNVERIFIED = "unverified"  # draft complete, but an earlier game in the series was unusable
    NO_DRAFT = "no_draft"  # the feed has no draft events for this game
    MALFORMED = "malformed"  # actions don't fit the 20-step draft order
    RULE_VIOLATION = "rule_violation"  # the engine rejected the draft


class DraftAlignmentError(ValueError):
    """The observed actions can't be mapped onto the 20-step draft order."""


@dataclass(frozen=True)
class GameMeta:
    """One row of `meta/games.csv` (LoL, first feed session)."""

    series_id: str
    game_id: str
    game_number: int
    patch: str | None
    started_at: str | None
    blue_team_id: str
    red_team_id: str
    winner_team_id: str | None
    valid: bool


@dataclass(frozen=True)
class GameDraft:
    meta: GameMeta
    status: GameStatus
    first_pick_team_id: str | None = None
    steps: tuple[RawDraftAction | None, ...] = ()  # 20 entries when aligned; None = skipped ban
    error: str | None = None


@dataclass
class SeriesDrafts:
    series_id: str
    best_of: int
    games: list[GameDraft] = field(default_factory=list)


def first_drafter(actions: list[RawDraftAction]) -> str:
    """The team holding the first draft slot.

    Taken from the first *pick*: the first action can belong to the other team when the
    first drafter skipped its opening ban.
    """
    for action in actions:
        if action.type is ActionType.PICK:
            return action.team_id
    raise DraftAlignmentError("no picks in draft")


def align(
    actions: list[RawDraftAction], first_team: str, second_team: str
) -> tuple[RawDraftAction | None, ...]:
    """Map observed actions onto DRAFT_ORDER, inserting None where a ban was skipped."""
    steps: list[RawDraftAction | None] = []
    i = 0
    for slot, action_type in DRAFT_ORDER:
        team = first_team if slot is DraftSlot.FIRST else second_team
        nxt = actions[i] if i < len(actions) else None
        if nxt is not None and nxt.type is action_type and nxt.team_id == team:
            steps.append(nxt)
            i += 1
        elif action_type is ActionType.BAN:
            steps.append(None)
        else:
            raise DraftAlignmentError(f"expected {team} to pick at step {len(steps) + 1}")
    if i != len(actions):
        raise DraftAlignmentError(f"{len(actions) - i} actions left over after 20 steps")
    return tuple(steps)


def build_series(feed: FeedDrafts, games: list[GameMeta]) -> SeriesDrafts:
    """Align every game of a series and replay it through the engine under hard Fearless.

    Every multi-game series in the dataset was played under hard Fearless (DEVLOG, Dec 18).
    Once a game is unusable, later games can't be validated (their locks depend on it), so
    they are kept as UNVERIFIED rather than dropped.
    """
    games = sorted(games, key=lambda g: g.game_number)
    best_of = feed.best_of if feed.best_of in (1, 3, 5) else 5
    out = SeriesDrafts(series_id=feed.series_id, best_of=best_of)
    if not games:
        return out

    team_a, team_b = games[0].blue_team_id, games[0].red_team_id
    series: Series | None = Series(team_a, team_b, best_of=best_of, mode=FearlessMode.HARD)

    for meta in games:
        actions = feed.games.get(meta.game_id, [])
        if not actions:
            out.games.append(GameDraft(meta, GameStatus.NO_DRAFT))
            series = None
            continue
        try:
            first = first_drafter(actions)
            second = meta.red_team_id if first == meta.blue_team_id else meta.blue_team_id
            if first not in (meta.blue_team_id, meta.red_team_id):
                raise DraftAlignmentError(f"drafting team {first} is not playing this game")
            steps = align(actions, first, second)
        except DraftAlignmentError as e:
            out.games.append(GameDraft(meta, GameStatus.MALFORMED, error=str(e)))
            series = None
            continue

        if series is None:
            out.games.append(GameDraft(meta, GameStatus.UNVERIFIED, first, steps))
            continue
        try:
            series = series.start_game(meta.blue_team_id, first)
            for step in steps:
                series = series.act(step.champion_name if step else None)
            # A missing winner only matters for later games' locks; any team will do for that.
            series = series.record_result(meta.winner_team_id or team_a)
        except DraftError as e:
            out.games.append(GameDraft(meta, GameStatus.RULE_VIOLATION, first, steps, str(e)))
            series = None
            continue
        out.games.append(GameDraft(meta, GameStatus.OK, first, steps))
    return out
