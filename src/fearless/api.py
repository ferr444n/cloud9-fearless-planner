"""HTTP API around the draft engine.

Storage is in memory for now; it will move to Postgres once the data pipeline exists.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from enum import StrEnum
from functools import cache

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from fearless.draft import DraftError, FearlessMode, Series
from fearless.ingest import config
from fearless.planner.odds import series_odds
from fearless.planner.predict import PickPredictor
from fearless.planner.scorer import DraftScorer
from fearless.web.board import version
from fearless.web.routes import mount_web


class Role(StrEnum):
    TOP = "TOP"
    JUNGLE = "JUNGLE"
    MID = "MID"
    BOT = "BOT"
    SUPPORT = "SUPPORT"


app = FastAPI(title="Fearless Planner", version="0.1.0")
_series: dict[str, Series] = {}
_lineups: dict[str, dict[str, dict[str, str]]] = {}  # series -> team -> role -> player changed


class NewSeries(BaseModel):
    team_a: str
    team_b: str
    best_of: int = Field(5, description="1, 3 or 5")
    mode: FearlessMode = FearlessMode.HARD


class Change(BaseModel):
    at: str | None = Field(
        None,
        description="The board version this was decided on. If it's outdated, nothing changes.",
    )


class StartGame(Change):
    blue_team: str
    first_pick_team: str | None = Field(
        None, description="Team that drafts first. Defaults to blue (pre-2026 rule)."
    )


class Act(Change):
    champion: str | None = Field(None, description="null skips a ban")


class Result(Change):
    winner: str


class Player(Change):
    team: str
    role: Role
    player: str = Field(description="player ID, from the board's list for the role")


def _view(series_id: str, s: Series) -> dict:
    game = s.current_game
    next_step = game.next_step if game else None
    return {
        "id": series_id,
        "team_a": s.team_a,
        "team_b": s.team_b,
        "best_of": s.best_of,
        "mode": s.mode,
        "score": {s.team_a: s.wins(s.team_a), s.team_b: s.wins(s.team_b)},
        "winner": s.winner,
        "games": [
            {
                "blue_team": g.blue_team,
                "red_team": g.red_team,
                "first_pick_team": g.first_pick_team,
                "actions": [
                    {
                        "team": a.team,
                        "side": g.side_of(a.team),
                        "slot": a.slot,
                        "type": a.type,
                        "champion": a.champion,
                    }
                    for a in g.actions
                ],
                "winner": g.winner,
            }
            for g in s.games
        ],
        "next": (
            {
                "team": game.drafter(next_step[0]),
                "side": game.side_of(game.drafter(next_step[0])),
                "slot": next_step[0],
                "type": next_step[1],
            }
            if game and next_step
            else None
        ),
        "locked": {t: sorted(s.locked_for(t)) for t in (s.team_a, s.team_b)},
    }


def _get(series_id: str) -> Series:
    try:
        return _series[series_id]
    except KeyError:
        raise HTTPException(404, "series not found") from None


def _fresh(series_id: str, at: str | None) -> Series:
    """The series, unless the caller decided on a board that's out of date."""
    s = _get(series_id)
    if at is not None and at != version(s, _lineups.get(series_id)):
        raise HTTPException(409, "The draft had already moved on, so nothing was changed.")
    return s


def _apply(series_id: str, fn, at: str | None = None) -> dict:
    s = _fresh(series_id, at)
    try:
        _series[series_id] = fn(s)
    except DraftError as e:
        raise HTTPException(422, str(e)) from e
    return _view(series_id, _series[series_id])


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/series", status_code=201)
def create_series(body: NewSeries) -> dict:
    try:
        s = Series(body.team_a, body.team_b, best_of=body.best_of, mode=body.mode)
    except DraftError as e:
        raise HTTPException(422, str(e)) from e
    series_id = uuid.uuid4().hex[:12]
    _series[series_id] = s
    return _view(series_id, s)


@app.get("/series/{series_id}")
def get_series(series_id: str) -> dict:
    return _view(series_id, _get(series_id))


@app.post("/series/{series_id}/games")
def start_game(series_id: str, body: StartGame) -> dict:
    return _apply(series_id, lambda s: s.start_game(body.blue_team, body.first_pick_team), body.at)


@app.post("/series/{series_id}/actions")
def act(series_id: str, body: Act) -> dict:
    return _apply(series_id, lambda s: s.act(body.champion), body.at)


@app.post("/series/{series_id}/result")
def record_result(series_id: str, body: Result) -> dict:
    return _apply(series_id, lambda s: s.record_result(body.winner), body.at)


@app.post("/series/{series_id}/undo")
def undo(series_id: str, body: Change | None = None) -> dict:
    """Take back the last result, pick, ban or game start."""
    return _apply(series_id, lambda s: s.undo(), body.at if body else None)


@cache
def get_scorer() -> DraftScorer:
    """Load the draft scorer once (after fearless-ingest, -features and -train-win)."""
    return DraftScorer.from_files(config.scorer_path(), config.warehouse_path())


def _scorer() -> DraftScorer:
    try:
        return get_scorer()
    except (FileNotFoundError, OSError) as e:
        raise HTTPException(
            503,
            "draft scorer not available: run fearless-ingest, fearless-features and "
            "fearless-train-win first",
        ) from e


@app.get("/teams")
def teams() -> list[dict]:
    """Teams known to the scorer, strongest first: use these names when creating a series."""
    snap = _scorer().snapshot
    rows = [{"name": n, "elo": round(snap.elo.get(t, 1500.0))} for n, t in snap.team_ids.items()]
    return sorted(rows, key=lambda r: (-r["elo"], r["name"]))


@app.get("/series/{series_id}/recommendations")
def recommendations(
    series_id: str,
    team: str,
    limit: int = Query(10, ge=1, le=200),
    role: Role | None = None,
) -> dict:
    """Rank the champions `team` can legally pick now, by how much each tilts its win chance.

    Only champions that fit a role the team still has open are suggested; `role` narrows that.
    """
    s = _get(series_id)
    if team not in (s.team_a, s.team_b):
        raise HTTPException(422, f"unknown team {team!r}")
    scorer = _scorer()
    opponent = s.team_b if team == s.team_a else s.team_a
    game = s.current_game
    side = game.side_of(team).value if game else None
    picked = list(game.picks(team)) if game else []
    candidates = s.available(team, frozenset(scorer.snapshot.champions))
    odds = series_odds(scorer, s, team)
    result = scorer.rank(
        team, opponent, candidates, side=side, limit=limit, picked=picked,
        role=role.value if role else None, draft_log_odds=odds.log_odds if odds else 0.0,
    )  # fmt: skip
    now = odds.now if odds else result.base_win_probability
    return asdict(result) | {"win_probability_now": round(now, 3)}


@cache
def get_predictor() -> PickPredictor:
    """Load the pick/ban model once (after fearless-ingest, -features and -train-picks)."""
    return PickPredictor.from_files(config.pick_model_path(), config.warehouse_path())


def _predictor() -> PickPredictor:
    try:
        return get_predictor()
    except (FileNotFoundError, OSError) as e:
        raise HTTPException(
            503,
            "pick model not available: run fearless-ingest, fearless-features and "
            "fearless-train-picks first",
        ) from e


@app.get("/series/{series_id}/predictions")
def predictions(series_id: str, team: str, limit: int = Query(10, ge=1, le=200)) -> dict:
    """What `team` is likely to pick or ban at its next step (usually asked about the opponent)."""
    s = _get(series_id)
    if team not in (s.team_a, s.team_b):
        raise HTTPException(422, f"unknown team {team!r}")
    if s.current_game is None:
        raise HTTPException(409, "no game in progress")
    result = _predictor().predict(s, team, limit=limit)
    if result is None:
        raise HTTPException(409, f"{team} has no picks or bans left in this game")
    return asdict(result)


@app.post("/series/{series_id}/lineup")
def change_player(series_id: str, body: Player) -> dict:
    """Say who plays a role in this series, when it isn't the team's last lineup."""
    s = _fresh(series_id, body.at)
    if body.team not in (s.team_a, s.team_b):
        raise HTTPException(422, f"unknown team {body.team!r}")
    if body.player not in _predictor().state.player.in_role(body.role.value):
        raise HTTPException(422, "We have no games for that player in that role.")
    team = _lineups.setdefault(series_id, {}).setdefault(body.team, {})
    team[body.role.value] = body.player
    return {"team": body.team, "changed": team}


# The coach board. Lambdas, so the models load on first use and tests can replace them.
mount_web(
    app, _series, scorer=lambda: get_scorer(), predictor=lambda: get_predictor(), lineups=_lineups
)
