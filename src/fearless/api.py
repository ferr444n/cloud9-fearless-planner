"""HTTP API around the draft engine.

Storage is in memory for now; it will move to Postgres once the data pipeline exists.
"""

from __future__ import annotations

import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fearless.draft import DraftError, FearlessMode, Series

app = FastAPI(title="Fearless Planner", version="0.1.0")
_series: dict[str, Series] = {}


class NewSeries(BaseModel):
    team_a: str
    team_b: str
    best_of: int = Field(5, description="1, 3 or 5")
    mode: FearlessMode = FearlessMode.HARD


class StartGame(BaseModel):
    blue_team: str
    first_pick_team: str | None = Field(
        None, description="Team that drafts first. Defaults to blue (pre-2026 rule)."
    )


class Act(BaseModel):
    champion: str | None = Field(None, description="null skips a ban")


class Result(BaseModel):
    winner: str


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


def _apply(series_id: str, fn) -> dict:
    try:
        _series[series_id] = fn(_get(series_id))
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
    return _apply(series_id, lambda s: s.start_game(body.blue_team, body.first_pick_team))


@app.post("/series/{series_id}/actions")
def act(series_id: str, body: Act) -> dict:
    return _apply(series_id, lambda s: s.act(body.champion))


@app.post("/series/{series_id}/result")
def record_result(series_id: str, body: Result) -> dict:
    return _apply(series_id, lambda s: s.record_result(body.winner))
