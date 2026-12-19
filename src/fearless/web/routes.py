"""Serve the board's data, the images and the built web app."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse

from fearless.draft import Series
from fearless.ingest import config
from fearless.planner.predict import PickPredictor
from fearless.planner.scorer import DraftScorer
from fearless.web.board import board, version

# Everything comes from this server: no outside scripts, styles, fonts, images or requests.
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
    "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
)
FILE_NAME = re.compile(r"[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*")


def mount_web(
    app: FastAPI,
    store: dict[str, Series],
    scorer: Callable[[], DraftScorer],
    predictor: Callable[[], PickPredictor],
) -> None:
    router = APIRouter()

    def optional(load: Callable):
        """The board still works without trained models, only without suggestions."""
        try:
            return load()
        except OSError:
            return None

    def draft_check() -> dict | None:
        """How the draft win chance did on past games, for the board to say so."""
        try:
            result = json.loads(config.draft_check_path().read_text())
        except OSError:
            return None
        return {"games": result["games"], "proven": result["log_loss_gain_95"][0] > 0}

    def file_in(folder: Path, name: str, cache: str) -> FileResponse:
        path = folder / name
        if not FILE_NAME.fullmatch(name) or not path.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(path, headers={"Cache-Control": cache})

    @router.get("/series")
    def recent_series() -> list[dict]:
        """The latest series, newest first."""
        return [
            {
                "id": series_id,
                "team_a": s.team_a,
                "team_b": s.team_b,
                "best_of": s.best_of,
                "score": [s.wins(s.team_a), s.wins(s.team_b)],
                "winner": s.winner,
            }
            for series_id, s in list(reversed(store.items()))[:10]
        ]

    @router.get("/series/{series_id}/board")
    def show_board(series_id: str, us: Literal["a", "b"] = "a") -> dict:
        """Everything the coach board shows, from one team's point of view (a or b)."""
        if series_id not in store:
            raise HTTPException(404, "series not found")
        s = store[series_id]
        team = s.team_a if us == "a" else s.team_b
        return board(s, team, optional(scorer), optional(predictor)) | {"check": draft_check()}

    @router.get("/series/{series_id}/version")
    def board_version(series_id: str) -> dict:
        """Cheap to ask often: open boards use it to notice changes made on another screen."""
        if series_id not in store:
            raise HTTPException(404, "series not found")
        return {"version": version(store[series_id])}

    @router.get("/images")
    def image_list() -> dict:
        """Images that were downloaded: champions by simplified name, and event logos."""
        try:
            return json.loads((config.images_dir() / "manifest.json").read_text())
        except OSError:
            return {"champions": {}, "event": {}}

    @router.get("/images/{kind}/{name}", include_in_schema=False)
    def image(kind: Literal["champions", "event"], name: str) -> FileResponse:
        return file_in(config.images_dir() / kind, name, "public, max-age=86400")

    @router.get("/static/{name}", include_in_schema=False)
    def static(name: str) -> FileResponse:
        # Vite puts a content hash in these names, so they never change
        return file_in(config.web_dir() / "static", name, "public, max-age=31536000, immutable")

    @router.get("/icon.svg", include_in_schema=False)
    def icon() -> FileResponse:
        return file_in(config.web_dir(), "icon.svg", "public, max-age=86400")

    @router.get("/", include_in_schema=False)
    @router.get("/board/{series_id}", include_in_schema=False)
    def web_app(series_id: str = ""):
        index = config.web_dir() / "index.html"
        if not index.is_file():
            return PlainTextResponse(
                "The web app isn't built yet. Run: cd web && npm ci && npm run build",
                status_code=503,
            )
        headers = {"Content-Security-Policy": CSP, "Cache-Control": "no-cache"}
        return FileResponse(index, headers=headers)

    app.include_router(router)
