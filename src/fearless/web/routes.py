"""Coach pages. Every action is a plain form post, then a redirect back to the board."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from fearless.draft import DraftError, Series
from fearless.planner.predict import PickPredictor
from fearless.planner.scorer import DraftScorer
from fearless.web import board as view

HERE = Path(__file__).parent
# No script source at all: the browser itself refuses to run JavaScript on these pages.
CSP = (
    "default-src 'none'; style-src 'self'; font-src 'self'; img-src 'self'; "
    "form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
)
Us = Literal["a", "b"]


def mount_web(
    app: FastAPI,
    store: dict[str, Series],
    scorer: Callable[[], DraftScorer],
    predictor: Callable[[], PickPredictor],
) -> None:
    templates = Jinja2Templates(directory=HERE / "templates")
    router = APIRouter(include_in_schema=False)

    def optional(load: Callable):
        """The board still works without trained models, only without suggestions."""
        try:
            return load()
        except OSError:
            return None

    def page(request: Request, name: str, context: dict, status: int = 200) -> HTMLResponse:
        return templates.TemplateResponse(
            request, name, context, status_code=status,
            headers={"Content-Security-Policy": CSP, "Cache-Control": "no-store"},
        )  # fmt: skip

    def team_names() -> list[str]:
        loaded = optional(scorer)
        return sorted(loaded.snapshot.team_ids, key=str.casefold) if loaded else []

    def home_page(
        request: Request, error: str = "", form: dict | None = None, status: int = 422
    ) -> HTMLResponse:
        context = {
            "teams": team_names(),
            "recent": list(reversed(store.items()))[:10],
            "error": error,
            "form": form or {},
        }
        return page(request, "home.html", context, status if error else 200)

    def missing(request: Request) -> HTMLResponse:
        message = "That series is gone. Series are kept only until the server restarts."
        return home_page(request, message, status=404)

    def board_page(
        request: Request, series_id: str, us: Us, error: str = "", status: int = 200
    ) -> HTMLResponse:
        s = store[series_id]
        team = s.team_a if us == "a" else s.team_b
        context = view.board(s, team, optional(scorer), optional(predictor))
        context |= {"id": series_id, "us_key": us, "error": error}
        return page(request, "board.html", context, status)

    def change(
        request: Request, series_id: str, us: Us, at: str, update: Callable[[Series], Series]
    ):
        if series_id not in store:
            return missing(request)
        s = store[series_id]
        if at != view.version(s):
            message = "The draft had already moved on, so nothing was changed. This is the latest."
            return board_page(request, series_id, us, message, 409)
        try:
            store[series_id] = update(s)
        except DraftError as e:
            text = str(e)
            return board_page(request, series_id, us, text[:1].upper() + text[1:] + ".", 422)
        return RedirectResponse(f"/board/{series_id}?us={us}", status_code=303)

    @router.get("/")
    def home(request: Request) -> HTMLResponse:
        return home_page(request)

    @router.post("/board")
    def create(
        request: Request,
        team: Annotated[str, Form()] = "",
        opponent: Annotated[str, Form()] = "",
        best_of: Annotated[int, Form()] = 3,
    ):
        team, opponent = team.strip(), opponent.strip()
        form = {"team": team, "opponent": opponent, "best_of": best_of}
        known = team_names()
        if not team or not opponent or (known and not {team, opponent} <= set(known)):
            return home_page(request, "Choose both teams from the list.", form)
        if team == opponent:
            return home_page(request, "Choose two different teams.", form)
        try:
            s = Series(team, opponent, best_of=best_of)
        except DraftError as e:
            return home_page(request, f"{e}.", form)
        series_id = uuid.uuid4().hex[:12]
        store[series_id] = s
        return RedirectResponse(f"/board/{series_id}?us=a", status_code=303)

    @router.get("/board/{series_id}")
    def show(request: Request, series_id: str, us: Us = "a") -> HTMLResponse:
        return board_page(request, series_id, us) if series_id in store else missing(request)

    @router.post("/board/{series_id}/game")
    def start_game(
        request: Request,
        series_id: str,
        at: Annotated[str, Form()],
        blue: Annotated[Us, Form()],
        first: Annotated[Us, Form()],
        us: Us = "a",
    ):
        def update(s: Series) -> Series:
            teams = {"a": s.team_a, "b": s.team_b}
            return s.start_game(teams[blue], teams[first])

        return change(request, series_id, us, at, update)

    @router.post("/board/{series_id}/act")
    def act(
        request: Request,
        series_id: str,
        at: Annotated[str, Form()],
        champion: Annotated[str, Form()] = "",
        skip: Annotated[bool, Form()] = False,
        us: Us = "a",
    ):
        def update(s: Series) -> Series:
            if skip:
                return s.act(None)
            text = champion.strip()
            if not text:
                raise DraftError("type a champion name, or click one")
            loaded = optional(scorer)
            if loaded is None:  # no champion list: trust what was typed
                return s.act(text)
            everyone = sorted(loaded.snapshot.champions)
            # A short name may only be unique among the champions still available.
            found = view.find_champion(text, view.legal_champions(s, everyone))
            found = found or view.find_champion(text, everyone)
            if found is None:
                raise DraftError(f'no single champion matches "{text[:40]}"')
            return s.act(found)

        return change(request, series_id, us, at, update)

    @router.post("/board/{series_id}/result")
    def result(
        request: Request,
        series_id: str,
        at: Annotated[str, Form()],
        winner: Annotated[Us, Form()],
        us: Us = "a",
    ):
        return change(
            request, series_id, us, at,
            lambda s: s.record_result(s.team_a if winner == "a" else s.team_b),
        )  # fmt: skip

    @router.post("/board/{series_id}/undo")
    def undo(request: Request, series_id: str, at: Annotated[str, Form()], us: Us = "a"):
        return change(request, series_id, us, at, lambda s: s.undo())

    app.include_router(router)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
