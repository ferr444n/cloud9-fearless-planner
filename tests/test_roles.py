from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest

from fearless.ingest.roles import (
    PlayerGame,
    assign_roles,
    infer_game_roles,
    read_feed_players,
    zone,
)
from ingest_fixtures import game_with_positions, write_feed

START = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
BLUE = [
    ("b-top", "K'Sante", "top", 3000),
    ("b-jg", "Vi", "jungle", 2800),
    ("b-mid", "Azir", "mid", 3200),
    ("b-bot", "Varus", "bot", 3400),
    ("b-sup", "Rell", "bot", 1500),
]
RED = [
    ("r-top", "Gnar", "top", 3000),
    ("r-jg", "Sejuani", "jungle", 2800),
    ("r-mid", "Orianna", "mid", 3200),
    ("r-bot", "Kalista", "bot", 3400),
    ("r-sup", "Rakan", "bot", 1500),
]
EXPECTED = {"top": "TOP", "jg": "JUNGLE", "mid": "MID", "bot": "BOT", "sup": "SUPPORT"}


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (1000, 9000, "top"),
        (6000, 14000, "top"),
        (9000, 1000, "bot"),
        (14000, 6000, "bot"),
        (7000, 7300, "mid"),
        (4000, 8000, "jungle"),
        (500, 500, "base"),
        (14500, 14500, "base"),
    ],
)
def test_zone(x, y, expected):
    assert zone(x, y) == expected


def test_reads_champions_and_roles_from_feed(tmp_path):
    events, times = game_with_positions("g1", {"t-blue": BLUE, "t-red": RED}, START)
    observed = read_feed_players(write_feed(tmp_path / "f.jsonl.zst", events, times))
    assert len(observed) == 10
    by_id = {p.player_id: p for p in observed}
    assert by_id["b-mid"].champion == "Azir"
    assert by_id["b-mid"].player_name == "name-b-mid"
    rows = assign_roles(observed)
    assert {r.player_id: r.role for r in rows} == {
        f"{side}-{k}": v for side in ("b", "r") for k, v in EXPECTED.items()
    }


def test_positions_after_the_laning_window_are_ignored(tmp_path):
    # At 15 minutes everyone groups mid: must not change anything.
    late = {pid: "mid" for pid, *_ in BLUE}
    events, times = game_with_positions("g1", {"t-blue": BLUE, "t-red": RED}, START, late=late)
    rows = assign_roles(read_feed_players(write_feed(tmp_path / "f.jsonl.zst", events, times)))
    assert {r.player_id: r.role for r in rows if r.team_id == "t-blue"}["b-top"] == "TOP"


def _team(game: str, areas: dict[str, str], worth: dict[str, float] | None = None):
    worth = worth or {}
    return [
        PlayerGame(
            game, "t", pid, champion=pid, zones=Counter({area: 10}), net_worth=worth.get(pid, 3000)
        )
        for pid, area in areas.items()
    ]


NORMAL = {"top": "top", "jg": "jungle", "mid": "mid", "bot": "bot", "sup": "bot"}
SWAPPED = {"top": "bot", "jg": "jungle", "mid": "mid", "bot": "top", "sup": "top"}  # lane swap


def test_bot_and_support_split_by_gold():
    roles = infer_game_roles(_team("g", NORMAL, {"bot": 3500, "sup": 1500}))
    assert roles == {"top": "TOP", "jg": "JUNGLE", "mid": "MID", "bot": "BOT", "sup": "SUPPORT"}


def test_incomplete_team_has_no_game_roles():
    assert infer_game_roles(_team("g", {k: v for k, v in NORMAL.items() if k != "sup"})) is None


def test_lane_swap_is_fixed_by_the_players_usual_role():
    worth = {"bot": 3500, "sup": 1500, "top": 3000}
    observed = [p for g in ("g1", "g2", "g3") for p in _team(g, NORMAL, worth)]
    observed += _team("g4", SWAPPED, worth)
    rows = {(r.game_id, r.player_id): r for r in assign_roles(observed)}
    swapped_bot = rows[("g4", "bot")]
    assert swapped_bot.game_role == "TOP"  # positions alone say top...
    assert swapped_bot.role == "BOT"  # ...but this player always plays bot
    assert swapped_bot.source == "player"
    assert rows[("g4", "top")].role == "TOP"


def test_conflicting_usual_roles_fall_back_to_the_game():
    # Two players who usually play mid end up on one team: keep this game's own guess.
    worth = {"bot": 3500, "sup": 1500, "u-bot": 3500, "u-sup": 1500}
    other = {"u-top": "top", "u-jg": "jungle", "mid2": "mid", "u-bot": "bot", "u-sup": "bot"}
    observed = [p for g in ("g1", "g2") for p in _team(g, NORMAL, worth)]
    observed += [p for g in ("g3", "g4") for p in _team(g, other, worth)]
    g5 = {"mid2": "top", "jg": "jungle", "mid": "mid", "bot": "bot", "sup": "bot"}
    observed += _team("g5", g5, worth)
    rows = {(r.game_id, r.player_id): r for r in assign_roles(observed)}
    assert rows[("g5", "mid2")].source == "game"
    assert rows[("g5", "mid2")].role == "TOP"
    assert rows[("g5", "mid")].role == "MID"
    assert rows[("g3", "mid2")].role == "MID"


def test_unknown_when_no_positions():
    rows = assign_roles([PlayerGame("g", "t", f"p{i}") for i in range(5)])
    assert {r.source for r in rows} == {"unknown"}
    assert {r.role for r in rows} == {None}


def test_window_boundaries_use_game_start(tmp_path):
    # Two games in one feed: positions of game 1 must not leak into game 2's window.
    e1, t1 = game_with_positions("g1", {"t-blue": BLUE, "t-red": RED}, START)
    e2, t2 = game_with_positions("g2", {"t-blue": BLUE, "t-red": RED}, START + timedelta(hours=1))
    observed = read_feed_players(write_feed(tmp_path / "f.jsonl.zst", e1 + e2, t1 + t2))
    assert {p.game_id for p in observed} == {"g1", "g2"}
    assert all(sum(p.zones.values()) == 3 for p in observed)
