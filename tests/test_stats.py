"""Per-player stats from a feed, and dropping a listed substitute. No real data."""

import json
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest
import zstandard

from fearless.draft import ActionType
from fearless.ingest.drafts import GameDraft, GameMeta, GameStatus, SeriesDrafts
from fearless.ingest.feed import RawDraftAction
from fearless.ingest.roles import PlayerGame, starting_five
from fearless.ingest.stats import read_feed_stats

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def event(clock, gold, full=False, cs=0, kills=0, kind="player-purchased-item"):
    player = {"id": "p1", "totalMoneyEarned": gold}
    if full:
        player |= {"kills": kills, "deaths": 1, "killAssistsGiven": 2, "damageDealt": 900.0,
                   "visionScore": 7.5,
                   "unitKills": [{"unitName": "minion", "count": cs},
                                 {"unitName": "neutralMinion", "count": 4},
                                 {"unitName": "ward", "count": 50}]}  # fmt: skip
    game = {"id": "g1", "clock": {"currentSeconds": clock},
            "teams": [{"id": "t1", "players": [player]}]}  # fmt: skip
    return {"type": kind, "includesFullState": full, "seriesState": {"games": [game]}}


def write(path, events, wall=None):
    with zstandard.open(path, "wt", encoding="utf-8") as f:
        for i, e in enumerate(events):
            at = T0 + timedelta(seconds=(wall or {}).get(i, e["seriesState"]["games"][0]["clock"]
                                                         ["currentSeconds"]))  # fmt: skip
            line = {"occurredAt": at.isoformat(), "events": [e]}
            f.write(json.dumps(line, separators=(",", ":")) + "\n")
    return path


def test_stats_at_fifteen_minutes_and_at_the_end(tmp_path):
    feed = write(tmp_path / "f.zst", [
        event(600, 3000, full=True, cs=76),
        event(890, 4800),
        event(905, 5200),
        event(1200, 7000, full=True, cs=136, kills=1),
        event(1800, 11000, full=True, cs=216, kills=4),
        event(1800, 11000, kind="team-won-game"),
    ])  # fmt: skip
    found = read_feed_stats(feed)
    (p,) = found.players
    assert p.gold_15 == 4800  # the last value up to 15:00
    assert p.cs_15 == pytest.approx(110)  # halfway between 80 and 140; wards don't count
    assert (p.kills, p.deaths, p.assists, p.cs, p.gold) == (4, 1, 2, 220, 11000)
    assert found.ended["g1"].startswith("2026-01-01T00:30:00")


def test_a_pause_doesnt_move_the_fifteenth_minute(tmp_path):
    """The game clock counts, not the time of day."""
    events = [event(800, 4000), event(899, 4500), event(901, 4600), event(1300, 7000)]
    feed = write(tmp_path / "f.zst", events, wall={1: 5000, 2: 5002, 3: 5400})
    assert read_feed_stats(feed).players[0].gold_15 == 4500


def test_no_value_at_fifteen_if_the_game_ended_before(tmp_path):
    feed = write(tmp_path / "f.zst", [event(100, 900, full=True), event(700, 3000, full=True)])
    (p,) = read_feed_stats(feed).players
    assert p.gold_15 is None and p.cs_15 is None


def _draft(champions):
    meta = GameMeta("s", "g", 1, None, None, "t", "u", "t", True)
    steps = tuple(RawDraftAction(ActionType.PICK, "t", c, c) for c in champions)
    return [SeriesDrafts("s", 1, [GameDraft(meta, GameStatus.OK, "t", steps)])]


def _player(pid, champion, seen=5):
    return PlayerGame("g", "t", pid, pid, champion, Counter(mid=seen))


@pytest.mark.parametrize("extra", [_player("sub", None), _player("sub", "Zed"),
                                   _player("sub", "E", seen=0)])  # fmt: skip
def test_a_listed_substitute_is_dropped(extra):
    five = [_player(f"p{c}", c) for c in "ABCDE"]
    kept = starting_five([extra, *five], _draft("ABCDE"))
    assert {p.player_id for p in kept} == {"pA", "pB", "pC", "pD", "pE"}


def test_players_stay_when_they_dont_match_the_draft():
    six = [_player(f"p{c}", c) for c in "UVWXYZ"]
    assert len(starting_five(six, _draft("ABCDE"))) == 6  # no guess: the game is left out later


def test_a_confirmed_alias_is_filed_under_the_real_player():
    from fearless.ingest.aliases import real_player
    from fearless.ingest.roles import PlayerGame
    from fearless.ingest.stats import PlayerStats

    seen = real_player(
        [PlayerGame("g", "t", "123346", "LECTest1"), PlayerGame("g", "t", "9", "Caps")]
    )
    assert [(p.player_id, p.player_name) for p in seen] == [("22523", "BrokenBlade"), ("9", "Caps")]
    assert real_player([PlayerStats("g", "t", "123346", kills=3)])[0].player_id == "22523"
