import duckdb
import pytest

from fearless.draft import ActionType
from fearless.ingest.__main__ import main
from fearless.ingest.drafts import (
    DraftAlignmentError,
    GameMeta,
    GameStatus,
    align,
    build_series,
    first_drafter,
)
from fearless.ingest.feed import FeedDrafts, RawDraftAction, parse_best_of, read_feed_drafts
from ingest_fixtures import (
    draft_event,
    full_draft,
    full_state_event,
    other_event,
    write_csv,
    write_feed,
)

BLUE, RED = "100", "200"


def meta(game_id: str, n: int, blue=BLUE, red=RED, winner=BLUE) -> GameMeta:
    return GameMeta("s1", game_id, n, "16.1", "2026-01-20T18:00:00Z", blue, red, winner, True)


def raw(feed_events) -> list[RawDraftAction]:
    return [
        RawDraftAction(
            ActionType(e["type"].split("-")[1].replace("picked", "pick").replace("banned", "ban")),
            e["actor"]["id"],
            e["target"]["id"],
            e["target"]["state"]["name"],
        )
        for e in feed_events
    ]


# --- feed reading -------------------------------------------------------------


def test_reads_drafts_per_game_and_ignores_other_events(tmp_path):
    events = [full_state_event(3), other_event("g1"), *full_draft("g1", BLUE, RED, "a")]
    feed = read_feed_drafts(write_feed(tmp_path / "f.jsonl.zst", events), "s1")
    assert feed.best_of == 3
    assert list(feed.games) == ["g1"]
    assert len(feed.games["g1"]) == 20
    assert feed.games["g1"][0] == RawDraftAction(ActionType.BAN, BLUE, "id-a00", "a00")


def test_reversal_removes_the_undone_action(tmp_path):
    events = [
        draft_event("ban", BLUE, "Olaf", "g1"),
        draft_event("ban", BLUE, "Olaf", "g1", undo=True),
        draft_event("ban", BLUE, "Vi", "g1"),
    ]
    feed = read_feed_drafts(write_feed(tmp_path / "f.jsonl.zst", events), "s1")
    assert [a.champion_name for a in feed.games["g1"]] == ["Vi"]
    assert feed.reversals == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [("best-of-5", 5), ({"type": "best-of-3", "id": "7"}, 3), ("Bo1", 1), ("unknown", None)],
)
def test_parse_best_of(value, expected):
    assert parse_best_of(value) == expected


# --- draft alignment ----------------------------------------------------------


def test_align_complete_draft():
    steps = align(raw(full_draft("g1", BLUE, RED, "a")), BLUE, RED)
    assert len(steps) == 20 and None not in steps


def test_align_inserts_skipped_bans():
    steps = align(raw(full_draft("g1", BLUE, RED, "a", skip={2, 14})), BLUE, RED)
    assert steps[2] is None and steps[14] is None
    assert sum(s is None for s in steps) == 2


def test_first_drafter_comes_from_first_pick_not_first_action():
    # The first drafter (RED here, First Selection) skipped its opening ban,
    # so the first observed action is BLUE's ban.
    actions = raw(full_draft("g1", RED, BLUE, "a", skip={0}))
    assert actions[0].team_id == BLUE
    assert first_drafter(actions) == RED
    assert align(actions, RED, BLUE)[0] is None


def test_align_rejects_missing_pick():
    with pytest.raises(DraftAlignmentError, match="pick at step 7"):
        align(raw(full_draft("g1", BLUE, RED, "a", skip={6})), BLUE, RED)


# --- series validation --------------------------------------------------------


def feed_of(*games: tuple[str, list[dict]], best_of=3) -> FeedDrafts:
    return FeedDrafts("s1", best_of, {gid: raw(events) for gid, events in games})


def test_valid_series_with_first_selection():
    feed = feed_of(
        ("g1", full_draft("g1", BLUE, RED, "a")),
        ("g2", full_draft("g2", RED, BLUE, "b")),  # sides kept, RED drafts first
    )
    out = build_series(feed, [meta("g1", 1), meta("g2", 2)])
    assert [g.status for g in out.games] == [GameStatus.OK, GameStatus.OK]
    assert out.games[1].first_pick_team_id == RED


def test_repeated_pick_is_a_fearless_violation():
    g2 = full_draft("g2", BLUE, RED, "b")
    g2[6] = draft_event("pick", BLUE, "a06", "g2")  # a06 was picked in game 1
    out = build_series(
        feed_of(("g1", full_draft("g1", BLUE, RED, "a")), ("g2", g2)),
        [meta("g1", 1), meta("g2", 2)],
    )
    assert out.games[1].status is GameStatus.RULE_VIOLATION
    assert "locked" in out.games[1].error


def test_games_after_a_broken_game_are_unverified():
    feed = feed_of(("g2", full_draft("g2", BLUE, RED, "b")))  # no draft for g1
    out = build_series(feed, [meta("g1", 1), meta("g2", 2)])
    assert [g.status for g in out.games] == [GameStatus.NO_DRAFT, GameStatus.UNVERIFIED]


# --- end to end ---------------------------------------------------------------


def test_cli_builds_warehouse(tmp_path):
    data = tmp_path / "data-repo"
    write_feed(
        data / "lol" / "events_s1_grid.jsonl.zst",
        [full_state_event(3), *full_draft("g1", BLUE, RED, "a", skip={4})],
    )
    write_csv(
        data / "lol" / "series.csv",
        [
            {
                "series_id": "s1",
                "event": "LEC - Test",
                "stage": "Playoffs",
                "scheduled_start": "2026-01-20T18:00:00Z",
                "teams": "T1 vs T2",
                "file": "lol/events_s1_grid.jsonl.zst",
            }
        ],
    )
    write_csv(
        data / "meta" / "games.csv",
        [
            {
                "title": "lol",
                "series_id": "s1",
                "game_id": "g1",
                "game_number": "1",
                "map": "",
                "patch": "16.1",
                "started_at": "2026-01-20T18:05:00Z",
                "finished": "True",
                "winner_team_id": RED,
                "team1_id": BLUE,
                "team1_name": "T1",
                "team1_side": "blue",
                "team1_score": "0",
                "team2_id": RED,
                "team2_name": "T2",
                "team2_side": "red",
                "team2_score": "1",
                "session": "1",
                "session_valid": "True",
            }
        ],
    )
    write_csv(data / "meta" / "teams.csv", [{"title": "lol", "team_id": BLUE, "name": "T1"}])
    write_csv(
        data / "meta" / "characters.csv",
        [{"title": "lol", "character_id": "id-a06", "name": "a06", "games_played": "1"}],
    )

    out = tmp_path / "wh.duckdb"
    assert main(["--data-dir", str(data), "--out", str(out), "--workers", "1"]) == 0

    con = duckdb.connect(str(out), read_only=True)
    assert con.execute("select status, first_pick_team_id from games").fetchall() == [("ok", BLUE)]
    assert con.execute("select count(*), count(champion_id) from draft_actions").fetchone() == (
        20,
        19,
    )
    assert con.execute("select best_of from series").fetchone() == (3,)


def test_cli_reports_missing_data(tmp_path, capsys):
    assert main(["--data-dir", str(tmp_path / "nope"), "--out", str(tmp_path / "x.duckdb")]) == 2
    assert "not found" in capsys.readouterr().err
