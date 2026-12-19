import pytest

from fearless.draft import (
    DRAFT_ORDER,
    ActionType,
    DraftError,
    DraftSlot,
    FearlessMode,
    Game,
    Series,
    Side,
)

# Placeholder champion ids: real ones will come from the GRID data.
POOL = frozenset(f"champ{i:03d}" for i in range(170))


def play_game(
    series: Series,
    blue: str,
    champs: list[str | None],
    winner: str,
    first_pick: str | None = None,
) -> Series:
    series = series.start_game(blue, first_pick)
    for c in champs:
        series = series.act(c)
    return series.record_result(winner)


def draft_from(prefix: str) -> list[str | None]:
    return [f"{prefix}{i:02d}" for i in range(len(DRAFT_ORDER))]


def picks_of(series: Series, team: str) -> tuple[str, ...]:
    return series.games[-1].picks(team)


def test_draft_order_shape():
    assert len(DRAFT_ORDER) == 20
    assert sum(1 for _, a in DRAFT_ORDER if a is ActionType.PICK) == 10
    assert sum(1 for s, a in DRAFT_ORDER if s is DraftSlot.FIRST and a is ActionType.PICK) == 5
    assert DRAFT_ORDER[0] == (DraftSlot.FIRST, ActionType.BAN)
    assert DRAFT_ORDER[6] == (DraftSlot.FIRST, ActionType.PICK)


def test_hard_fearless_locks_both_teams():
    s = play_game(Series("C9", "TL"), "C9", draft_from("g1_"), "C9")
    c9_pick = picks_of(s, "C9")[0]
    tl_pick = picks_of(s, "TL")[0]
    assert {c9_pick, tl_pick} <= s.locked_for("C9")
    assert {c9_pick, tl_pick} <= s.locked_for("TL")


def test_soft_fearless_locks_only_own_picks():
    s = play_game(Series("C9", "TL", mode=FearlessMode.SOFT), "C9", draft_from("g1_"), "C9")
    c9_pick = picks_of(s, "C9")[0]
    assert c9_pick in s.locked_for("C9")
    assert c9_pick not in s.locked_for("TL")


def test_bans_do_not_carry_over():
    s = play_game(Series("C9", "TL"), "C9", draft_from("g1_"), "C9")
    first_ban = s.games[0].actions[0].champion
    assert first_ban not in s.locked_for("C9")
    assert first_ban not in s.locked_for("TL")


def test_locked_pick_is_rejected_even_after_side_swap():
    s = play_game(Series("C9", "TL"), "C9", draft_from("g1_"), "TL")
    locked = picks_of(s, "TL")[0]
    s = s.start_game("TL")  # TL on blue now
    for _ in range(6):
        s = s.act(None)  # skip all phase-1 bans
    with pytest.raises(DraftError, match="locked"):
        s.act(locked)


def test_champion_cannot_be_used_twice_in_one_game():
    s = Series("C9", "TL").start_game("C9").act("champ001")
    with pytest.raises(DraftError, match="already"):
        s.act("champ001")


def test_pick_requires_champion():
    s = Series("C9", "TL").start_game("C9")
    for _ in range(6):
        s = s.act(None)
    with pytest.raises(DraftError, match="needs a champion"):
        s.act(None)


def test_series_ends_when_a_team_reaches_wins_needed():
    s = Series("C9", "TL", best_of=3)
    s = play_game(s, "C9", draft_from("g1_"), "C9")
    s = play_game(s, "TL", draft_from("g2_"), "C9")
    assert s.winner == "C9"
    with pytest.raises(DraftError, match="over"):
        s.start_game("C9")


def test_available_excludes_locked_and_current_game():
    s = Series("C9", "TL")
    s = play_game(s, "C9", [c for c in sorted(POOL)[:20]], "C9")
    s = s.start_game("TL").act("champ050")
    avail = s.available("C9", POOL)
    assert "champ050" not in avail
    assert not (s.locked_for("C9") & avail)
    assert len(avail) == len(POOL) - 10 - 1  # 10 fearless-locked picks, 1 banned now


def test_state_is_immutable():
    s0 = Series("C9", "TL")
    s1 = s0.start_game("C9")
    assert s0.games == ()
    assert len(s1.games) == 1


# --- First Selection (2026): draft order is independent of side ---------------


def test_first_pick_defaults_to_blue():
    game = Series("C9", "TL").start_game("C9").current_game
    assert game.first_pick_team == "C9"
    assert game.drafter(DraftSlot.FIRST) == "C9"


def test_red_side_can_draft_first():
    s = Series("C9", "TL").start_game("C9", first_pick_team="TL")
    game = s.current_game
    assert game.side_of("TL") is Side.RED
    assert game.drafter(DraftSlot.FIRST) == "TL"
    s = s.act("champ001")  # first ban belongs to TL, the first drafter
    first = s.current_game.actions[0]
    assert first.team == "TL"
    assert first.slot is DraftSlot.FIRST
    assert s.current_game.bans("TL") == ("champ001",)


def test_first_selection_picks_are_attributed_to_the_right_team():
    s = play_game(Series("C9", "TL"), "C9", draft_from("g1_"), "TL", first_pick="TL")
    game = s.games[-1]
    # Step 7 (index 6) is the first pick, made by the first drafter: TL on red side
    assert game.picks("TL")[0] == "g1_06"
    assert game.picks("C9")[0] == "g1_07"
    assert len(game.picks("TL")) == len(game.picks("C9")) == 5


def test_soft_fearless_follows_team_not_side_or_slot():
    s = Series("C9", "TL", mode=FearlessMode.SOFT)
    s = play_game(s, "C9", draft_from("g1_"), "TL", first_pick="TL")
    tl_first_pick = s.games[-1].picks("TL")[0]
    assert tl_first_pick in s.locked_for("TL")
    assert tl_first_pick not in s.locked_for("C9")


def test_first_pick_team_must_be_in_series():
    with pytest.raises(DraftError, match="unknown team"):
        Series("C9", "TL").start_game("C9", first_pick_team="G2")


def test_game_rejects_first_pick_team_not_playing():
    with pytest.raises(DraftError, match="not playing"):
        Game(blue_team="C9", red_team="TL", first_pick_team="G2")


def test_undo_walks_back_every_kind_of_change():
    start = Series("C9", "TL", best_of=3)
    s = start.start_game("C9")
    for i in range(20):
        s = s.act(f"c{i}")
    done = s.record_result("TL")
    assert done.undo() == s  # the result
    assert s.undo().act("c19") == s  # the last pick
    for _ in range(20):
        s = s.undo()
    assert s.undo() == start  # the start of the game
    with pytest.raises(DraftError):
        start.undo()
