import pytest

from fearless.draft import DRAFT_ORDER, ActionType, DraftError, FearlessMode, Series, Side

# Placeholder champion ids: real ones will come from the GRID data.
POOL = frozenset(f"champ{i:03d}" for i in range(170))


def play_game(series: Series, blue: str, champs: list[str | None], winner: str) -> Series:
    series = series.start_game(blue)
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
    assert sum(1 for s, a in DRAFT_ORDER if s is Side.BLUE and a is ActionType.PICK) == 5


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
