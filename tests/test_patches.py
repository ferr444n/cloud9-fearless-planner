from datetime import UTC, datetime, timedelta

import pytest

from fearless.features.state import FeatureState, GameRecord
from fearless.patches import _LINK, direction, game_version, news_since, parse

PAGE = """
<h2 id="patch-patch-highlights">Patch Highlights</h2><h3 class="change-title">Skins</h3>
<h2 id="patch-champions">Champions</h2>
<h3 class="change-title" id="patch-graves"><a href="/graves">Graves</a></h3><p>Too strong.</p>
<h4 class="change-detail-title ability-title"><img src="x.png">Q - End of the Line</h4>
<ul><li><strong>Damage</strong>: 50 / 75 (+65% AD) ⇒ <strong>50 / 75 (+55% AD)</strong></li>
<li>Fixed a bug</li></ul>
<h3 class="change-title" id="patch-kaisa">Kai&#39;Sa</h3>
<ul><li><strong>Cooldown</strong>: 22 / 20 ⇒ <strong>20 / 18.5</strong></li></ul>
<h2 id="patch-items">Items</h2>
<h3 class="change-title">Mejai</h3><ul><li><strong>Cost</strong>: 100 ⇒ 90</li></ul>
"""


def test_reads_only_champion_changes():
    found = parse(PAGE)
    assert list(found) == ["Graves", "Kai'Sa"]
    (graves,) = found["Graves"]
    assert (graves.ability, graves.what, graves.direction) == ("Q - End of the Line", "Damage", -1)
    assert found["Kai'Sa"][0].direction == 1  # a shorter cooldown is a buff


@pytest.mark.parametrize(
    ("what", "before", "after", "expected"),
    [
        ("Base AD", "58", "60", 1),
        ("Mana Cost", "50", "60", -1),
        ("Cooldown Refund", "20%", "30%", 1),
        ("Damage", "80/130/180", "75/120/165", -1),
        ("Damage", "60 / 70", "60 / 70 / 80", 1),
        ("Behavior", "old", "new", 0),
        ("Range", "500", "500", 0),
    ],
)
def test_direction(what, before, after, expected):
    assert direction(what, before, after) == expected


def test_patch_names_match_the_game_data():
    for slug, patch in (
        ("patch-25-s1-1-notes", "15.1"),
        ("patch-2025-s1-3-notes", "15.3"),
        ("patch-25-04-notes", "15.4"),
        ("league-of-legends-patch-26-17-notes", "16.17"),
    ):
        m = _LINK.fullmatch(f"/en-us/news/game-updates/{slug}")
        assert game_version(m.group(1), m.group(2)) == patch


def test_news_only_covers_patches_after_our_data():
    changes = {"16.9": parse(PAGE), "16.10": parse(PAGE)}
    news = news_since(changes, "16.9")
    assert news["graves"].word == "nerfed"
    assert news["graves"].patches == ["16.10"]  # 16.10 comes after 16.9
    assert news["kaisa"].word == "buffed"
    assert news_since(changes, "16.10") == {}
    assert news_since(changes, None) == {}


def test_a_new_patch_starts_from_the_long_run_and_then_takes_over():
    state, t = FeatureState(), datetime(2026, 1, 1, tzinfo=UTC)

    def play(patch: str, champion: str, days: int):
        picks = {"a": (champion,), "b": ("Other",)}
        state.update(
            GameRecord(f"g{days}", f"s{days}", 1, t + timedelta(days=days), patch, "a", "b", "a",
                       "a", picks, {"a": (), "b": ()})
        )  # fmt: skip

    for i in range(40):
        play("16.1", "Old", i)
    now = t + timedelta(days=40)
    assert state.patch_rates("Old", "16.2", now)[0] == pytest.approx(1.0)  # no games on 16.2 yet
    for i in range(40, 60):
        play("16.2", "New", i)
    now = t + timedelta(days=60)
    long_run = state.champion("New", now).pick_rate
    assert state.last_patch == "16.2"
    assert state.patch_rates("New", "16.2", now)[0] > long_run + 0.2
    assert state.patch_rates("Old", "16.2", now)[0] < state.champion("Old", now).pick_rate
