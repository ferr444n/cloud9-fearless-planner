"""The evidence behind a suggestion: real records, next to what each one is worth in points."""

from __future__ import annotations

from dataclasses import dataclass

from fearless.planner.scorer import Snapshot

MIN_POINTS = 0.05  # smaller effects would show as 0.0


@dataclass(frozen=True)
class Fact:
    text: str
    points: float  # win chance points for the team, against an average pick


def _record(won: int, games: int) -> str:
    return f"won {won} of {games}"


def facts(
    s: Snapshot, team: str, opponent: str, champion: str, reasons: dict[str, float]
) -> list[Fact]:
    """`reasons` are points per feature, as in `Option.reasons`. Strongest effect first.

    The records are plain counts for the season. The points behind them weigh recent games more and
    pull small samples toward 50%, so a 1-0 record counts for little.
    """
    team_id, opp_id = s.team_ids.get(team), s.team_ids.get(opponent)
    season = f"in {s.season}" if s.season else "this season"
    won, games = s.champion_records.get(champion, (0, 0))
    team_won, team_games = s.team_records.get((team_id, champion), (0, 0))
    recent = s.recent_win_rates.get(champion)
    presence = s.champions.get(champion, (0.5, 0.0))[1]
    banned = s.pools.get((opp_id, champion), (0.0, 0.5, 0.0))[2]
    # How a team does with a champion and how often it plays it are one story for a coach
    own = sum(
        reasons.get(k, 0.0) for k in ("team's results with it", "team comfort", "unfamiliar pick")
    )
    found = [
        Fact(
            f"{team} {_record(team_won, team_games)} with it {season}"
            if team_games
            else f"{team} hasn't played it {season}",
            own,
        ),
        Fact(
            # The points follow recent form, which can differ from the whole season
            f"Pro teams win {recent:.0%} with it lately ({won} of {games} {season})"
            if recent is not None and games
            else "Pro teams rarely play it lately",
            reasons.get("champion strength", 0.0),
        ),
        Fact(
            f"Picked or banned in {presence:.0%} of recent games",
            reasons.get("how contested it is", 0.0),
        ),
        Fact(
            f"{opponent} bans it in {banned:.0%} of recent games",
            reasons.get("opponent usually bans it", 0.0),
        ),
    ]
    shown = [Fact(f.text, round(f.points, 1)) for f in found if abs(f.points) >= MIN_POINTS]
    return sorted(shown, key=lambda f: -abs(f.points))
