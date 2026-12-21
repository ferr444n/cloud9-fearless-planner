"""`fearless-ingest`: build the local warehouse from the GRID starter repo.

uv run fearless-ingest                 # uses STL_DATA_DIR or ../stl-hackathon-2026-grid-starter
uv run fearless-ingest --data-dir PATH --out data/warehouse.duckdb
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fearless.ingest import config
from fearless.ingest.aliases import real_player
from fearless.ingest.drafts import GameMeta, SeriesDrafts, build_series
from fearless.ingest.feed import FeedDrafts, read_feed_drafts
from fearless.ingest.roles import PlayerGame, assign_roles, read_feed_players, starting_five
from fearless.ingest.stats import FeedStats, read_feed_stats
from fearless.patches import release_dates


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_games(data_dir: Path) -> dict[str, list[GameMeta]]:
    """LoL games from `meta/games.csv`, first feed session only, grouped by series.

    Only one LoL file has a second session, and it's an invalid fragment (starter README).
    """
    by_series: dict[str, list[GameMeta]] = defaultdict(list)
    for r in _read_csv(data_dir / "meta" / "games.csv"):
        if r["title"] != "lol" or r["session"] != "1":
            continue
        blue, red = (
            (r["team1_id"], r["team2_id"])
            if r["team1_side"] == "blue"
            else (r["team2_id"], r["team1_id"])
        )
        by_series[r["series_id"]].append(
            GameMeta(
                series_id=r["series_id"],
                game_id=r["game_id"],
                game_number=int(r["game_number"]),
                patch=r["patch"] or None,
                started_at=r["started_at"] or None,
                blue_team_id=blue,
                red_team_id=red,
                winner_team_id=r["winner_team_id"] or None,
                valid=r["session_valid"].lower() == "true",
            )
        )
    return by_series


def _scan(args: tuple[str, str]) -> FeedDrafts:
    path, series_id = args
    return read_feed_drafts(Path(path), series_id)


def _scan_players(path: str) -> list[PlayerGame]:
    return read_feed_players(Path(path))


def _scan_stats(path: str) -> FeedStats:
    return read_feed_stats(Path(path))


def run(data_dir: Path, out: Path, workers: int) -> tuple[list[SeriesDrafts], Counter]:
    series_index = _read_csv(data_dir / "lol" / "series.csv")
    games = load_games(data_dir)
    jobs = [(str(data_dir / s["file"]), s["series_id"]) for s in series_index]
    with ProcessPoolExecutor(workers) as pool:
        feeds = list(pool.map(_scan, jobs, chunksize=4))
        observed = [
            p for ps in pool.map(_scan_players, [j[0] for j in jobs], chunksize=4) for p in ps
        ]
        stats = list(pool.map(_scan_stats, [j[0] for j in jobs], chunksize=4))
    observed = real_player(observed)
    for s in stats:
        s.players = real_player(s.players)

    drafts = [build_series(f, games.get(f.series_id, [])) for f in feeds]
    players = assign_roles(starting_five(observed, drafts))
    teams = [
        (r["team_id"], r["name"])
        for r in _read_csv(data_dir / "meta" / "teams.csv")
        if r["title"] == "lol"
    ]
    champions = [
        (r["character_id"], r["name"])
        for r in _read_csv(data_dir / "meta" / "characters.csv")
        if r["title"] == "lol"
    ]

    from fearless.ingest import warehouse  # imported here so `--help` stays fast

    dates = release_dates(config.patches_path().parent / "pages")
    warehouse.write(out, series_index, drafts, teams, champions, players, stats, dates)

    report: Counter = Counter()
    report["series"] = len(drafts)
    report["reversal_events"] = sum(f.reversals for f in feeds)
    for p in players:
        report[f"player_roles_{p.source}"] += 1
    report["player_stats"] = sum(len(s.players) for s in stats)
    report["player_stats_gold_15"] = sum(p.gold_15 is not None for s in stats for p in s.players)
    report["player_stats_cs_15"] = sum(p.cs_15 is not None for s in stats for p in s.players)
    report["patch_dates"] = len(dates)
    for d in drafts:
        report[f"best_of_{d.best_of}"] += 1
        for g in d.games:
            report[f"games_{g.status.value}"] += 1
            report["skipped_bans"] += sum(1 for s in g.steps if s is None)
    return drafts, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fearless-ingest", description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=config.data_dir())
    parser.add_argument("--out", type=Path, default=config.warehouse_path())
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)

    if not (args.data_dir / "lol" / "series.csv").exists():
        print(
            f"GRID data not found at {args.data_dir}. Set STL_DATA_DIR or --data-dir.",
            file=sys.stderr,
        )
        return 2

    start = time.perf_counter()
    _, report = run(args.data_dir, args.out, args.workers)
    print(f"Warehouse written to {args.out} in {time.perf_counter() - start:.1f}s")
    for key in sorted(report):
        print(f"  {key:22} {report[key]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
