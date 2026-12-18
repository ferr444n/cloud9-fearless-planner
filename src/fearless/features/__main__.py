"""`fearless-features`: build feature tables in the warehouse (run `fearless-ingest` first).

uv run fearless-features
uv run fearless-features --warehouse data/warehouse.duckdb --champion-half-life 45
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb

from fearless.features.build import build
from fearless.features.state import FeatureConfig
from fearless.ingest import config


def main(argv: list[str] | None = None) -> int:
    defaults = FeatureConfig()
    parser = argparse.ArgumentParser(prog="fearless-features", description=__doc__.split("\n")[0])
    parser.add_argument("--warehouse", type=Path, default=config.warehouse_path())
    parser.add_argument(
        "--champion-half-life", type=float, default=defaults.champion_half_life_days
    )
    parser.add_argument("--team-half-life", type=float, default=defaults.team_half_life_days)
    parser.add_argument("--prior-games", type=float, default=defaults.prior_games)
    parser.add_argument("--elo-k", type=float, default=defaults.elo_k)
    args = parser.parse_args(argv)

    if not args.warehouse.exists():
        print(f"No warehouse at {args.warehouse}. Run `fearless-ingest` first.", file=sys.stderr)
        return 2
    cfg = FeatureConfig(
        champion_half_life_days=args.champion_half_life,
        team_half_life_days=args.team_half_life,
        prior_games=args.prior_games,
        elo_k=args.elo_k,
    )
    start = time.perf_counter()
    with duckdb.connect(str(args.warehouse)) as con:
        report = build(con, cfg)
        counts = {
            t: con.execute(f"select count(*) from {t}").fetchone()[0]
            for t in ("game_features", "pick_features", "champion_snapshot", "team_snapshot",
                      "team_pool_snapshot")
        }  # fmt: skip
    print(f"Features written to {args.warehouse} in {time.perf_counter() - start:.1f}s")
    for table, n in counts.items():
        print(f"  {table:20} {n} rows")
    print(f"Elo as a win predictor ({report.games} games where both teams had 10+ prior games):")
    print(f"  log loss {report.log_loss:.4f} (coin flip {report.baseline_log_loss:.4f}), "
          f"accuracy {report.accuracy:.1%}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
