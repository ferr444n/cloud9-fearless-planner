"""Keep the big table of pick and ban decisions on disk: building it takes about a minute.

The file name is a fingerprint of the data, the settings and the feature code, so a change in any of
them means a new table. Files hold licensed data: they stay next to the warehouse, never committed.
"""

from __future__ import annotations

import hashlib
import pickle
from datetime import datetime
from pathlib import Path

import duckdb

import fearless.features
from fearless.features.state import FeatureConfig
from fearless.models import picks
from fearless.planner import roles

TABLES = ("games", "series", "draft_actions", "player_games", "player_stats", "patch_dates")
KEEP = 2  # about 1 GB each: the normal table and the frozen one of the exam


def fingerprint(con: duckdb.DuckDBPyConnection, config: FeatureConfig, freeze_at) -> str:
    h = hashlib.sha256(repr((config, freeze_at)).encode())
    for t in TABLES:
        h.update(repr(con.execute(f"select count(*), bit_xor(hash({t})) from {t}").fetchone())
                 .encode())  # fmt: skip
    code = sorted(Path(fearless.features.__file__).parent.rglob("*.py"))
    for path in [*code, Path(roles.__file__), Path(picks.__file__)]:
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def decisions(
    con: duckdb.DuckDBPyConnection,
    folder: Path,
    config: FeatureConfig | None = None,
    freeze_at: datetime | None = None,
) -> dict[str, picks.Decisions]:
    config = config or FeatureConfig()
    path = folder / f"decisions-{fingerprint(con, config, freeze_at)}.pkl"
    if path.exists():
        path.touch()
        return pickle.loads(path.read_bytes())  # written by us, on this computer
    out = picks.build_decisions(con, config, freeze_at)
    folder.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(pickle.dumps(out, protocol=5))
    part.replace(path)
    old = sorted(folder.glob("decisions-*.pkl"), key=lambda p: -p.stat().st_mtime)
    for p in old[KEEP:]:
        p.unlink()
    return out
