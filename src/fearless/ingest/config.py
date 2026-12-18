"""Where the data comes from and where the warehouse goes."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_REPO_NAME = "stl-hackathon-2026-grid-starter"


def data_dir() -> Path:
    """The GRID starter repo clone: `STL_DATA_DIR`, or next to this repo."""
    env = os.environ.get("STL_DATA_DIR")
    return Path(env) if env else REPO_ROOT.parent / DATA_REPO_NAME


def warehouse_path() -> Path:
    """The DuckDB file: `FEARLESS_WAREHOUSE`, or `data/warehouse.duckdb` (git-ignored)."""
    env = os.environ.get("FEARLESS_WAREHOUSE")
    return Path(env) if env else REPO_ROOT / "data" / "warehouse.duckdb"
