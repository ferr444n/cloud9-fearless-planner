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


def scorer_path() -> Path:
    """Draft scorer weights: `FEARLESS_SCORER`, or `data/models/draft_scorer.json` (git-ignored)."""
    env = os.environ.get("FEARLESS_SCORER")
    return Path(env) if env else REPO_ROOT / "data" / "models" / "draft_scorer.json"


def pick_model_path() -> Path:
    """Pick/ban model weights: `FEARLESS_PICK_MODEL`, or `data/models/pick_model.json`."""
    env = os.environ.get("FEARLESS_PICK_MODEL")
    return Path(env) if env else REPO_ROOT / "data" / "models" / "pick_model.json"


def draft_check_path() -> Path:
    """What `fearless-check-draft` found: `FEARLESS_DRAFT_CHECK`, or in `data/models/`."""
    env = os.environ.get("FEARLESS_DRAFT_CHECK")
    return Path(env) if env else REPO_ROOT / "data" / "models" / "draft_check.json"


def patches_path() -> Path:
    """Champion changes per patch: `FEARLESS_PATCHES`, or `data/patches/changes.json`."""
    env = os.environ.get("FEARLESS_PATCHES")
    return Path(env) if env else REPO_ROOT / "data" / "patches" / "changes.json"


def images_dir() -> Path:
    """Downloaded images: `FEARLESS_IMAGES`, or `data/assets`."""
    env = os.environ.get("FEARLESS_IMAGES")
    return Path(env) if env else REPO_ROOT / "data" / "assets"


def web_dir() -> Path:
    """The built web app: `FEARLESS_WEB`, or `web/dist` (from `npm run build`)."""
    env = os.environ.get("FEARLESS_WEB")
    return Path(env) if env else REPO_ROOT / "web" / "dist"


def warehouse_path() -> Path:
    """The DuckDB file: `FEARLESS_WAREHOUSE`, or `data/warehouse.duckdb` (git-ignored)."""
    env = os.environ.get("FEARLESS_WAREHOUSE")
    return Path(env) if env else REPO_ROOT / "data" / "warehouse.duckdb"
