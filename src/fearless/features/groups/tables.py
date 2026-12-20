"""Counters the groups share: one number per champion under any key, fading with time or not."""

from __future__ import annotations

from collections.abc import Hashable
from datetime import datetime

import numpy as np

SIZE = 256  # room for every champion (about 170 exist)


class ChampionIndex:
    """Champion name -> column, given out in order of appearance."""

    def __init__(self) -> None:
        self._columns: dict[str, int] = {}

    def __getitem__(self, name: str) -> int:
        i = self._columns.setdefault(name, len(self._columns))
        if i >= SIZE:
            raise ValueError("too many champions: raise SIZE")
        return i

    def columns(self, names: list[str]) -> np.ndarray:
        return np.array([self[n] for n in names], dtype=int)


_NOTHING = np.zeros(SIZE)
_NOTHING.flags.writeable = False


class Table:
    """key -> one number per champion. With a half-life, older amounts count for less."""

    def __init__(self, half_life_days: float | None = None) -> None:
        self.half_life_days = half_life_days
        self._rows: dict[Hashable, tuple[np.ndarray, datetime]] = {}

    def row(self, key: Hashable, now: datetime) -> np.ndarray:
        """Don't change it in place: it may be the stored row."""
        found = self._rows.get(key)
        if found is None:
            return _NOTHING
        values, at = found
        if self.half_life_days is None:
            return values
        days = max((now - at).total_seconds() / 86400.0, 0.0)
        return values * 0.5 ** (days / self.half_life_days)

    def add(self, key: Hashable, column: int, amount: float, now: datetime) -> None:
        values = self.row(key, now)
        if values is _NOTHING:
            values = np.zeros(SIZE)
        values[column] += amount
        self._rows[key] = (values, now)


def shrink(total: np.ndarray, n: np.ndarray, toward: np.ndarray | float, games: float):
    """Average of `n` results adding up to `total`, as if `games` more had gone as `toward`."""
    return (total + games * toward) / (n + games)
