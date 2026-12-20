"""`fearless-patches`: read Riot's patch notes and turn champion changes into buffs and nerfs.

uv run fearless-patches    # downloads the notes it doesn't have yet into data/patches/

Each change in the notes reads "before ⇒ after". Comparing the numbers gives its direction: more
damage is a buff, a longer cooldown is a nerf. Changes without numbers count as neither. Only the
Champions section of each patch is read: item and system changes are not.

The notes are Riot's text: they stay in `data/`, which is never committed.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from fearless.assets import image_key
from fearless.ingest import config

SITE = "https://www.leagueoflegends.com"
INDEX = f"{SITE}/en-us/news/tags/patch-notes/"
HEADERS = {"User-Agent": "fearless-planner-patches/0.1"}
FIRST_SEASON = 25  # the match data starts in 2025

_LINK = re.compile(r"/en-us/news/game-updates/[a-z-]*patch-(?:20)?(\d\d)-(?:s1-)?(\d{1,2})-notes")
_SECTION = re.compile(r"<h2[^>]*>(.*?)</h2>", re.S)
_CHAMPION = re.compile(r'<h3[^>]*class="change-title"[^>]*>(.*?)</h3>', re.S)
_ABILITY_OR_CHANGE = re.compile(r"<h4[^>]*>(?P<ability>.*?)</h4>|<li>(?P<change>.*?)</li>", re.S)
_PUBLISHED = re.compile(r'"datePublished":"([^"]+)"')
_NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")
# For these, a smaller number is better for the champion
_LOWER_IS_BETTER = re.compile(
    r"cooldown|cost|cast time|recharge|delay|lockout|wind ?up|time between", re.I
)
_HIGHER_AFTER_ALL = re.compile(r"refund|reduction|restore|cooldown reduced", re.I)


@dataclass(frozen=True)
class Change:
    ability: str
    what: str
    before: str
    after: str
    direction: int  # +1 buff, -1 nerf, 0 unclear


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def direction(what: str, before: str, after: str) -> int:
    a = [float(x) for x in _NUMBER.findall(before)]
    b = [float(x) for x in _NUMBER.findall(after)]
    if not a or not b:
        return 0
    if len(a) == len(b):
        ups = sum((y > x) - (y < x) for x, y in zip(a, b, strict=True))
    else:
        ups = (sum(b) / len(b) > sum(a) / len(a)) - (sum(b) / len(b) < sum(a) / len(a))
    sign = (ups > 0) - (ups < 0)
    lower = _LOWER_IS_BETTER.search(what) and not _HIGHER_AFTER_ALL.search(what)
    return -sign if lower else sign


def parse(page: str) -> dict[str, list[Change]]:
    """Champion -> its changes, from the Champions section of one patch."""
    heads = list(_SECTION.finditer(page))
    body = ""
    for i, h in enumerate(heads):
        if _text(h.group(1)).lower() == "champions":
            end = heads[i + 1].start() if i + 1 < len(heads) else len(page)
            body = page[h.end() : end]
            break
    titles = list(_CHAMPION.finditer(body))
    out: dict[str, list[Change]] = {}
    for i, t in enumerate(titles):
        block = body[t.end() : titles[i + 1].start() if i + 1 < len(titles) else len(body)]
        ability, changes = "", []
        for m in _ABILITY_OR_CHANGE.finditer(block):
            if m.group("ability") is not None:
                ability = _text(m.group("ability"))
                continue
            line = _text(m.group("change"))
            if "⇒" not in line:
                continue
            left, after = line.split("⇒", 1)
            what, _, before = left.partition(":")
            what, before, after = what.strip(), before.strip(), after.strip()
            changes.append(Change(ability, what, before, after, direction(what, before, after)))
        out[_text(t.group(1))] = changes
    return out


def game_version(season: str, number: str) -> str:
    """The notes say 26.17; the match data calls the same patch 16.17."""
    return f"{int(season) - 10}.{int(number)}"


def order(patch: str) -> tuple[int, int]:
    major, minor = patch.split(".")[:2]
    return int(major), int(minor)


@dataclass(frozen=True)
class News:
    """What Riot did to a champion since the patch our statistics stop at."""

    word: str  # buffed | nerfed | changed
    patches: list[str]
    lines: list[str]  # "Q - Conquering Sands, Damage: 60 ⇒ 70"


def load(path: Path) -> dict[str, dict[str, list[Change]]]:
    """patch -> champion -> changes, or nothing if the notes were never downloaded."""
    try:
        data = json.loads(path.read_text())
    except OSError:
        return {}
    return {p: {c: [Change(**x) for x in ch] for c, ch in cs.items()} for p, cs in data.items()}


def news_since(changes: dict[str, dict[str, list[Change]]], patch: str | None) -> dict[str, News]:
    """Simplified champion name (`image_key`) -> its changes in every patch after `patch`."""
    found: dict[str, list[tuple[str, Change]]] = {}
    for p in sorted(changes, key=order):
        if patch and order(p) > order(patch):
            for champion, lines in changes[p].items():
                found.setdefault(image_key(champion), []).extend((p, x) for x in lines)
    out = {}
    for champion, lines in found.items():
        if not lines:
            continue
        net = sum(x.direction for _, x in lines)
        out[champion] = News(
            "buffed" if net > 0 else "nerfed" if net < 0 else "changed",
            list(dict.fromkeys(p for p, _ in lines)),
            [
                f"{p}: {x.ability or 'Base stats'}, {x.what}: {x.before} ⇒ {x.after}"
                for p, x in lines
            ],
        )
    return out


def release_dates(pages: Path) -> dict[str, str]:
    """patch -> when its notes were published (patches go live about a day later)."""
    out = {}
    for path in pages.glob("*.html"):
        found = _PUBLISHED.search(path.read_text())
        if found:
            out[path.stem] = found.group(1)
    return out


def _get(url: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=40) as r:
        return r.read().decode("utf-8", "replace")


def download(folder: Path) -> list[str]:
    """Fetch the notes we don't have yet. Returns the new patches."""
    pages = folder / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    new = []
    for m in {m.group(0): m for m in _LINK.finditer(_get(INDEX))}.values():
        if int(m.group(1)) < FIRST_SEASON:
            continue
        patch = game_version(m.group(1), m.group(2))
        path = pages / f"{patch}.html"
        if not path.exists():
            path.write_text(_get(SITE + m.group(0)))
            new.append(patch)
            time.sleep(0.5)  # be polite: one page at a time
    return sorted(new, key=order)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fearless-patches", description=__doc__.split("\n")[0])
    parser.parse_args(argv)
    folder = config.patches_path().parent
    try:
        new = download(folder)
    except (urllib.error.URLError, TimeoutError) as e:
        print(f"Download failed: {e}", file=sys.stderr)
        return 1
    notes = {p.stem: parse(p.read_text()) for p in (folder / "pages").glob("*.html")}
    data = {
        patch: {c: [asdict(x) for x in changes] for c, changes in notes[patch].items()}
        for patch in sorted(notes, key=order)
    }
    config.patches_path().write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print(f"New patches: {', '.join(new) or 'none'}")
    for patch in list(data)[-3:]:
        net = {c: sum(x["direction"] for x in ch) for c, ch in data[patch].items()}
        buffed = ", ".join(c for c, n in net.items() if n > 0) or "nobody"
        nerfed = ", ".join(c for c, n in net.items() if n < 0) or "nobody"
        print(f"  {patch}: buffed {buffed}\n         nerfed {nerfed}")
    print(f"{len(data)} patches → {config.patches_path()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
