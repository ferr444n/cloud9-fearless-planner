"""`fearless-assets`: download the champion images into `data/assets/`.

uv run fearless-assets                # champion images from Riot's Data Dragon
uv run fearless-assets --event-logos  # also the Cloud9 and JetBrains logos, for private use

The images never enter the repo or the Docker image. Riot allows Data Dragon images in community
products that show its legal notice (the web app does). The Cloud9 and JetBrains logos need their
permission before we show them in public, so they are off by default: the app then writes the names
as text. Running without `--event-logos` removes them.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fearless.ingest import config

DDRAGON = "https://ddragon.leagueoflegends.com"
COMMONS = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "fearless-planner-assets/0.1"}
# Files on Wikimedia Commons
EVENT_LOGOS = {"cloud9": "Cloud9 logo c. 2023.svg", "jetbrains": "JetBrains company logo.svg"}
# Champions whose tile has another spelling than their id
TILE_NAMES = {"Fiddlesticks": "FiddleSticks"}


def image_key(name: str) -> str:
    """Same champion, however it's written: "Kai'Sa" and "KaiSa" give "kaisa"."""
    return "".join(ch for ch in name.casefold() if ch.isalnum())


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r:
        return r.read()


def _save(url: str, path: Path) -> bool:
    if path.exists():
        return True
    try:
        data = _get(url)
    except (urllib.error.URLError, TimeoutError):
        return False
    path.write_bytes(data)
    return True


def champion_images(out: Path) -> dict[str, dict[str, str]]:
    version = json.loads(_get(f"{DDRAGON}/api/versions.json"))[0]
    champions = json.loads(_get(f"{DDRAGON}/cdn/{version}/data/en_US/champion.json"))["data"]
    folder = out / "champions"
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(item: tuple[str, dict]) -> tuple[str, dict[str, str]]:
        cid, info = item
        if not re.fullmatch(r"[A-Za-z0-9]+", cid):
            return info["name"], {}
        found, tile = {}, TILE_NAMES.get(cid, cid)
        for kind, url, name in (
            ("icon", f"{DDRAGON}/cdn/{version}/img/champion/{cid}.png", f"{cid}.png"),
            (
                "tile",
                f"{DDRAGON}/cdn/img/champion/tiles/{tile}_0.jpg",
                f"{cid}-tile.jpg",
            ),
        ):
            if _save(url, folder / name):
                found[kind] = f"/images/champions/{name}"
        return info["name"], found

    with ThreadPoolExecutor(8) as pool:
        return {image_key(n): f for n, f in pool.map(fetch, champions.items()) if f}


def event_logos(out: Path) -> dict[str, str]:
    folder = out / "event"
    folder.mkdir(parents=True, exist_ok=True)
    query = {
        "action": "query", "format": "json", "formatversion": "2", "prop": "imageinfo",
        "iiprop": "url", "iiurlwidth": "250",
        "titles": "|".join(f"File:{f}" for f in EVENT_LOGOS.values()),
    }  # fmt: skip
    pages = json.loads(_get(f"{COMMONS}?{urllib.parse.urlencode(query)}"))["query"]["pages"]
    urls = {p["title"]: p["imageinfo"][0]["thumburl"] for p in pages if p.get("imageinfo")}
    return {
        name: f"/images/event/{name}.png"
        for name, file in EVENT_LOGOS.items()
        if f"File:{file}" in urls and _save(urls[f"File:{file}"], folder / f"{name}.png")
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fearless-assets", description=__doc__.split("\n")[0])
    parser.add_argument(
        "--event-logos", action="store_true", help="also the Cloud9 and JetBrains logos"
    )
    args = parser.parse_args(argv)
    out = config.images_dir()
    try:
        champions = champion_images(out)
        event: dict[str, str] = {}
        if args.event_logos:
            event = event_logos(out)
            print(f"Event logos: {', '.join(event) or 'none'}. Get permission before showing them.")
        else:
            shutil.rmtree(out / "event", ignore_errors=True)
    except (urllib.error.URLError, TimeoutError) as e:
        print(f"Download failed: {e}", file=sys.stderr)
        return 1
    manifest = {"champions": champions, "event": event}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(f"{len(champions)} champions → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
