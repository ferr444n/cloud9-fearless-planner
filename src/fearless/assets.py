"""`fearless-assets`: download champion images (and, if asked, team logos) into `data/assets/`.

uv run fearless-assets                # champion images from Riot's Data Dragon
uv run fearless-assets --team-logos   # also the team logos found on Wikimedia Commons

Your own logos: put `<team name>.png` (or .svg, .webp, .jpg) in `data/assets/my-logos/` and run the
command again. They win over the downloaded ones.

The images never enter the repo or the Docker image. Riot allows Data Dragon images in community
products that show its legal notice (the web app does). Team logos are trademarks of the teams:
get permission before showing them in public. Running without `--team-logos` leaves them all out.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fearless.ingest import config

DDRAGON = "https://ddragon.leagueoflegends.com"
COMMONS = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "fearless-planner-assets/0.1"}
# Team name in the match data -> logo file on Wikimedia Commons (found through Wikidata)
COMMONS_LOGOS = {
    "100 Thieves": "100 Thieves logo.svg",
    "Cloud9 Kia": "Cloud9 logo c. 2023.svg",
    "FlyQuest": "FlyQuest logo.png",
    "Gen.G Esports": "Gen.G Logo.svg",
    "Hanwha Life Esports": "Hanwha Life Esports logo.svg",
    "Karmine Corp": "Karmine Corp logo.svg",
    "Natus Vincere": "NAVI-Logo.svg",
    "Pain Gaming": "PaiN Gaming logo.svg",
    "SK Gaming": "SK Gaming Logo 2022.svg",
    "Sentinels": "Sentinels logo.svg",
    "T1": "T1 esports logo.svg",
}
# Champions whose tile has another spelling than their id
TILE_NAMES = {"Fiddlesticks": "FiddleSticks"}
LOGO_TYPES = {".png", ".svg", ".webp", ".jpg", ".jpeg"}


def image_key(name: str) -> str:
    """Same champion or team, however it's written: "Kai'Sa" and "KaiSa" give "kaisa"."""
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


def _ascii(name: str) -> str:
    return image_key(unicodedata.normalize("NFKD", name)).encode("ascii", "ignore").decode()


def team_logos(out: Path) -> dict[str, str]:
    folder = out / "teams"
    folder.mkdir(parents=True, exist_ok=True)
    query = {
        "action": "query", "format": "json", "formatversion": "2", "prop": "imageinfo",
        "iiprop": "url", "iiurlwidth": "250",
        "titles": "|".join(f"File:{f}" for f in COMMONS_LOGOS.values()),
    }  # fmt: skip
    pages = json.loads(_get(f"{COMMONS}?{urllib.parse.urlencode(query)}"))["query"]["pages"]
    urls = {p["title"]: p["imageinfo"][0]["thumburl"] for p in pages if p.get("imageinfo")}
    found = {}
    for team, file in COMMONS_LOGOS.items():  # one at a time: Wikimedia limits fast clients
        url, name = urls.get(f"File:{file}"), f"{_ascii(team)}.png"
        if url and _save(url, folder / name):
            found[image_key(team)] = f"/images/teams/{name}"
    return found


def own_logos(out: Path) -> dict[str, str]:
    mine = out / "my-logos"
    mine.mkdir(parents=True, exist_ok=True)
    (out / "teams").mkdir(exist_ok=True)
    found = {}
    for path in sorted(mine.iterdir()):
        if path.suffix.lower() in LOGO_TYPES and _ascii(path.stem):
            name = f"my-{_ascii(path.stem)}{path.suffix.lower()}"
            shutil.copyfile(path, out / "teams" / name)
            found[image_key(path.stem)] = f"/images/teams/{name}"
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fearless-assets", description=__doc__.split("\n")[0])
    parser.add_argument("--team-logos", action="store_true", help="also team logos (private use)")
    args = parser.parse_args(argv)
    out = config.images_dir()
    try:
        champions = champion_images(out)
        teams: dict[str, str] = {}
        if args.team_logos:
            teams = team_logos(out) | own_logos(out)
            print(f"{len(teams)} team logos. The other teams get a badge with their initials.")
            print("Team logos are trademarks: don't show them in public without permission.")
        else:
            shutil.rmtree(out / "teams", ignore_errors=True)
    except (urllib.error.URLError, TimeoutError) as e:
        print(f"Download failed: {e}", file=sys.stderr)
        return 1
    manifest = {"champions": champions, "teams": teams}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(f"{len(champions)} champions → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
