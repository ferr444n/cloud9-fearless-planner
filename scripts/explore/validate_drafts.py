"""Corpus-wide draft check: completeness, order vs. our DRAFT_ORDER, Fearless compliance per event.

Exploration script (Dec 18). Usage:
    uv run --with zstandard python scripts/explore/validate_drafts.py ../stl-hackathon-2026-grid-starter
"""

import collections
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import zstandard

D = sys.argv[1]
ORDER = (
    [("blue", "ban"), ("red", "ban")] * 3
    + [
        ("blue", "pick"),
        ("red", "pick"),
        ("red", "pick"),
        ("blue", "pick"),
        ("blue", "pick"),
        ("red", "pick"),
    ]
    + [("red", "ban"), ("blue", "ban")] * 2
    + [("red", "pick"), ("blue", "pick"), ("blue", "pick"), ("red", "pick")]
)
KEYS = (
    '"team-picked-character"',
    '"team-banned-character"',
    '"team-!picked-character"',
    '"team-!banned-character"',
)


def scan(row):
    """Return {game_id: [(seq_in_file, type, team_id, champ)]} after applying '!' reversals."""
    acts = collections.defaultdict(list)
    rev = collections.Counter()
    n = 0
    multi = [0]
    with zstandard.open(f"{D}/{row['file']}", "rt", encoding="utf-8") as f:
        for line in f:
            if not any(k in line for k in KEYS):
                continue
            env = json.loads(line)
            for e in env["events"]:
                t = e["type"]
                if t not in [k.strip('"') for k in KEYS]:
                    continue
                gs = (e.get("seriesState") or {}).get("games") or []
                gid = gs[-1]["id"] if gs else None
                if len(gs) > 1:
                    multi[0] += 1
                kind = "pick" if "picked" in t else "ban"
                champ = e["target"]["id"]
                team = e["actor"]["id"]
                if "!" in t:
                    rev[t] += 1
                    lst = acts[gid]
                    for i in range(len(lst) - 1, -1, -1):
                        if lst[i][1] == kind and lst[i][3] == champ and lst[i][2] == team:
                            del lst[i]
                            break
                else:
                    n += 1
                    acts[gid].append((n, kind, team, champ))
    rev["multi_game_state"] = multi[0]
    return row["series_id"], dict(acts), dict(rev)


if __name__ == "__main__":
    series = list(csv.DictReader(open(f"{D}/lol/series.csv", encoding="utf-8")))
    games = [
        g
        for g in csv.DictReader(open(f"{D}/meta/games.csv", encoding="utf-8"))
        if g["title"] == "lol"
    ]
    side = {}
    ginfo = {}
    for g in games:
        side[(g["game_id"], g["team1_id"])] = g["team1_side"]
        side[(g["game_id"], g["team2_id"])] = g["team2_side"]
        ginfo[g["game_id"]] = g
    event_of = {s["series_id"]: s["event"] for s in series}
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        results = list(ex.map(scan, series, chunksize=4))

    stats = collections.Counter()
    order_mismatch = collections.Counter()
    revs = collections.Counter()
    per_event = collections.defaultdict(lambda: collections.Counter())
    for sid, acts, rev in results:
        revs.update(rev)
        ev = event_of[sid]
        # games of this series in game_number order (valid session only)
        sg = sorted(
            [g for g in games if g["series_id"] == sid and g["session"] == "1"],
            key=lambda g: int(g["game_number"]),
        )
        picked_before = set()  # hard fearless: any earlier pick
        picked_before_by = collections.defaultdict(set)  # soft fearless: own earlier picks
        for g in sg:
            a = acts.get(g["game_id"], [])
            stats["games"] += 1
            if len(a) != 20:
                stats[f"len_{len(a)}"] += 1
                stats[f"short_{len(a)}_" + ev] += 1
                if 0 < len(a) < 20:
                    k = [x[1] for x in a]
                    stats[f"short_bans{k.count('ban')}_picks{k.count('pick')}"] += 1
                continue
            stats["complete"] += 1
            seq = [(side.get((g["game_id"], t), "?"), k) for _, k, t, _ in a]
            if seq != ORDER:
                first = next(i for i, (x, y) in enumerate(zip(seq, ORDER)) if x != y)
                order_mismatch[first] += 1
                flip = {"blue": "red", "red": "blue"}
                swapped = [(flip.get(sd, sd), k) for sd, k in seq]
                kinds_ok = [k for _, k in seq] == [k for _, k in ORDER]
                stats[
                    "mm_swapped_sides_match"
                    if swapped == ORDER
                    else ("mm_kinds_ok" if kinds_ok else "mm_other")
                ] += 1
                stats["mm_unknown_side"] += any(sd == "?" for sd, _ in seq)
                stats["mm_event_" + ev] += 1
            else:
                stats["order_ok"] += 1
            picks = [(t, c) for _, k, t, c in a if k == "pick"]
            if int(g["game_number"]) > 1:
                per_event[ev]["later_games"] += 1
                if any(c in picked_before for _, c in picks):
                    per_event[ev]["hard_violation"] += 1
                if any(c in picked_before_by[t] for t, c in picks):
                    per_event[ev]["soft_violation"] += 1
            for t, c in picks:
                picked_before.add(c)
                picked_before_by[t].add(c)
    print("totals:", dict(stats))
    print("reversal events:", dict(revs))
    print("order mismatches by first differing step:", dict(order_mismatch))
    print(f"\n{'event':52} later_games  repeats_any  repeats_own  => fearless?")
    for ev in sorted(
        per_event, key=lambda e: next(s["scheduled_start"] for s in series if s["event"] == e)
    ):
        c = per_event[ev]
        verdict = (
            "HARD" if c["hard_violation"] == 0 else ("SOFT" if c["soft_violation"] == 0 else "no")
        )
        print(
            f"{ev:52} {c['later_games']:11} {c['hard_violation']:12} {c['soft_violation']:12}  => {verdict}"
        )
