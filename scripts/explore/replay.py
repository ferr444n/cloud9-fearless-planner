"""Replay every real LoL series through the Fearless engine (Dec 18).

Usage:
    uv run --with zstandard python scripts/explore/replay.py ../stl-hackathon-2026-grid-starter
"""
import sys, json, csv, collections, os
from concurrent.futures import ProcessPoolExecutor
import zstandard
from fearless.draft import DRAFT_ORDER, ActionType, DraftError, DraftSlot, FearlessMode, Series

D = sys.argv[1]
TYPES = {"team-picked-character": ("pick", False), "team-banned-character": ("ban", False),
         "team-!picked-character": ("pick", True), "team-!banned-character": ("ban", True)}

def scan(row):
    acts = collections.defaultdict(list)
    with zstandard.open(f"{D}/{row['file']}", "rt", encoding="utf-8") as f:
        for line in f:
            if "-character" not in line: continue
            for e in json.loads(line)["events"]:
                if e["type"] not in TYPES: continue
                kind, undo = TYPES[e["type"]]
                gs = (e.get("seriesState") or {}).get("games") or []
                if not gs: continue
                lst = acts[gs[-1]["id"]]; item = (kind, e["actor"]["id"], e["target"].get("state", {}).get("name") or e["target"]["id"])
                if undo:
                    for i in range(len(lst) - 1, -1, -1):
                        if lst[i] == item: del lst[i]; break
                else: lst.append(item)
    return row["series_id"], dict(acts)

def align(actions, first_team, second_team):
    """Map observed actions onto the 20 steps, inserting None for skipped bans."""
    out, i = [], 0
    for slot, kind in DRAFT_ORDER:
        team = first_team if slot is DraftSlot.FIRST else second_team
        if i < len(actions) and actions[i][0] == kind.value and actions[i][1] == team:
            out.append(actions[i][2]); i += 1
        elif kind is ActionType.BAN:
            out.append(None)
        else:
            return None, f"pick step mismatch at {len(out)}"
    return (out, None) if i == len(actions) else (None, "leftover actions")

if __name__ == "__main__":
    series = list(csv.DictReader(open(f"{D}/lol/series.csv", encoding="utf-8")))
    games = [g for g in csv.DictReader(open(f"{D}/meta/games.csv", encoding="utf-8")) if g["title"] == "lol" and g["session"] == "1"]
    by_series = collections.defaultdict(list)
    for g in games: by_series[g["series_id"]].append(g)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        scanned = dict(ex.map(scan, series, chunksize=4))
    st = collections.Counter(); errors = collections.Counter(); fp_side = collections.Counter()
    for sid, gl in by_series.items():
        gl.sort(key=lambda g: int(g["game_number"]))
        t1, t2 = gl[0]["team1_id"], gl[0]["team2_id"]
        s = Series(t1, t2, best_of=5, mode=FearlessMode.HARD); st["series"] += 1; ok = True
        for g in gl:
            acts = scanned[sid].get(g["game_id"], [])
            if not acts: st["skip_no_draft"] += 1; ok = False; break
            blue = g["team1_id"] if g["team1_side"] == "blue" else g["team2_id"]
            first = next(a[1] for a in acts if a[0] == "pick"); second = t2 if first == t1 else t1
            year = g["started_at"][:4]; fp_side[(year, "blue" if first == blue else "red")] += 1
            seq, err = align(acts, first, second)
            if seq is None: st["skip_unalignable"] += 1; errors[err] += 1; ok = False; break
            try:
                s = s.start_game(blue, first)
                for c in seq: s = s.act(c)
                winner = g["winner_team_id"] or t1
                s = s.record_result(winner); st["games_replayed"] += 1
                st["skipped_bans_filled"] += seq.count(None)
            except DraftError as e:
                st["engine_rejected"] += 1; errors[str(e)[:60]] += 1; ok = False; break
        st["series_fully_replayed"] += ok
    print(dict(st)); print("errors:", dict(errors))
    print("first-drafter side by year:", dict(sorted(fp_side.items())))
