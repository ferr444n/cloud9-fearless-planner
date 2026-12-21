# Features

Every feature is computed from games that had **finished before the game started**. Results of games
still being played in other leagues don't count either. `tests/test_point_in_time.py` checks it: changing
a game's result, or deleting every later game, must leave all features up to that game the same.

Players are followed by their ID, so a player's history moves with them to a new team.

## Groups for the next pick or ban (`features/candidates.py`)

| Group | Module | What it holds |
|---|---|---|
| base (15) | `features/state.py` | Champion pick, ban and win rates; both teams' habits; role fit; shift on this patch |
| patch (8) | `groups/patch.py` | Rates that start from the previous patch, win rate on the patch, freshness of the patch, how early a champion is picked or banned |
| player (13) | `groups/player.py` | How much the player plays it against others in the role, games, win rate and gold lead at 15 minutes with it, pool concentration, pocket picks; the same for the opponent |
| synergy (8) | `groups/synergy.py` | Champion pairs (bot and support, jungle and mid, jungle and top), lane matchups; the same for the opponent |
| opponent (11) | `groups/opponent.py` | Habits by draft phase, by drafting first or second, first picks, against this opponent, bans earlier in the series, flex picks, ban targets |

The winner model has its own version of each group (`features/win.py`), from the finished draft.

## Small samples

Every rate is pulled toward a wider average, as if extra average games had been played:

| Value | Pulled toward | Extra games |
|---|---|---|
| Rates on a patch | the previous patch | 15 |
| Win rate on a patch | the previous patch | 20 |
| A player's champion shares | everyone in the role | 5 |
| A player's win rate with a champion | all pros with it | 8 |
| Gold lead at 15 minutes | the player's own average | 5 |
| Pair and lane results | what was expected | 20 |
| Bans against one opponent | the team's usual bans | 5 |

A pair's results are compared with what the team's strength and each champion alone would give, so a
strong team's favourite pair doesn't look like synergy.

## Roles

GRID doesn't give roles, so they come from positions on the map. One game can mislead, because teams
often swapped lanes in 2025. When later games show a player's real role, the earlier games are filed
again under it. This also only uses the past.

## Players under another account

GRID recorded BrokenBlade as "LECTest1" for G2's 5 games on June 7, 2026. Ingestion files them under
BrokenBlade (`ingest/aliases.py`); add a line there only when someone has confirmed who played. Any
other test account never becomes a team's current player on the board.

## What GRID doesn't have

- Anything before 2025: "since 2025" is all we know of a player's career.
- CS at 15 minutes exactly: it's interpolated, and no feature uses it.
- Team styles such as engage, poke or scaling: they would need another source, so they're left out.

## Stored tables

`fearless-ingest` writes `player_stats` and `patch_dates`; `fearless-features` writes `win_features`.
The table of every past pick and ban (about 1 GB) is kept in `data/cache/`, and rebuilt when the data,
the settings or the feature code change. All of it is licensed data: never commit it.
