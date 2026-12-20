# Does it work? How we check

## The exam

`uv run --group ml fearless-validate` hides the latest 15 series (47 games, 939 picks and bans), trains
on everything before them, and replays each hidden draft as if it were live. It prints one line per
series to read as a case, then the totals. `--series 30` hides more.

Fifteen series are good for finding mistakes, but few for proving anything. So every total comes with
a 95% range, resampled by whole series, and a verdict: **works** (better than the simple rule for
sure), **partly** (better, but it could be luck) or **doesn't**.

| Check (series from Aug 16 to Oct 13, 2026) | Result | Compared with | Verdict |
|---|---|---|---|
| Picks: the real champion was in our top 5 | 54.7% | most popular champions: 22.1% | works |
| Bans: the real champion was in our top 5 | 58.4% | most popular champions: 28.6% | works |
| Picks: better than with the old features | +11.1 points (+7.3 to +14.6) | 43.6% | works |
| Bans: better than with the old features | +8.3 points (+4.8 to +12.3) | 50.1% | works |
| Picks: our percentages are honest | said 55.3%, was 54.7% | | works |
| Bans: our percentages are honest | said 61.3%, was 58.4% | | works |
| Picks, without refreshing the data | 49.8% | 22.1% | works |
| Bans, without refreshing the data | 38.2% | 28.6% | works |
| Winner, from team strength and side | favourite won 63.8% | coin: 50% | partly |
| **Winner, adding the draft** | favourite won 59.6% | without the draft: 63.8% | **doesn't** |

One caveat: we had already looked at results from this period while building earlier versions, so it
isn't perfectly untouched. After July 2026 all games are from North America, so it says little about
other leagues. The only fully clean exam is games played after today.

## Which feature groups help

`uv run --group ml fearless-compare` predicts every month from the months before it, with and without
each group, on games before August 15, 2026. The exam series are kept out. "Gain" is log loss, with
its 95% range resampled by whole series.

| Version | Picks, top 5 | Gain | Bans, top 5 | Gain |
|---|---|---|---|---|
| Old features | 49.3% | | 54.2% | |
| + patch | 54.6% | +0.132 (+0.120 to +0.145) | 55.7% | +0.078 (+0.068 to +0.087) |
| + player | 50.2% | +0.034 (+0.028 to +0.039) | 55.6% | +0.047 (+0.038 to +0.056) |
| + synergy | 53.4% | +0.133 (+0.123 to +0.143) | 55.6% | +0.030 (+0.025 to +0.035) |
| + opponent | 52.6% | +0.077 (+0.070 to +0.085) | 58.8% | +0.141 (+0.129 to +0.153) |
| **All groups** | **60.1%** | +0.316 (+0.298 to +0.333) | **61.5%** | +0.247 (+0.229 to +0.264) |

| All groups, against the old features | Picks, old | Picks, new | Bans, old | Bans, new |
|---|---|---|---|---|
| First guess was right | 15.4% | 21.6% | 16.7% | 22.2% |
| In the top 10 | 69.3% | 78.7% | 74.1% | 80.2% |
| Log loss | 3.190 | 2.874 | 3.037 | 2.791 |
| Brier score | 0.932 | 0.896 | 0.919 | 0.893 |
| Top 5: said, and was | 47.8%, 49.3% | 61.1%, 60.1% | 51.7%, 54.2% | 63.4%, 61.5% |

Each group also adds something on top of the other three, for picks and for bans, so the live models
use all of them. Champion pairs matter most for picks, and habits against the opponent for bans. Who
the player is helps too, but less than we expected.

**The winner is another story.** On 1,127 games, no group clearly beats team strength alone:

| Version | Log loss | Brier | Accuracy | Calibration error | Gain over strength |
|---|---|---|---|---|---|
| Team strength and side | 0.6309 | 0.2194 | 65.1% | 0.033 | |
| Old draft features | 0.6306 | 0.2194 | 65.3% | 0.031 | +0.000 (−0.005 to +0.006) |
| Strength + patch | 0.6312 | 0.2196 | 65.6% | 0.041 | −0.000 (−0.003 to +0.002) |
| Strength + player | 0.6287 | 0.2186 | 65.9% | 0.030 | +0.002 (−0.004 to +0.009) |
| Strength + synergy | 0.6301 | 0.2192 | 66.5% | 0.051 | +0.001 (−0.008 to +0.010) |
| Strength + opponent | 0.6312 | 0.2196 | 65.3% | 0.035 | −0.000 (−0.001 to +0.001) |
| Old + all groups | 0.6306 | 0.2197 | 65.0% | 0.040 | +0.000 (−0.010 to +0.011) |
| Strength + rating that follows players | 0.6265 | 0.2177 | 66.0% | 0.033 | +0.005 (−0.001 to +0.010) |

So the win chance on the board didn't change. Records of players, pairs and lanes are shown next to
each suggestion, without points. A team rating that follows its players is the closest to helping:
worth another look with more games.

## Leaks found and closed

- Results of games still being played in another league were counted (215 games overlap one).
- A player's usual role came from all their games, later ones included.

## New patches (first test, before the groups above)

Right after a patch the old model was worse: in the first 10 games, the real ban was in its top 5
42.6% of the time, against 50.6% after 50 games. Two fixes were tested on games before mid-August
(11,660 picks, 11,631 bans), with the exam series kept out:

| Version | Picks, top 5 | Bans, top 5 |
|---|---|---|
| Before | 45.2% | 48.3% |
| + buffs and nerfs from the patch notes | 45.0% | 48.5% |
| **+ pick and ban rates on the current patch** | **49.5%** | **54.4%** |

**The rates on the current patch are now in the model.** They start from the long-run rates and take
over as games are played (`patch_prior_games = 15`). On the exam series, bans went from 40.5% to 50.3%
(+6.5 to +12.9 points) and picks from 41.7% to 43.6% (−1.9 to +5.4, so it could be luck).

**Patch notes don't add points.** We also tried them where they should matter most, with no games on
the new patch: no change (log loss gain +0.0001 for picks, −0.0005 for bans), and slightly worse three
patches behind (−0.003 and −0.007). Possible reasons: many changes are small, the direction alone
doesn't say how strong a champion becomes, and item changes aren't read. So the board shows the changes
next to each champion and leaves the judgement to the coach.

## What this means in use

- Refresh the match data often: without it, bans drop from 58.4% to 38.2% and picks from 54.7% to 49.8%.
- The hackathon data ends on October 13, 2026 (patch 16.17). On later patches the board warns about it.
