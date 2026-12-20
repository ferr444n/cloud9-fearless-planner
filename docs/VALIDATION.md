# Does it work? How we check

## The exam

`uv run --group ml fearless-validate` hides the latest 15 series (47 games, 939 picks and bans), trains
on everything before them, and replays each hidden draft as if it were live. It prints one line per
series to read as a case, then the totals. `--series 30` hides more.

Fifteen series are good for finding mistakes, but few for proving anything. So every total comes with
a 95% range, resampled by whole series, and a verdict: **works** (better than the simple rule for
sure), **partly** (better, but it could be luck) or **doesn't**.

| Check (series from Aug 16 to Oct 13, 2026) | Result | Simple rule | Verdict |
|---|---|---|---|
| Picks: the real champion was in our top 5 | 43.6% | most popular champions: 22.1% | works |
| Bans: the real champion was in our top 5 | 50.3% | most popular champions: 28.6% | works |
| Picks: our percentages are honest | said 46.5%, was 43.6% | | works |
| Bans: our percentages are honest | said 54.9%, was 50.3% | | works |
| Picks, without refreshing the data | 41.1% | 22.1% | works |
| **Bans, without refreshing the data** | **26.7%** | 28.6% | **doesn't** |
| Winner, from team strength and side | favourite won 63.8% | coin: 50% | partly |
| **Winner, adding the draft** | favourite won 59.6% | without the draft: 63.8% | **doesn't** |

One caveat: we had already looked at results from this period while building earlier versions, so it
isn't perfectly untouched. The only fully clean exam is games played after today.

## New patches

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

- Refresh the match data often: it matters more than anything else here, above all for bans.
- The hackathon data ends on October 13, 2026 (patch 16.17). On later patches the board warns about it.
