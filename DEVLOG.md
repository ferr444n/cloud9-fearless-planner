# Dev log

Newest first. Each entry: what was done, what was decided and why, and what's next.
A new session should read this, then [TODO.md](TODO.md).

## 2026-12-21 (test account): branch `fix/test-account`, from `main`

- GRID recorded G2's top laner on June 7, 2026 as "LECTest1". The user confirmed it was BrokenBlade, so
  ingestion now files those 5 games under him (`ingest/aliases.py`). Models retrained.

## 2026-12-20 (players, pairs and habits): branch `feat/player-features`, from `main`

- User's request: features for patch, player, champion pairs and opponent habits, computed only from the
  past, each group tested on its own. Audit and plan first, then approved.
- Ingestion: player stats (KDA, CS, damage, gold at 15 minutes), game end times, patch dates. Teams
  listed with six players are fixed.
- Picks in the top 5: 49.3% → 60.1%, bans 54.2% → 61.5% (games before mid-August). On the 15 hidden
  series: 43.6% → 54.7% and 50.1% → 58.4%. All four groups help, so all are used.
- The win chance didn't improve with any group, so it stays as it was. Player, pair and lane records
  are shown without points.
- Closed two small leaks: games still being played, and roles taken from later games.
- Bug found by comparing with the old baseline: early lane swaps were filed under the wrong role for
  good (K'Sante as a bot laner). Earlier games are now filed again when the real role shows.
- The solver is now Newton's method: same best solution, far fewer passes.
- Board: player names, pocket picks, past records, and a way to change who plays.
- After pulling: run `fearless-ingest`, `fearless-features`, `fearless-train-win`, `fearless-train-picks`.

## 2026-12-19 (validation and patches): branch `feat/patch-aware`, from `feat/draft-odds`

- User's questions: how do we know it works, and what happens on a new patch?
- `fearless-validate`: exam on the latest 15 series, hidden from training. Picks and bans work, the
  winner from team strength partly, the draft's win chance doesn't. Details in docs/VALIDATION.md.
- New: pick and ban rates on the current patch (2 features). Bans 48.3% → 54.4% in the top 5, picks
  45.2% → 49.5% (games before mid-August).
- `fearless-patches` reads Riot's patch notes (48 patches, 1,666 champion changes). As model features
  they didn't help in three different tests, so they are only shown on the board.
- Without refreshing the data, ban predictions drop to 26.7%: no better than the most popular.
- The pick model must be retrained after pulling this branch (`fearless-train-picks`).

## 2026-12-19 (reasons and win chance): branch `feat/draft-odds`, from `feat/react-ui`

- **Decisions (user):** no team logos; add the Cloud9 × JetBrains logos; show reasoning and a win chance.
- Every suggestion has a "Why" with real records and the points each one is worth.
- `planner/odds.py`: win chance from strength and side, moved by each pick. Same comparison as `rank`.
- `fearless-check-draft` replayed 1,154 past games: log loss 0.6273 → 0.6268 with the draft, gain 0.0005
  (95%: −0.0031 to +0.0037), accuracy 66.1% → 65.5%. Not proven, so the board says "not a forecast".
  Teams the draft favoured by 2–4 points won 59.0% (shown 56.5%); by 4 or more, 54.1% (shown 58.3%).
- Event logos are off by default and never committed: the rules limit the sponsor's branding in
  submissions. Without them the app writes the names as text.
- **Next:** the user's review, then accounts and a database.

## 2026-12-19 (React app): branch `feat/react-ui`, from `feat/web-ui`

- **Decision (user):** replace the HTML and CSS pages with a JavaScript stack, look more professional, add
  champion pictures and team logos. Chosen: React, TypeScript, Vite. The Jinja templates are gone.
- The board's logic stayed in Python: `board.py` now returns JSON (`GET /series/{id}/board`).
- New: the same board works on several screens (version check every 2 s), search filters as you type.
- The board version now includes a checksum, so an undone and replaced pick counts as a change.
- `fearless-assets` downloads images to `data/assets/` (not committed). Champions: Riot's Data Dragon,
  with Riot's legal notice. Team logos: Wikimedia Commons has 11; off by default because the hackathon
  rules forbid third-party trademarks without permission. Leaguepedia's image host refuses downloads.
- Checked by playing a full game in Chrome with a second screen open, a phone width, and in Docker.
- CI has a `web` job (tests and build). The Docker image builds the app in a Node stage.
- **Next:** the user's review, then accounts (coach of a team, admin).

## 2026-12-19 (coach board): branch `feat/web-ui`, from `main`

- PR #6 (pick model) merged. New `src/fearless/web/`: home page, draft board, one stylesheet.
- **Decision (user):** HTML and CSS only, to stand out from JavaScript front ends, and keep it minimal.
  A CSP without any script source enforces it; tests check it.
- Design: a coach's tactics board. The main element is the 20-step draft strip. Blue and red only mean
  sides, yellow only means "on the clock". Font: Archivo (OFL), stored in the repo.
- `Series.undo()` in the engine, also `POST /series/{id}/undo`. `predict(kind=...)` asks for the next pick
  during a ban phase ("Worth banning").
- Forms carry the draft version, so stale pages and double clicks change nothing (409).
- Checked by playing a full game in Chrome with JavaScript off, plus Firefox and a phone width.
- Series still live in memory: a restart loses them.
- Fixed: without a warehouse, DuckDB's own error type turned the planned 503 into a 500 (pages and API).
  docker-compose now mounts `data/` read-only, so suggestions work in the container.
- 12 new tests (113 total). The made-up test league moved to `tests/league_fixtures.py`.
- **Next:** the user's review, then accounts (coach of a team, admin).

## 2026-12-19 (pick model): branch `feat/pick-model`, from `main`

- PR #5 (roles) merged. New: `features/candidates.py` (shared features), `models/picks.py`,
  `models/train_picks.py` (`fearless-train-picks`), `planner/predict.py`, `GET /series/{id}/predictions`.
- Data: 17,340 pick and 17,306 ban decisions, about 135 legal champions each. Walk-forward by month.
- **First model that clearly beats its baseline.** Top 5 contains the real pick 45.0% of the time
  (popularity 28.6%) and the real ban 48.0% (popularity 38.4%).
- Role interactions barely helped the logit (pick log loss 3.367 → 3.357). **Log rates did** (3.314;
  bans 3.392 → 3.239), with fewer features: a softmax score is a log-probability.
- **Decision:** serve the logit, not the trees. The trees rank slightly better (top 5 48.0% / 48.8%) but
  are badly calibrated (claim 40.3% / 44.2%); the logit claims 45.5% / 48.3% and delivers it.
- What it learned: picks follow open roles first, then the meta. Bans target the opponent's open roles.
- Fixed on the way: ties counted as hits (uniform scored 100% top 1); the log floor leaked into the
  popularity baseline and weakened it (a test now covers it).
- Role fit precomputes slots once per draft state, so fitting about 5 million candidates is feasible.
- numpy is now a main dependency (needed by the API; image 597 → 757 MB); scipy is in the `ml` group.
- 15 new tests (101 total), including exact equality of training and live features.
- **Next:** coach web UI (`feat/web-ui`), then accounts: coach of a team, and admin.

## 2026-12-18 (roles): branch `feat/roles`, from `main`

- PR #4 (draft scorer) merged. User received the JetBrains codes (All Products Pack + AI Ultimate);
  setup in PyCharm with Junie/Air is the next step on their side (judging stage 1 needs it).
- GRID's `players[].roles` is empty in all 17,417 player-games, so roles are inferred. The champion each
  player is on is in the game state at `series-started-game`.
- Prototype: map areas from 1.5 to 8 min → 92.7% of player-games match the player's most common role;
  later windows are worse (85% at 5–12 min). Mismatches are mostly top/bot: lane swaps.
- `ingest/roles.py`: per-game guess (jungle → top → mid by map area; bot vs support by gold), then each
  player's usual role when a team's five usual roles are distinct. Tables `player_games`, `champion_roles`.
  Results look right: Azir mid 100%, K'Sante top 100%, Jinx bot 100%, Poppy support 51% / jungle 40%,
  Ziggs bot 63% / mid 37%, Gragas top 67% / support 28%.
- Ingest speed: bulk inserts now send one list per column (`unnest`): write 13 s → 0.7 s. The player
  scan skips games outside their laning window early (12.9 s → 9.6 s).
- `planner/roles.py` + scorer: candidates must fit an open role (≥ 10% of the champion's games); picks may
  move only to roles they also play; options report role, share and moves; API `role=` filter.
- Real data: C9 with Azir, Poppy, Ziggs → open top/jungle; Sylas gone; Renata support suggested with
  "Poppy moves to jungle".
- 156 vs 155 champion names: Graves (drafted once) is missing from GRID's champion list. Drafts and
  player champions agree in every game except one.
- 26 new tests (86 total). A test caught a bug: making room by moving Azir to top (0% of its games).

## 2026-12-18 (draft scorer): branch `feat/draft-scorer`, from `main`

- PRs #1–#3 (ingestion, features, win model) merged into `main` with merge commits, in order.
- `uv.lock` is committed on purpose: `uv sync --frozen` in CI and Docker requires it.
- **Decision (user):** the planner ranks options with the logistic model's draft weights and says clearly
  that each choice moves the odds by a few points, not dozens.
- `fearless-train-win` now also writes `data/models/draft_scorer.json`: raw-unit weights (coef / scale),
  blue-side edge, walk-forward metrics, and a "ranking only" purpose note.
- New `src/fearless/planner/scorer.py`: snapshot loaded once from the warehouse; per-candidate
  contributions; points vs. an average legal option; reasons add up to the total.
- API: `GET /teams`, `GET /series/{id}/recommendations?team=&limit=`; candidates come from
  `Series.available` (Fearless locks + current game's picks/bans); 503 if the pipeline hasn't run.
- Real data: Cloud9 Kia vs FlyQuest (32 games): base 58% on blue; options from −1.3 to +3.0 points; top:
  Sylas, Renata Glasc, Ziggs (comfort + results). In game 2 those are locked; C9 on red → base 52%.
- Gaps found: no role awareness (data has no roles); the contested-champion penalty needs a closer look.
- 9 new tests (59 total).

## 2026-12-18 (win model): branch `feat/win-model`, from `feat/features`

- No `gh` and no GitHub token on this machine (installing the GitHub CLI was blocked), so pull requests are
  opened through prefilled GitHub links that the user clicks.
- New `src/fearless/models/` (`dataset.py`, `evaluate.py`, `win.py`) and `uv run fearless-train-win`.
- ML libraries (scikit-learn, pandas, MLflow, joblib) in a separate `ml` group; default for dev, never in
  the API image (`uv sync --no-default-groups` in the Dockerfile). CI installs all groups.
- **Walk-forward evaluation** by month, all models scored on the same 1,154 games:
  Elo formula 0.6288 / 65.8%; logistic (Elo + draft + context) 0.6306 / 65.3%; per-champion columns
  0.6564; boosted trees 0.6526. **No model beats Elo**; the promotion gate saved nothing.
- Fair attempts made before accepting it: per-champion features, regularization picked by time-ordered CV
  inside each training window. Both noted in ARCHITECTURE.
- Interpretation: with ~1,700 games, team strength dominates; drafts tilt games only slightly.
  Coefficients: comfort and "picks the opponent usually bans" help; blue side ≈ +3 points; first pick ≈ 0.
- MLflow: runs in `data/mlflow.db` (sqlite), artifacts in `data/mlartifacts`.
- Bug caught: `.gitignore` rule `models/` hid `src/fearless/models/`; now `/models/`.
- 6 new tests (50 total). sklearn 1.10 warns about its own internal use of `C`; filtered in the CLI.
- **Open decision for the planner:** use the logistic model's draft coefficients to *rank* options within a
  game (team strength is fixed within a game), while being honest that the effects are small.

## 2026-12-18 (late night): feature pipeline (branch `feat/features`, from `feat/ingestion`)

- `feat/ingestion` not merged yet, so `feat/features` branches from it.
- New package `src/fearless/features/` and command `uv run fearless-features` (about 7 s).
  One chronological pass; features read *before* each game is applied (tested).
- Champion strength: time-decayed (60-day half-life), win rate smoothed toward 50% (10-game prior).
  Team pools: 120-day half-life. Elo K = 32. All configurable via CLI flags (tuning belongs to the
  win-model branch, on a time-based split).
- Output: `game_features` (1,734), `pick_features` (17,340), snapshots (156 champions, 45 teams,
  3,854 team-champion pairs).
- **Baseline: Elo alone = 65.7% accuracy, log loss 0.631** (coin flip 0.693), 1,478 games.
- Sanity checks that match how the game works:
  - Comfort picks: champions the team hasn't played recently win 47.6%; 2–5 recent games: 52.2%.
  - **Fearless visible in the data:** "new" picks rise from 21.5% of picks in game 1 to 31.3% in game 5.
  - Cloud9 Kia: Elo 1,599 after 142 games; top pool Ezreal, Orianna, Rumble, K'Sante.
- Bug found by tests: smoothing divided by zero with no history and no prior; now returns 50%.
- 7 new tests (44 total).

## 2026-12-18 (night): ingestion pipeline (branch `feat/ingestion`)

- Workflow change: one branch per feature from now on; CI runs on every branch push; the user merges PRs.
- New package `src/fearless/ingest/` and command `uv run fearless-ingest` (about 12 s with all cores):
  feeds → 20-step drafts → engine replay → `data/warehouse.duckdb` (git-ignored).
- Result on the full data: 745 series (173 Bo1, 439 Bo3, 133 Bo5), 1,732 games `ok`, 2 `malformed`,
  4 `no_draft`, 2 `unverified` (after a broken game), 34 skipped bans, 34,680 draft rows.
- Format check: every series' game count fits its format except 2 Bo3s with one game (feed gaps,
  as the starter README warns).
- 15 new tests on synthetic feeds (no real data in tests or CI); 37 tests total.
- **Early stat (hint only):** 2026 blue side win rate 54.8% vs first-drafter win rate 51.0%
  (n = 451, ±2.3 pts). Suggests side > first pick under First Selection; the planner should quantify it.
- DuckDB note: in the installed version `con.sql(...)` results have no `fetchone()`; use `con.execute(...)`.

## 2026-12-18 (evening): First Selection support, engine validated on real data

- Done with Claude Code (JetBrains licenses not here yet). Confirmed by the user, who watched the
  2026 LEC season: First Selection and hard Fearless are how these leagues play.
- **Engine:** draft order now uses `DraftSlot` (FIRST/SECOND) instead of `Side`. `Game` stores
  `blue_team`, `red_team`, `first_pick_team`; `DraftAction` stores `team` + `slot`. New helpers:
  `drafter(slot)`, `side_of(team)`, `bans(team)`. `start_game(blue_team, first_pick_team=None)`
  defaults to blue drafting first (pre-2026).
- **API:** `POST /series/{id}/games` takes optional `first_pick_team`; actions and `next` show team,
  side and slot.
- Tests: 22 passing (8 new for First Selection).
- **Replayed all real series through the engine** (`scripts/explore/replay.py`): 1,732 / 1,736 games with
  drafts, 739 / 745 series end to end, **zero rule violations**. Excluded: 4 games without draft events,
  2 malformed drafts. 34 skipped bans filled in.
- Fix found while replaying: identify the first drafter by the **first pick**, not the first action
  (a skipped first ban made 8 games look wrong).
- **Stat for the pitch:** 2025: blue drafted first in 1,282 / 1,282 games. 2026: red drafted first in
  243 / 452 games (54%).

## 2026-12-18 (later): data downloaded and validated

- CI passes on GitHub with the plain-git checkout.
- Training/retention opt-out confirmed for Claude. LoL + meta sparse-cloned to `~/stl-hackathon-2026-grid-starter` (356 MB).
- Exploration script kept at `scripts/explore/validate_drafts.py` (no data inside; excluded from lint).

### What the data contains (LoL)
- 1,741 games, 745 series, 155 champions, 28 patches (15.1 – 16.17). Series that went to game 3+: 316.
- Cloud9 Kia appears in 53 series (LCS 2026).
- Every game's full draft is in the feed: `draftActions` in the final full `seriesState` (sequenceNumber,
  type ban/pick, drafter team id, champion id + name) and as `team-picked-character` / `team-banned-character`
  events. The **game id** of a draft event is `seriesState.games[-1].id`; `actor.state.game.id` is a *team* id.
- 461 `team-!picked/!banned-character` reversal events: apply them when replaying.

### Draft validation across all 1,740 games
- **Every multi-game series follows HARD Fearless**, in all 20 events (942 later games, 0 repeated picks).
  Fearless isn't an edge case; it's how these leagues are played. The rules engine's hard mode matches reality.
- 1,709 drafts complete (20 actions). 27 have 10 picks but only 8–9 bans: **skipped bans emit no event**,
  so ingestion must insert `None` bans at the right steps. 4 games have no draft events at all: exclude.
- 1,469 match our `DRAFT_ORDER` with blue = first drafter. 238 match only with sides swapped, all in 2026:
  **First Selection rule (2026)**: the team with priority chooses side *or* first pick; the other team
  gets the remaining choice. So the red-side team can draft first. 1 odd game in LCK Cup 2025: exclude.

### Consequences
- **Engine change needed:** draft order must use first/second drafter, independent of side.
  `start_game` needs both `blue_team` and `first_pick_team`. Side still matters as a model feature.
- **Product idea:** under First Selection, the planner can also advise the priority choice each game
  (side vs. first pick), given the series state. Not seen in last year's winners.

## 2026-12-18: CI fix, data source and its license

### CI
- First CI run failed: `actions/checkout` always creates a SHA-1 repo and can't fetch SHA-256 commits
  ("couldn't find remote ref <64-char sha>").
- Replaced it with a plain-git checkout (`git init --object-format=sha256`, shallow fetch of
  `github.sha`, token via `http.extraheader`). Tested the same commands locally against the real repo.

### Data
- Source: https://github.com/cloud9esports/stl-hackathon-2026-grid-starter (folder `lol/` + `meta/`).
- LoL coverage: 745 series, 1,741 games, LCK / LEC / LTA North+South / LCS, Jan 2025 – Oct 2026.
  745 `events_{seriesId}_grid.jsonl.zst` files, about 371 MB compressed (50–150× bigger uncompressed).
- Indexes: `lol/series.csv`; `meta/games.csv` (per game: patch, winner, sides, `session_valid`);
  `meta/rosters.csv` (player, champion per game); `meta/characters.csv` (champion IDs → names).
- Draft order is in the feeds: `team-picked-character` / `team-banned-character` events and `draftActions`.
- Caveats: 18 LoL series end `valid: false`; series `2885343` has two feed sessions (session 2 is junk);
  partial `seriesState` must be merged, `!` events undo earlier ones.

### Data license: decisions it forces
- **Never commit the data or derivatives containing it.** Data lives in a sibling clone
  (`STL_DATA_DIR`, default `../stl-hackathon-2026-grid-starter`). `.gitignore` extended with the
  organizers' list plus model weight formats.
- **Models trained on it** may only be used inside the project during the hackathon: weights are never
  committed or published; the demo goes offline after judging.
- **AI tools** may process the data only with training/retention opt-out enabled.
- Open question for organizers: may the public demo server hold derived stats and the trained model?
- The data can't be reused for MACHINE AGE or anything else after the hackathon.

### ML expectations adjusted
- 1,741 games is small for predicting wins from drafts. The pick model (~35k draft actions) is the
  stronger ML piece; the win model relies on team strength and smoothed champion priors.

## 2026-12-17: research, decisions, project skeleton

### Hackathon choice
- Went through all 147 open and upcoming hackathons on Devpost. Goals: learn ML/LLM training,
  DevOps and software architecture.
- **AWS Partnerships re:Imagined:** dropped. It is invite-only for employees of AWS Partner (APN) companies.
- **Cloud9 x JetBrains "Sky's The Limit" 2026:** chosen. Open to Spain, $25k prize pool, deadline
  Jan 12, 2027 11:00 PT. Registered.
- **MACHINE AGE** (Paramam, Jan 1 – Mar 31, 2027): planned next. Rules not read yet.

### Key rules (Cloud9)
- Must build with at least one JetBrains tool (IDE, Junie or Air). Stage 1 of judging is pass/fail on this.
  Commit `.idea/`, `.junie/` or `.air/` as evidence. Code written outside JetBrains tools doesn't count towards it.
- Submit: public repo with an open-source license visible in About, working demo link, text description,
  methodology write-up, YouTube video under 3 minutes, one category.
- Judging (equal weights): technological implementation, design, potential impact, quality of the idea, presentation.
- Bonus prize ($1k): "Best AI-Powered Workflow Story", a write-up of using Junie/Air. We use `AI_SHOWCASE.md`.
- Riot developer policies apply; any third-party data must be properly licensed.

### Product decision
- **Category 2 (LoL): Fearless series planner.** A plain draft assistant already won last year, so the
  angle is series-level planning under Fearless rules: what to pick now vs. save for later games.
- Combines the learning goals: trained models (win + pick), a planner, an LLM explanation layer,
  containerised services, CI, and an IaC deployment.

### Built
- `src/fearless/draft.py`: immutable Fearless Draft rules engine (hard/soft/off, 20-step pro draft order).
- `src/fearless/api.py`: FastAPI series lifecycle, in-memory storage.
- 14 tests (engine + API), all passing. Ruff lint and format clean.
- Dockerfile (uv, non-root, health check), docker-compose, GitHub Actions CI (lint, test, build, smoke test).
- MIT license, README, AI_SHOWCASE.md, TODO.md, docs/ARCHITECTURE.md, CLAUDE.md.

### Environment issues solved
- **The GitHub repo is SHA-256.** The local repo was re-created with `git init --object-format=sha256`
  to match. Watch for tools that don't support SHA-256 (CI checkout, IDE git integration).
- **SSH:** the global `~/.ssh/config` runs a corporate `step ssh check-host` for every host, which hangs
  for github.com. This repo has a local `core.sshCommand` that bypasses it and uses `~/.ssh/id_ed25519`.
  The global SSH config was not changed.
- The GitHub CLI (`gh`) is not installed, so CI results have to be checked on github.com.

### Open questions
- What exactly is in the GRID data, and is there enough of it to train on?
- What the Submission Specifics tab requires for Category 2.
- Team size and who does what.

### Next
- Download GRID data, explore it, decide on the training data plan.
- Confirm CI passes on GitHub.
- Move development into PyCharm + Junie/Air once the licenses arrive.
