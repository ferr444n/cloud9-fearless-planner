# Architecture

Fearless Planner turns professional match data into draft recommendations that account for the
whole series, not just the current game. This document describes the target design. Parts that
exist today are marked **(built)**; the rest is planned and tracked in [TODO.md](../TODO.md).

## Pipeline overview

```mermaid
flowchart LR
    subgraph Sources
        GRID[GRID esports data<br/>LoL series + events]
        EXT[Other licensed data<br/>optional]
    end

    subgraph Offline["Offline pipeline (batch)"]
        ING[1. Ingestion<br/>normalise + validate]
        DB[(Postgres<br/>match warehouse)]
        FEAT[2. Feature pipeline<br/>pools, synergy, tendencies]
        TRAIN[3. Training<br/>win model + pick model]
        EVAL{Eval gate<br/>beats current?}
        REG[(MLflow<br/>runs + model registry)]
    end

    subgraph Online["Online (serving)"]
        ENGINE[Fearless rules engine<br/>built]
        PLAN[4. Series planner<br/>search over remaining games]
        EXPL[5. Explanation layer<br/>LLM, facts only]
        API[6. FastAPI<br/>built]
        WEB[7. Coach web UI]
    end

    GRID --> ING
    EXT --> ING
    ING --> DB --> FEAT --> TRAIN --> EVAL
    EVAL -- yes --> REG
    EVAL -- no --> TRAIN
    REG --> PLAN
    DB --> PLAN
    ENGINE --> PLAN --> EXPL --> API
    ENGINE --> API
    API <--> WEB
```

## Components

### 1. Ingestion (`src/fearless/ingest/`) **(built)**
- Reads GRID files from a separate clone of the starter repo, next to this project
  (`STL_DATA_DIR`, default `../stl-hackathon-2026-grid-starter`). The data is licensed and is never
  committed or copied into this repo.
- Starts from the indexes (`lol/series.csv`, `meta/games.csv`, `meta/rosters.csv`), then streams
  each `.jsonl.zst` feed for draft order (`team-picked-character`, `team-banned-character`) and,
  later, macro events. Respects GRID's `valid` flag and the multi-session caveats.
- Normalises them into tables: `teams`, `series`, `games`, `draft_actions`, `player_games`
  (player, champion, inferred role), `champion_roles`, and later `game_events` for macro scouting.
- **Roles** (`ingest/roles.py`): GRID leaves `players[].roles` empty, so roles are inferred. Map
  areas from 1.5 to 8 minutes give each game's guess (jungle, then top, then mid; bot vs support
  by gold); then each player gets their usual role across all games, which fixes lane swaps. On the
  full data: 17,255 player-games use the usual role, 60 the game's own guess, 102 unknown; the
  game's guess agrees with the final role 92.9% of the time.
- Idempotent: keyed by GRID ids, so re-running it never duplicates rows.
- Validates every game against the rules engine: 20 draft steps, no duplicate champions, and
  Fearless locks respected. Games that fail are logged and skipped, not silently loaded.
- Draft reconstruction rules learned from the data: the game id is `seriesState.games[-1].id`;
  apply `!` reversal events; the first drafter is the team that makes the **first pick** (a skipped
  first ban makes the first action misleading); skipped bans emit no event, so insert `None` where
  an expected ban is missing.
- Output today: a local DuckDB warehouse (`data/warehouse.duckdb`) with tables `series`, `games`
  (incl. `first_pick_team_id`, `status`), `draft_actions` (20 rows per game, `null` champion = skipped
  ban), `teams`, `champions`. Rebuilt from scratch on every run (`uv run fearless-ingest`).
- The served stack will move to Postgres when the API needs shared storage.
- Code: `feed.py` (stream one feed, extract draft actions), `drafts.py` (align to 20 steps, replay
  through the engine, status per game), `warehouse.py` (DuckDB), `__main__.py` (CLI, parallel scan).

### 2. Feature pipeline (`src/fearless/features/`) **(built)**
- **Champion strength per patch:** pick, ban and win rates with smoothing for small samples.
- **Team and player pools:** what each team and player plays, weighted towards recent games.
- **Synergy and counters:** pairwise win-rate lift for same-team and opposite-team champions.
- **Team strength:** Elo-style rating, so the model separates "good draft" from "good team".
- **Opponent tendencies:** first-pick priorities, ban targets, and what they save for later games.
- Every feature is computed **as of** the game date (only earlier games are used), to avoid leakage.

Built so far (`uv run fearless-features`):
- `state.FeatureState`: one chronological pass; time-decayed counters (champions: 60-day half-life,
  teams: 120 days), win rates smoothed toward 50% (10-game prior), Elo (K = 32).
  `build.iter_with_state` yields each game with the state *before* it: the only way training rows
  are built, so leakage is structurally impossible (and tested).
- Tables: `game_features` (Elo, series score, Fearless locks so far), `pick_features` (per pick:
  champion strength, the team's history with it, how much the opponent bans/plays it),
  `champion_snapshot`, `team_snapshot`, `team_pool_snapshot` (state after the last game).
- **Baseline:** Elo alone predicts the winner in 65.7% of games (log loss 0.631 vs 0.693 for a coin
  flip; 1,478 games where both teams had 10+ prior games). The win model must beat this.
- Not built yet: synergy and counter pairs (sparse with 1,741 games; revisit in the win model).

### 3. Training (`src/fearless/models/`) **(win model built)**
Two models:

- **Win model:** P(blue wins | both drafts, team strength, patch).
  - Baseline: logistic regression on champion one-hots per side + Elo difference.
  - Next: gradient-boosted trees (LightGBM) with synergy and counter features.
  - Stretch: small transformer over the ordered draft sequence.
- **Pick model:** P(next pick or ban | draft state, team pool). Used to simulate the opponent.

Evaluation rules:
- **Time-based split:** train on older games, test on the newest ones (never random splits).
- Metrics: log loss, Brier score and calibration curve first; accuracy only as a sanity check.
  A coach tool needs honest probabilities more than a high hit rate.
- Every run is tracked in MLflow (params, metrics, artifacts).
- **Eval gate in CI:** a new model is promoted only if it is not worse than the current one on the
  holdout set.

Expectation: the dataset has **1,741 LoL games** (745 series, LCK, LEC, LTA and LCS, 2025–2026).
That is small for predicting wins from drafts, so the win model leans on team strength and
smoothed champion priors, and its probabilities will be modest. The pick model has far more
examples (about 20 draft actions per game, roughly 35,000), so it is the stronger ML component.
Simple, well-calibrated models will likely beat deep ones; the transformer is a learning exercise.

**Win model results** (`uv run fearless-train-win`, walk-forward by month, 1,154 test games where
both teams had 10+ prior games):

| Model | Log loss | Brier | Accuracy | Calibration error |
|---|---:|---:|---:|---:|
| `elo_raw` (Elo formula) | 0.6288 | 0.2191 | 65.8% | 0.034 |
| `elo_logistic` | 0.6310 | 0.2195 | 65.1% | 0.029 |
| `logistic` (Elo + draft + context) | 0.6306 | 0.2194 | 65.3% | 0.027 |
| `champions` (+ per-champion columns) | 0.6564 | 0.2322 | 61.7% | 0.022 |
| `boosted` (gradient-boosted trees) | 0.6526 | 0.2277 | 62.7% | 0.059 |

- Regularization is chosen by time-ordered CV inside each training window (`LogisticRegressionCV`
  + `TimeSeriesSplit`), never on the test month.
- **Promotion gate:** a model is saved for the planner only if it beats the better Elo model.
  None does yet.
- Logistic coefficients (log-odds per SD, + favors blue): Elo +0.65, champion presence −0.12,
  team win rate with the champion +0.09, comfort +0.085, opponent's ban share +0.085, game number
  +0.084, champion win rate +0.06, first pick ≈ 0, intercept (blue side) +0.12 ≈ +3 points.
- Runs tracked in MLflow (`data/mlflow.db`, artifacts in `data/mlartifacts`; both git-ignored).
- ML libraries live in the `ml` dependency group; the API image installs no groups.

**Pick model results** (`uv run fearless-train-picks`, walk-forward by month, about 12,100 decisions
each, about 135 legal champions per decision). "Claimed" is the probability the model gives its own
top 5: it should match how often the top 5 is right.

| Next pick | Log loss | Top 1 | Top 5 | Claimed | Top 10 |
|---|---:|---:|---:|---:|---:|
| Uniform | 4.896 | 0.8% | 3.8% | 3.8% | 7.5% |
| Popularity | 3.867 | 7.2% | 28.6% | 22.5% | 46.1% |
| **Conditional logit (served)** | 3.314 | 13.8% | 45.0% | 45.5% | 65.0% |
| Boosted trees | 3.248 | 14.6% | 48.0% | 40.3% | 67.9% |

| Next ban | Log loss | Top 1 | Top 5 | Claimed | Top 10 |
|---|---:|---:|---:|---:|---:|
| Uniform | 4.934 | 0.7% | 3.6% | 3.6% | 7.2% |
| Popularity | 3.733 | 10.4% | 38.4% | 21.3% | 55.7% |
| **Conditional logit (served)** | 3.239 | 14.1% | 48.0% | 48.3% | 67.6% |
| Boosted trees | 3.177 | 14.8% | 48.8% | 44.2% | 69.3% |

- Conditional logit: a linear score per legal champion, softmax within the decision. Picks and bans
  have separate weights. 13 features: meta rates, both teams' habits, role fit, early-phase versions.
- Served although the trees rank slightly better: its probabilities are honest, it is 13 readable
  weights in JSON, and the API needs no scikit-learn. (The trees train on sampled negatives, which
  probably explains part of their calibration gap.)
- One feature implementation (`features/candidates.py`) for training and the API; a test checks that
  both give identical features for the same draft.
- Caveats: the log features were chosen on the same test months, so expect slightly worse results on
  new games. Features only use games that had already finished, roles included
  ([FEATURES.md](FEATURES.md)).

License constraints on models (data license section 3(d)): trained models may be used only inside
this project and only during the hackathon. Weights are never committed or published.

### 4. Series planner (`src/fearless/planner/`) **(draft scorer built)**
Answers "what should we pick now, and what should we save?"

- Input: current series state from the rules engine + both teams' pools + the models.
- For the current game: score each legal candidate with the win model, using the pick model to
  anticipate the opponent's replies (shallow beam search).
- For the series: Monte Carlo rollouts of the remaining games under Fearless locks. The **cost of
  using a champion now** is the expected drop in our win probability in later games without it.
- Output: top-k candidates, each with win-probability impact now, impact on later games, and the
  numbers behind it.

**Built: draft scorer** (`planner/scorer.py`, `GET /series/{id}/recommendations`).
- Decision (user, Dec 18): rank options with the logistic model's draft weights, and say clearly
  that each choice moves the odds by a few points. Team strength is fixed within a game, so a model
  that doesn't beat Elo at predicting winners can still rank draft options.
- `fearless-train-win` exports the weights in raw units to `data/models/draft_scorer.json` (JSON, so
  the API needs no scikit-learn).
- A candidate's contribution = weight × its share of each per-team feature (averages ÷ 5, sums × 1),
  from the team's point of view. Reported in percentage points vs. an average legal option, with a
  per-feature breakdown that adds up to the total.
- Base win chance = Elo formula + blue-side edge (+0.12 log-odds ≈ 3 points) when the side is known.
- Real data check: options for Cloud9 Kia span about −1.3 to +3.0 points; game 2 correctly drops
  champions picked in game 1 and allows champions only banned in game 1.
- **Roles** (`planner/roles.py`): the team's picks get their most likely roles (all assignments
  tried, at most 120); a candidate is suggested only if it lands in an open role it plays in at
  least 10% of its games. Picks already made may move to make room (flex picks such as Poppy), but
  only to roles they also really play; the option lists those moves.

### 5. Explanation layer (`src/fearless/explain/`)
- Turns the planner's structured output into a short explanation for coaches.
- The LLM only explains: it receives the computed numbers and may not introduce new facts or change
  the ranking. Responses are cached by input hash.
- Optional at runtime: the tool must work without it.

### 6. API (`src/fearless/api.py`) **(built)**
- FastAPI. Today: series lifecycle (create, start game, pick/ban, record result) with Fearless
  validation, in-memory storage.
- Also: `/teams`, `/series/{id}/recommendations` and `/series/{id}/predictions` (a team's likely next
  pick or ban).
- Next: team pool and scouting endpoints, Postgres storage, accounts (coach of a team, admin).

### 7. Coach web UI (`web/` and `src/fearless/web/`) **(built)**
- **App (`web/`):** React, TypeScript and Vite, with no other runtime libraries. It only displays and
  sends actions: draft rules and model logic stay in Python.
- **Data:** `GET /series/{id}/board?us=a|b` (`board.py`) returns everything the board shows for one team.
- **Stale screens:** each action carries the board version it was decided on. If the draft has moved on,
  the server answers 409, changes nothing, and the app reloads the board.
- **Several screens:** open boards ask `GET /series/{id}/version` every 2 seconds and reload when it
  changed. Simple, and enough for a staff of a few people; WebSockets would add state on the server.
- **One server:** FastAPI serves the built app (`web/dist`). A strict CSP only allows files and requests
  from our own address. The Docker image builds the app in a Node stage.
- **Images:** `fearless-assets` stores them in `data/assets/`. Without them the app shows initials.
- **Win chance (`planner/odds.py`):** Elo and side, then each pick adds its log-odds against the average
  champion that fitted at that moment. `rank` uses the same comparison, so a suggestion's points are
  what the pick then adds. `fearless-check-draft` tests it on past games: no clear gain over Elo, and
  the board says so.
- **Feature groups:** patch, player, synergy and opponent ([FEATURES.md](FEATURES.md)). `models/served.py`
  says which ones the live models use; `fearless-compare` decides which deserve it.
- **Evidence (`planner/evidence.py`):** records of players, pairs, lanes and bans, shown without points.
- **Patches:** the pick and ban model has the rates on the current patch, next to the long-run ones.
  `patches.py` reads Riot's notes and marks champions changed since our data stops. The notes add no
  points: they didn't improve predictions ([VALIDATION.md](VALIDATION.md)).
- **Reasons (`planner/explain.py`):** plain season records next to the points of each feature.
- "Worth banning" = P(opponent picks it next) × win points it gives them. This ordering is a
  heuristic: the two parts are evaluated separately, their product is not.
- Next: opponent scouting page (pools, tendencies, what they have left), accounts.

### Fearless rules engine (`src/fearless/draft.py`) **(built)**
- Immutable state: every action returns a new `Series`, so the planner can explore branches
  without copying or undoing.
- Teams are tracked by name, not side, because sides change between games.
- Modes: `hard` (picks lock for both teams), `soft` (picks lock for the team that made them),
  `off`. Bans never carry over.
- Draft order is defined by draft slot (first/second drafter), not by side: since the 2026 First
  Selection rule, the red side can draft first. Each game stores `blue_team`, `red_team` and
  `first_pick_team`.
- Validated against the real data: 1,732 games replayed with no violations
  (`scripts/explore/replay.py`).

## Infrastructure and delivery

```mermaid
flowchart LR
    DEV[Developer<br/>JetBrains IDE + Junie/Air] -->|push| GH[GitHub]
    GH --> CI[GitHub Actions<br/>lint, test, build, smoke]
    CI -->|later| GATE[Model eval gate]
    CI -->|main| IMG[Container images]
    IMG --> VM[Cloud VM<br/>Docker Compose + Caddy TLS]
    TF[Terraform] -->|provisions| VM
    VM --> OBS[Logs + metrics]
```

- **Local:** `docker compose up` runs the whole stack. Target services: `api`, `web`, `postgres`,
  `mlflow`.
- **CI (built):** ruff lint and format check, pytest, Docker build, container smoke test.
- **Deployment (planned):** one small cloud VM provisioned with Terraform, running Docker Compose
  behind Caddy for HTTPS. The hackathon requires a public demo link.
- **Observability (planned):** structured JSON logs, request latency and recommendation timing.

## Key decisions

| Decision | Why |
|---|---|
| Immutable rules engine | The planner explores thousands of branches; immutability makes that safe and simple. |
| Time-based evaluation split | Random splits leak future meta into training and overstate accuracy. |
| Calibration over accuracy | Coaches act on the probabilities, so they must be honest. |
| LLM explains, never decides | Recommendations stay reproducible and testable; the LLM cannot invent stats. |
| Postgres for serving, DuckDB for exploration | Fast local analysis without running a server; a real database for the deployed app. |
| Single VM, not Kubernetes | Right size for a hackathon demo; the same images could move to Kubernetes later. |
