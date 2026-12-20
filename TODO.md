# TODO

Deadline: **Jan 12, 2027, 11:00 Pacific (20:00 Spain)**. Target: submit on **Jan 11**.
Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). History: [DEVLOG.md](DEVLOG.md).

## Admin
- [x] Register on Devpost (Dec 17)
- [ ] Receive JetBrains codes by email (up to 5 business days; ask in Discord or email support@devpost.com if nothing by Dec 26)
- [ ] Redeem All Products Pack code first, then AI Ultimate (jetbrains.com/store/redeem)
- [ ] Join the Cloud9 Discord
- [ ] Read the **Submission Specifics** tab (blueprints, required output for Category 2)
- [x] Training/retention opt-out confirmed for Claude (required by the data license)
- [x] Clone the LoL data next to the project: `~/stl-hackathon-2026-grid-starter` (sparse `lol` + `meta`)
- [ ] Ask organizers in Discord: may the public demo server hold derived stats/model built from the data?
- [ ] Add teammates to the Devpost project
- [ ] Get MACHINE AGE overview and rules (starts Jan 1)

## Phase 0: setup (Dec 17–19)
- [x] Fearless Draft rules engine + tests
- [x] API skeleton
- [x] Dockerfile, docker-compose, GitHub Actions CI
- [x] MIT license, README, AI_SHOWCASE.md, public repo
- [x] CI checkout fixed for SHA-256 (plain git instead of actions/checkout)
- [x] Confirm CI passes on GitHub
- [ ] Confirm the MIT license shows in the repo's About section
- [ ] Open the project in PyCharm; commit `.idea/` (minus workspace files)
- [ ] Start logging Junie/Air usage in AI_SHOWCASE.md

## Phase 1: data and baseline (Dec 20–23)
- [x] Explore GRID data: fields, size, leagues, patches; validate drafts across the corpus (see DEVLOG Dec 18)
- [x] Decide on training data: GRID only (1,741 games); pick model is the main ML piece
- [x] Engine: decouple draft order from side (First Selection, 2026): `first_pick_team` separate from `blue_team`
- [x] Replay every real series through the engine: 1,732 games, no violations (`scripts/explore/replay.py`)
- [x] Ingestion: drafts from feeds, apply `!` reversals, insert skipped bans, skip invalid/odd games, validate every game with the engine (`uv run fearless-ingest`, branch `feat/ingestion`)
- [ ] Opt-out of training/retention in Junie/Air settings before they see the data
- [x] Ingestion with validation against the rules engine (DuckDB for now; Postgres later if the API needs it)
- [x] 156 vs 155 champion names: Graves, drafted once, is missing from GRID's `meta/characters.csv` (harmless: we key on names)
- [ ] Add `postgres` and `mlflow` to docker-compose
- [x] Feature pipeline v1: champion strength (time-decayed), team pools, Elo, as-of each game (branch `feat/features`)
- [x] Baseline: Elo alone = 65.7% accuracy, log loss 0.631
- [x] Win models evaluated walk-forward (log loss, Brier, accuracy, calibration); none beats Elo (branch `feat/win-model`)
- [x] MLflow tracking for every run (`data/mlflow.db`)
- [x] Decided: rank options with the logistic model's draft weights, labelled as small effects (branch `feat/draft-scorer`)

## Holiday buffer (Dec 24–26)

## Phase 2: core product (Dec 27 – Jan 2)
- [ ] Win model v2: tune Elo (K, home-region, season reset) and revisit draft features; boosted trees already tried
- [x] Pick and ban model: conditional logit, `fearless-train-picks`, `GET /series/{id}/predictions` (branch `feat/pick-model`)
- [ ] Series planner: current-game scoring + Monte Carlo over remaining games
- [ ] Planner: First Selection advice (side vs. first pick) for the team with priority
- [x] `GET /series/{id}/recommendations` and `GET /teams` (draft scorer)
- [x] **Roles:** inferred from map positions + each player's usual role; scorer suggests open roles only, `role=` filter (branch `feat/roles`)
- [ ] Revisit the "contested champion" penalty (−0.12 per SD): real effect or blind-pick artefact?
- [ ] Move API storage from memory to Postgres
- [x] Web UI v1 for coaches: draft board + recommendations + opponent predictions, first HTML and CSS only (branch `feat/web-ui`)
- [x] UI rebuilt in React and TypeScript, with champion images and team logos (branch `feat/react-ui`)
- [x] Reasons behind each suggestion, and a win chance for the draft (branch `feat/draft-odds`)
- [ ] Before the public demo or video: permission for the Cloud9 and JetBrains logos, or leave them out
- [x] Validation on hidden series and patch-aware pick and ban model (branch `feat/patch-aware`)
- [ ] Ask the organizers whether newer match data is coming: it ends at patch 16.17
- [x] Patch, player, synergy and opponent features, each tested on its own (branch `feat/player-features`)
- [ ] Win chance: try a team rating that follows the players (closest to helping, not proven)
- [ ] Live series: let the models learn from the games already played in it
- [ ] Accounts also need CSRF protection on the forms
- [ ] Accounts and permissions, after the UI: coach (tied to one team) and admin (every team against every team)

## Phase 3: polish and deploy (Jan 3–7)
- [ ] Opponent scouting page
- [ ] LLM explanations (optional at runtime, cached)
- [ ] Terraform + VM + Caddy deployment; public demo URL
- [ ] Model eval gate in CI
- [ ] Logs and basic metrics
- [ ] Stretch: transformer draft model

## Phase 4: submission (Jan 8–11)
- [ ] Feature freeze (Jan 8)
- [ ] End-to-end test of the deployed demo
- [ ] Record demo video (< 3 min, public on YouTube, no copyrighted music)
- [ ] Text description: features + which JetBrains tool did what
- [ ] Methodology write-up
- [ ] Finish AI_SHOWCASE.md (bonus prize)
- [ ] Submit on Devpost, Category 2 (Jan 11)

## Later
- [ ] MACHINE AGE hackathon (Jan 1 – Mar 31): plan once rules are in
