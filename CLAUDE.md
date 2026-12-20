# Fearless Planner

League of Legends Fearless Draft series planner, built for the Cloud9 x JetBrains hackathon
(Category 2). Deadline Jan 12, 2027, 11:00 Pacific; we aim to submit Jan 11.

Read first: [DEVLOG.md](DEVLOG.md) (history and decisions), [TODO.md](TODO.md) (what's next),
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (design).

## Commands
- `uv sync`: install
- `uv run pytest -q`: tests
- `uv run ruff check . && uv run ruff format --check .`: lint
- `uv run uvicorn fearless.api:app --reload`: dev server (docs at /docs)
- `docker compose up --build`: full stack
- Web app, in `web/`: `npm ci`, `npm run build` (served at /), `npm run dev`, `npm test`
- `uv run fearless-assets`: champion images (`--event-logos` for private use)
- `uv run --group ml fearless-compare`: does each feature group help? Old against new (about 13 min)
- `uv run --group ml fearless-validate`: exam on the latest 15 series, hidden from training
- `uv run fearless-patches`: download and read new patch notes
- `uv run --group ml fearless-check-draft`: test the draft win chance on past games (15 s)

- Data pipeline, in order: `uv run fearless-ingest`, `fearless-features`, `fearless-train-win`,
  `fearless-train-picks` (about 6 minutes)

## Data (licensed: read before touching it)
- GRID data lives in a separate clone **next to** this repo: `../stl-hackathon-2026-grid-starter`,
  overridable with the `STL_DATA_DIR` env var. Never copy it into this repo.
- Never commit data or anything derived from it that contains it: `.zst`, `.jsonl`, CSV copies,
  Parquet, DuckDB/SQLite, caches, **trained model weights**. `.gitignore` covers these; still check
  `git diff --cached --name-only` before every commit, and never blindly `git add .`.
- Trained models may only be used inside this project, during the hackathon (license 3(d)).
  Never publish weights (no Hugging Face, no release assets).
- AI tools may process the data only with training/retention opt-out enabled (license 4(c)).
- The license ends with the hackathon: the demo goes offline after judging (around Feb 8, 2027).
- Docs: `../stl-hackathon-2026-grid-starter/README.md` (format, recipes, caveats) and `AGENTS.md`.
  Read `lol/series.csv` and `meta/*.csv` first; open feeds by streaming, never decompress the corpus.

## Git workflow
- One branch per feature, from an up-to-date `main`: `feat/<name>` (e.g. `feat/ingestion`),
  `fix/<name>` for fixes, `docs/<name>` for docs only. Never commit features straight to `main`.
- Commit with explicit paths, check `git diff --cached --name-only` first (data rule above).
- Push the branch; CI runs on every branch push. The user opens and merges pull requests on GitHub
  (`gh` isn't installed). Never merge into `main` yourself.

## Rules for working here
- The web app (`web/`, React + TypeScript) only displays and sends actions. Draft rules and model logic
  stay in Python (`src/fearless/web/board.py` decides what the board shows). No outside requests: the
  CSP blocks them.
- Images live in `data/assets/` and are never committed. No team logos (user's decision). Cloud9 and
  JetBrains logos (`--event-logos`) are for private use: not in a public demo, video or screenshot
  without permission. Keep Riot's legal notice in the app's footer.
- After a session that changes things, add an entry at the top of DEVLOG.md and tick items in TODO.md.
- Keep `draft.py` immutable: every transition returns a new `Series`. The planner depends on it.
- Features only use games that had finished before the game started. `tests/test_point_in_time.py`
  must pass after any feature change. Follow players by ID.
- New feature groups go in `features/groups/`, and into `models/served.py` only if `fearless-compare`
  shows a gain that isn't luck. Always show sample sizes on the board.
- Evaluate models with time-based splits only. Choose between versions on games before Aug 15, 2026;
  `fearless-validate` is the exam, not a tuning tool. Results go in docs/VALIDATION.md, bad ones too.
- After changing `FEATURES` in `candidates.py`, rerun `fearless-train-picks`: old weights don't load.
- Patch notes (`data/patches/`) are Riot's text: never commit them.
- The LLM layer only explains planner output; it must not change rankings or add facts.

## Gotchas
- The repo is **SHA-256** (the GitHub repo was created that way). Some tools may not support it.
- Pushing uses a repo-local `core.sshCommand` that bypasses the global SSH config (a corporate
  `step` check hangs for github.com). Don't remove it.
- `gh` is not installed.
- For judging, the project must be built with JetBrains tools (IDE, Junie or Air): code written
  outside them doesn't count towards that requirement.
