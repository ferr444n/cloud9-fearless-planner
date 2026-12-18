# Dev log

Newest first. Each entry: what was done, what was decided and why, and what's next.
A new session should read this, then [TODO.md](TODO.md).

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
