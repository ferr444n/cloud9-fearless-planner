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

## Rules for working here
- After a session that changes things, add an entry at the top of DEVLOG.md and tick items in TODO.md.
- Never commit anything under `data/`: GRID data is licensed.
- Keep `draft.py` immutable: every transition returns a new `Series`. The planner depends on it.
- Evaluate models with time-based splits only.
- The LLM layer only explains planner output; it must not change rankings or add facts.

## Gotchas
- The repo is **SHA-256** (the GitHub repo was created that way). Some tools may not support it.
- Pushing uses a repo-local `core.sshCommand` that bypasses the global SSH config (a corporate
  `step` check hangs for github.com). Don't remove it.
- `gh` is not installed.
- For judging, the project must be built with JetBrains tools (IDE, Junie or Air): code written
  outside them doesn't count towards that requirement.
