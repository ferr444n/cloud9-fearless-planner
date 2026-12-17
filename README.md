# Fearless Planner

A series-level draft planner for League of Legends coaching staff, built for the
Cloud9 x JetBrains "Sky's The Limit" Hackathon 2026 (Category 2: LoL Macro Scouting & Draft Management).

Under Fearless Draft, champions picked earlier in a series are locked for later games, so a
coach has to plan picks across the whole best-of-3 or best-of-5, not one game at a time.
Fearless Planner tracks the series, enforces the rules, and (coming next) recommends which
champions to use now and which to save, based on a win-probability model trained on pro match data.

## Status

- [x] Fearless Draft rules engine (hard, soft and off modes), fully tested
- [x] HTTP API
- [x] Docker image and CI
- [ ] GRID data ingestion
- [ ] Draft win-probability model
- [ ] Series planner (search over the remaining games)
- [ ] Coach-facing web UI
- [ ] LLM explanations of recommendations

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run uvicorn fearless.api:app --reload   # http://localhost:8000/docs
```

With Docker:

```bash
docker compose up --build
```

## JetBrains tools used

To be filled in as we go: which IDE, Junie or Air did what. See [AI_SHOWCASE.md](AI_SHOWCASE.md).

## License

MIT, see [LICENSE](LICENSE).
