# Fearless Planner

**Plan the whole series, not just the next draft.**

Fearless Planner is a draft planning tool for League of Legends coaching staff playing under
Fearless Draft rules. Built for the Cloud9 x JetBrains "Sky's The Limit" Hackathon 2026,
Category 2: LoL Macro Scouting & Draft Management.

> Status: early development. The rules engine, API and delivery pipeline work; the models,
> planner and web UI are in progress. See [TODO.md](TODO.md).

## The problem

In Fearless Draft, a champion picked in one game of a series can't be picked again later in that
series. That changes draft prep from "what's our best draft this game?" to "how do we spend our
champion pool across up to five games?"

- Pick your best champion in game 1 and you may not have it when the series is on the line.
- Save it too long and you may lose the series before you get to use it.
- The opponent faces the same trade-off, and their remaining pool shrinks every game.

Coaches track this today in spreadsheets, by hand, between games and under time pressure.

## What Fearless Planner does

| Feature | Status |
|---|---|
| Tracks a best-of-1/3/5 series and enforces Fearless rules (hard, soft or off) | Done |
| Supports the 2026 First Selection rule (red side can draft first) | Done |
| Shows which champions are locked for each team at any point | Done |
| HTTP API for the full series lifecycle | Done |
| Data pipeline: GRID feeds → validated drafts in a local DuckDB warehouse | Done |
| Feature pipeline: champion strength, team Elo, team pools, as of each game | Done |
| Win-probability model for drafts, evaluated walk-forward and tracked in MLflow | Evaluated: drafts add little beyond team strength (see below) |
| **Opponent prediction:** a team's most likely next pick or ban, with probabilities | Done: the real champion is in the top 5 about 45–48% of the time |
| **Draft scorer:** ranks the champions a team can legally pick now, with reasons | Done |
| **Roles:** each player's role inferred from map positions (GRID leaves it empty); suggestions only fill open roles | Done |
| **Series planner:** which champions to use now and which to save, with the cost of each | Planned |
| Plain-language explanations of each recommendation | Planned |
| **Coach board:** live draft, best options, opponent's likely move, Fearless locks. React and TypeScript, live on several screens | Done |
| Opponent scouting page, coach and admin accounts | Planned |

## How it works

```mermaid
flowchart LR
    D[Pro match data<br/>GRID] --> P[Data + features]
    P --> M[Trained models<br/>win + opponent pick]
    M --> S[Series planner]
    R[Fearless rules engine] --> S
    S --> E[Explanations]
    E --> U[Coach UI]
```

1. **Data:** professional matches are loaded, validated and turned into features: champion
   strength per patch, team and player pools, synergies and counters, team strength.
2. **Models:** a win-probability model scores drafts; a pick model predicts what the opponent
   will do. Both are evaluated on the most recent games only, and judged on calibration,
   because coaches act on the probabilities.
3. **Planner:** for each legal candidate, the planner estimates the win-probability gain now and
   the cost of losing that champion in the remaining games, by simulating them.
4. **Explanation:** a language model turns the planner's numbers into a short explanation. It
   can't change the ranking or add facts.

Full design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## The coach board

Build the app once (needs Node 18.18 or newer), download the champion images, and start the server:

```bash
cd web && npm ci && npm run build && cd ..
uv run fearless-assets
uv run uvicorn fearless.api:app
```

Open <http://localhost:8000>, choose the teams, then record each pick and ban as it happens: click a
champion, or type part of the name and press Enter (`/` jumps to the search).

- **The draft** shows both teams' picks and bans. Empty slots show their number in the draft order.
- **Our best picks** ranks champions for our open roles. On our ban turns it becomes **Worth
  banning**: likely opponent picks that help them, ordered by likelihood × win chance gained.
- **Why** opens the evidence behind a suggestion: the team's record with the champion, how pro teams do
  with it lately, how contested it is, and how often the opponent bans it, each with its points.
- **Win chance** starts from team strength and side; every pick then moves it by its points.
- **Their likely next move** comes from the pick and ban model.
- **Undo** takes back anything, including a result.
- Several people can open the same board: changes appear on every screen within about 2 seconds.

To work on the app, keep the server running and start `npm run dev` in `web/`: it reloads on save.

### Images and rights

Images are downloaded to `data/assets/`, which is never committed and never in the Docker image.

- **Champions** come from Riot's Data Dragon. Riot's policy allows this with its legal notice, which
  the app shows at the bottom.
- **Cloud9 and JetBrains logos** need their permission before we show them in public, so the app writes
  "Cloud9 × JetBrains" as text. For private use, `uv run fearless-assets --event-logos` downloads them,
  and running it without the option removes them.

### Does it work?

`uv run --group ml fearless-validate` hides the latest 15 series and replays them. The champion really
picked was in our top 5 54.7% of the time (most popular champions: 22.1%), and for bans 58.4% (28.6%).
Without fresh data, bans drop to 38.2%. The draft doesn't help predict the winner. All results, good
and bad: [docs/VALIDATION.md](docs/VALIDATION.md). What the models look at:
[docs/FEATURES.md](docs/FEATURES.md).

`uv run fearless-patches` reads Riot's patch notes. The board marks champions that changed since the
patch our data stops at.

### Can you trust the win chance?

Use it to compare options, not as a forecast. `uv run --group ml fearless-check-draft` replays past
games with only what was known before each one (1,154 games):

| Prediction | Log loss (lower is better) | Accuracy |
|---|---|---|
| Team strength and side | 0.6273 | **66.1%** |
| The same, plus the draft | 0.6268 | 65.5% |

The gain is 0.0005 (95% range: −0.0031 to +0.0037), so it could be zero. The board says so next to the
number. Shown as
past records, without points: who plays the champion, pairs and lane matchups. Not counted: saving
it for later.

## Quick start

Requirements: Python 3.12+ and [uv](https://docs.astral.sh/uv/). Docker is optional.

```bash
git clone git@github.com:ferr444n/cloud9-fearless-planner.git
cd cloud9-fearless-planner
uv sync
uv run pytest -q
uv run uvicorn fearless.api:app --reload
```

Open http://localhost:8000/docs for the interactive API docs.

With Docker:

```bash
docker compose up --build
```

## Using the API

Create a best-of-5 series under hard Fearless rules:

```bash
curl -s -X POST localhost:8000/series \
  -H 'content-type: application/json' \
  -d '{"team_a": "C9", "team_b": "TL", "best_of": 5, "mode": "hard"}'
```

Then, with the returned `id`:

```bash
# Start game 1 with C9 on blue side (blue drafts first by default)
curl -s -X POST localhost:8000/series/$ID/games -d '{"blue_team": "C9"}' -H 'content-type: application/json'

# Under First Selection (2026), the red-side team can draft first:
# -d '{"blue_team": "C9", "first_pick_team": "TL"}'

# Each call makes the next ban or pick in draft order. null skips a ban.
curl -s -X POST localhost:8000/series/$ID/actions -d '{"champion": "Azir"}' -H 'content-type: application/json'

# After the draft, record the winner
curl -s -X POST localhost:8000/series/$ID/result -d '{"winner": "C9"}' -H 'content-type: application/json'
```

Every response returns the full series state: score, games, whose turn is next, and the
champions locked for each team. Illegal actions return `422` with the reason.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/series` | Create a series |
| GET | `/series/{id}` | Series state |
| POST | `/series/{id}/games` | Start the next game: blue-side team, and optionally the team that drafts first |
| POST | `/series/{id}/actions` | Next ban or pick |
| POST | `/series/{id}/result` | Record the game winner |
| GET | `/teams` | Teams known from the data, strongest first (use these names in a series) |
| POST | `/series/{id}/undo` | Take back the last result, pick, ban or game start |
| GET | `/series/{id}/board?us=a` | Everything the coach board shows, for team a or b |
| GET | `/series/{id}/predictions?team=…` | What `team` will probably pick or ban next |
| GET | `/series/{id}/recommendations?team=…&role=…` | Rank the champions `team` can legally pick now, for its open roles (`role` optional: TOP, JUNGLE, MID, BOT, SUPPORT) |

Recommendations need the data pipeline to have run (`fearless-ingest`, `fearless-features`,
`fearless-train-win`); otherwise the endpoint returns `503`. Each option shows how many
percentage points it moves the team's win chance compared with an average available pick, and why
(comfort, results with it, champion strength, whether the opponent usually bans it). The response
says plainly that these effects are small: team strength decides most games.

Suggestions only fill roles the team still has open. Each option shows its role, how often the
champion plays it, and any flex pick that would move to make room (for example, Renata Glasc
support with Poppy moving to jungle). The response also lists the team's picks with their likely
roles and the roles still open.

`GET /series/{id}/predictions?team=…` returns the most likely champions for that team's next pick or
ban, with probabilities and roles. Ask it about the opponent. It needs `fearless-train-picks` to have
run, and returns `409` if there is no game in progress or the team has no actions left.

### Fearless modes

| Mode | Rule |
|---|---|
| `hard` | A champion picked in an earlier game is unavailable to both teams |
| `soft` | A champion picked in an earlier game is unavailable to the team that picked it |
| `off` | Standard tournament draft, nothing carries over |

Bans never carry over between games. Teams are tracked by name, so the rules hold when teams
swap sides.

### First Selection (2026)

Since 2026, the team with priority chooses **either** its side **or** to draft first, and the other
team gets the remaining choice. So the draft order (first or second drafter) is independent of the
side. The engine models both: `blue_team` sets the sides, `first_pick_team` sets who drafts first
(default: blue, the rule before 2026). In the 2026 LEC and LCS games in our dataset, the red side
drafted first in 54% of games.

### Tested against real matches

Every professional series in the hackathon dataset (LCK, LEC, LTA, LCS, 2025–2026) has been replayed
through the engine: 1,732 games across 739 series, with no rule violations. Every multi-game series
in the data was played under hard Fearless rules.

## Project layout

```
src/fearless/
  draft.py        Fearless rules engine (immutable series state)
  api.py          FastAPI app
  ingest/         GRID feeds → validated drafts → DuckDB warehouse
  features/       As-of features: champion strength, Elo, team pools
  models/         Win and pick models, walk-forward evaluation, MLflow tracking
  planner/        Draft scorer, roles, pick/ban prediction (series planner next)
  web/            What the board shows, and serving the app
  assets.py       Downloads the champion images
  explain/        LLM explanation layer                 (planned)
web/              Coach web UI                          (planned)
infra/            Terraform and deployment              (planned)
tests/            Tests
docs/             Architecture
data/             Local data, not committed
```

## Development

```bash
uv run pytest -q                                   # tests
uv run ruff check . && uv run ruff format --check . # lint
```

Every push and pull request runs CI on GitHub Actions: lint, tests, Docker build and a
container smoke test.

Project docs:
- [TODO.md](TODO.md): plan and progress
- [DEVLOG.md](DEVLOG.md): history and decisions
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): design
- [docs/FEATURES.md](docs/FEATURES.md): what the models look at
- [docs/VALIDATION.md](docs/VALIDATION.md): does it work

## Built with JetBrains tools

| Tool | What we used it for |
|---|---|
| PyCharm | _to fill in_ |
| DataGrip | _to fill in_ |
| WebStorm | _to fill in_ |
| Junie / JetBrains Air | _to fill in_ |

The full story of how AI agents helped us build this is in [AI_SHOWCASE.md](AI_SHOWCASE.md).

## Data

Match data comes from GRID's official esports data, provided for the hackathon by Cloud9 under a
proprietary license. It is **not** included in this repository. To run the data pipeline, clone the
starter repo next to this project:

```bash
cd ..
git clone --filter=blob:none --sparse https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git
cd stl-hackathon-2026-grid-starter
git sparse-checkout set lol meta
```

The code looks for it at `../stl-hackathon-2026-grid-starter`; set `STL_DATA_DIR` to use another path.

Build the local warehouse (about a minute; written to `data/warehouse.duckdb`, which git ignores):

```bash
uv run fearless-ingest
```

It reads every series feed, rebuilds each game's 20-step draft (applying undo events and filling in
skipped bans), replays each series through the Fearless engine, and stores series, games, draft
actions, teams, champions and player stats. Each game gets a status: `ok`, `unverified`, `no_draft`, `malformed`
or `rule_violation`. On the full dataset: 1,732 games `ok`, 8 excluded.

Then build the features (about 7 seconds):

```bash
uv run fearless-features
```

It walks every game in date order and records, as of just before each game, champion strength
(time-decayed, win rate smoothed toward 50%), team Elo, and each team's champion pool. It also
writes "current" snapshots for the planner and scouting, and reports how well Elo alone predicts
winners: the baseline every model must beat.

Then evaluate the win models (about 15 seconds):

```bash
uv run fearless-train-win            # tracks runs in data/mlflow.db
uv run fearless-train-picks          # pick/ban model, about 6 minutes
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db   # browse them
```

Each model is trained on all games before a month and tested on that month, for every month
(walk-forward), so results reflect predicting games the model has never seen. Results so far:

| Model | Log loss | Accuracy |
|---|---:|---:|
| Elo formula (no training) | **0.629** | **65.8%** |
| Logistic regression: Elo + draft + context | 0.631 | 65.3% |
| Logistic regression + one column per champion | 0.656 | 61.7% |
| Gradient-boosted trees | 0.653 | 62.7% |
| Coin flip | 0.693 | 50% |

With about 1,700 pro games, **who plays matters far more than what they draft**: draft features
don't measurably improve on team strength, and richer models overfit. A model is only promoted
for the planner if it beats Elo, so none is yet. The logistic model's coefficients still show how
drafts tilt a game: comfort picks and champions the opponent usually bans help; blue side is worth
about 3 points; drafting first is worth about nothing.

Match data provided by GRID. League of Legends is a trademark of Riot Games, Inc. Fearless Planner
is not endorsed by Riot Games and follows [Riot's developer policies](https://developer.riotgames.com/policies/general).

## License

MIT, see [LICENSE](LICENSE).
