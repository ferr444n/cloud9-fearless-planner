import { type FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type Action, ApiError, api, type Board, type Cell, key, type Side, type Us } from "./api";
import type { Champion, Panel } from "./api";
import { Choice, EventCredit, Portrait, signed } from "./parts";

const ROLES = ["All", "Top", "Jungle", "Mid", "Bot", "Support"];
const CHECK_EVERY = 2000; // ms: how often to look for changes made on another screen

export function BoardPage({ id, us, go }: { id: string; us: Us; go: (path: string) => void }) {
  const [board, setBoard] = useState<Board | null>(null);
  const [error, setError] = useState("");
  const [gone, setGone] = useState(false);
  const [busy, setBusy] = useState(false);
  const seen = useRef("");
  const working = useRef(false);

  const load = useCallback(async () => {
    const next = await api.board(id, us);
    seen.current = next.version;
    setBoard(next);
  }, [id, us]);

  const fail = useCallback((e: unknown) => {
    if (e instanceof ApiError && e.status === 404) setGone(true);
    else setError((e as Error).message);
  }, []);

  useEffect(() => {
    load().catch(fail);
    let offline = false;
    const timer = setInterval(async () => {
      if (document.hidden || working.current) return;
      try {
        const { version } = await api.version(id);
        if (version !== seen.current && !working.current) await load();
        if (offline) setError("");
        offline = false;
      } catch (e) {
        offline = true;
        fail(e);
      }
    }, CHECK_EVERY);
    return () => clearInterval(timer);
  }, [id, load, fail]);

  useEffect(() => {
    if (board) document.title = `${board.us} ${board.score.join("–")} ${board.them}`;
  }, [board]);

  const act = async (action: Action) => {
    if (!board || working.current) return;
    working.current = true;
    setBusy(true);
    setError("");
    try {
      await api.act(id, board.version, action);
    } catch (e) {
      fail(e);
    }
    try {
      await load(); // also after a refusal: the screen was probably out of date
    } catch (e) {
      fail(e);
    }
    working.current = false;
    setBusy(false);
  };

  if (gone)
    return (
      <main className="home">
        <h1>That series is gone</h1>
        <p className="help">Series are lost when the server restarts. Start a new one.</p>
        <button className="primary" onClick={() => go("/")}>
          Start a new series
        </button>
      </main>
    );
  if (!board)
    return (
      <main className="home">
        <p role="status">{error || "Loading the board…"}</p>
      </main>
    );

  return (
    <>
      <header className="bar">
        <a
          href="/"
          onClick={(e) => {
            e.preventDefault();
            go("/");
          }}
        >
          Fearless Planner
        </a>
        <p className="score">
          {board.us}
          <b>
            {board.score[0]}–{board.score[1]}
          </b>
          {board.them}
        </p>
        <p className="help">
          Best of {board.best_of}
          {board.status !== "over" && `, game ${board.game_number}`}
        </p>
        <button className="quiet" onClick={() => go(`/board/${id}?us=${us === "a" ? "b" : "a"}`)}>
          See it as {board.them}
        </button>
        <EventCredit />
      </header>
      <main className="board" aria-busy={busy}>
        {board.sides && <Draft board={board} />}
        {board.win_chance && <WinChance board={board} />}
        <Turn key={board.version} board={board} act={act} busy={busy} error={error} />
        {board.status === "draft" && <Options board={board} act={act} busy={busy} />}
        {board.lineups && <Players board={board} act={act} busy={busy} />}
        {board.win_chance && <Method />}
        <Past board={board} />
      </main>
    </>
  );
}

interface Acting {
  board: Board;
  act: (action: Action) => void;
  busy: boolean;
}

/** Both teams' picks and bans. Empty slots show their number in the draft order. */
function Draft({ board }: { board: Board }) {
  const sides = board.sides!;
  return (
    <div className="draft">
      {(["blue", "red"] as Side[]).map((side) => {
        const mine = board.cells.filter((c) => c.side === side);
        return (
          <section key={side} className={`side ${side}`} aria-label={`${sides[side]} draft`}>
            <div className="side-name">
              <h2>{sides[side]}</h2>
              <p className="help">
                {side === "blue" ? "Blue" : "Red"} side
                {sides.first === sides[side] && ", drafts first"}
              </p>
            </div>
            <ol className="picks">
              {mine.filter((c) => c.kind === "pick").map((c) => <Slot key={c.step} cell={c} />)}
            </ol>
            <ol className="bans">
              {mine.filter((c) => c.kind === "ban").map((c) => <Slot key={c.step} cell={c} />)}
            </ol>
          </section>
        );
      })}
    </div>
  );
}

function Slot({ cell }: { cell: Cell }) {
  const { champion, kind, state, step, role } = cell;
  if (!champion)
    return (
      <li className={`slot ${state}`} aria-current={state === "now" ? "step" : undefined}>
        <b>{state === "done" ? "None" : step}</b>
        <span className="sr">
          {state === "done" ? "No ban" : `${kind}, step ${step}${state === "now" ? ", now" : ""}`}
        </span>
      </li>
    );
  return (
    <li className="slot done" title={champion}>
      <Portrait name={champion} kind={kind === "pick" ? "tile" : "icon"} />
      <span className={kind === "ban" ? "sr" : "caption"}>
        <b>{champion}</b> {role}
        {cell.points !== null && <i title="Win chance points for this team">{signed(cell.points)}</i>}
      </span>
    </li>
  );
}

/** Team strength and side, then what the picks so far changed. */
function WinChance({ board }: { board: Board }) {
  const { before, now } = board.win_chance!;
  const moved = now - before;
  const weAreBlue = board.sides!.blue === board.us;
  return (
    <section className="chance">
      <p>
        <b>{Math.round(now)}%</b> {board.us} win chance
        <span className="help">
          {Math.round(before)}% before the draft, from team strength and side.{" "}
          {Math.abs(moved) < 0.05
            ? "The picks haven't moved it yet."
            : `The picks so far: ${signed(moved)} points.`}
        </span>
      </p>
      {board.check && !board.check.proven && (
        <p className="help">
          Not a forecast: on {board.check.games.toLocaleString("en")} past games, adding the picks
          didn't clearly predict winners better than team strength alone.
        </p>
      )}
      {board.data?.behind && (
        <p className="warning">
          Our statistics stop at patch {board.data.patch}, and the game is on {board.data.behind}.
          Champions changed since then are marked: check their changes before you trust the numbers.
        </p>
      )}
      <svg viewBox="0 0 100 2" preserveAspectRatio="none" aria-hidden="true">
        <rect width="100" height="2" className="red-bar" />
        <rect width={weAreBlue ? now : 100 - now} height="2" className="blue-bar" />
      </svg>
    </section>
  );
}

/** What has to be decided now. */
function Turn({ board, act, busy, error }: Acting & { error: string }) {
  const { status, us, them } = board;
  return (
    <section className={`turn ${status}`}>
      {status === "draft" && (
        <h1>
          {board.turn!.team} {board.turn!.kind === "pick" ? "picks" : "bans"}
        </h1>
      )}
      {status === "over" && <h1>{board.winner} won the series</h1>}
      {status === "setup" && <Setup board={board} act={act} busy={busy} />}
      {status === "result" && (
        <>
          <h1>Who won game {board.game_number}?</h1>
          {[us, them].map((team) => (
            <button
              key={team}
              className="primary"
              disabled={busy}
              onClick={() => act({ path: "result", winner: team })}
            >
              {team}
            </button>
          ))}
        </>
      )}
      {status === "draft" && board.turn!.kind === "ban" && (
        <button disabled={busy} onClick={() => act({ path: "actions", champion: null })}>
          No ban
        </button>
      )}
      {board.can_undo && (
        <button disabled={busy} onClick={() => act({ path: "undo" })}>
          Undo
        </button>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}

function Setup({ board, act, busy }: Acting) {
  const { us, them } = board;
  const [blue, setBlue] = useState(us);
  const [first, setFirst] = useState(us);
  const teams = [us, them].map((t) => ({ value: t, label: t }));
  const submit = (e: FormEvent) => {
    e.preventDefault();
    act({ path: "games", blue_team: blue, first_pick_team: first });
  };
  return (
    <form className="setup" onSubmit={submit}>
      <h1>Set up game {board.game_number}</h1>
      <Choice legend="Blue side" options={teams} value={blue} onChange={setBlue} />
      <Choice legend="Drafts first" options={teams} value={first} onChange={setFirst} />
      <button className="primary" disabled={busy}>
        Start game {board.game_number}
      </button>
    </form>
  );
}

function Options({ board, act, busy }: Acting) {
  const choose = (champion: string) => act({ path: "actions", champion });
  return (
    <div className="options">
      <Champions board={board} choose={choose} busy={busy} />
      {board.ours && <Suggestions panel={board.ours} choose={choose} busy={busy} />}
      {board.theirs && (
        <div className="stack">
          <Suggestions panel={board.theirs} choose={choose} busy={busy} />
          {board.pockets.length > 0 && <Pockets board={board} />}
        </div>
      )}
    </div>
  );
}

/** Champions their players pick far more than other pros do. */
function Pockets({ board }: { board: Board }) {
  return (
    <section className="panel">
      <h2>{board.them} pocket picks</h2>
      <p className="help">Champions these players pick far more than other pros, still open.</p>
      <ul>
        {board.pockets.map((p) => (
          <li key={p.player + p.champion}>
            <div className="row">
              <Portrait name={p.champion} />
              <span className="who">
                <b>{p.champion}</b> {p.role}
                <small>
                  {p.player}: won {p.won} of {p.games}
                </small>
              </span>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** Who plays each role. Starts as each team's last lineup. */
function Players({ board, act, busy }: Acting) {
  const { teams, players } = board.lineups!;
  return (
    <details className="players">
      <summary>Players</summary>
      <p className="help">The last lineup of each team. Change a player if someone else starts.</p>
      <div className="lineups">
        {[board.us, board.them].map((team) => (
          <fieldset key={team} disabled={busy}>
            <legend>{team}</legend>
            {teams[team]!.map(({ role, id }) => (
              <label key={role}>
                <span>{role}</span>
                <select
                  value={id ?? ""}
                  aria-label={`${team} ${role}`}
                  onChange={(e) =>
                    act({ path: "lineup", team, role: role.toUpperCase(), player: e.target.value })
                  }
                >
                  {id === null && <option value="">Unknown</option>}
                  {players[role]!.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </fieldset>
        ))}
      </div>
    </details>
  );
}

function Suggestions(props: { panel: Panel; choose: (name: string) => void; busy: boolean }) {
  const { panel, choose, busy } = props;
  // The best option starts open, so its reasons are visible without a click
  const best = panel.rows.find((r) => r.why.length + r.records.length > 0)?.champion ?? null;
  const [open, setOpen] = useState<string | null>(best);
  const names = panel.rows.map((r) => r.champion).join();
  const [shown, setShown] = useState(names);
  if (shown !== names) {
    setShown(names);
    setOpen(best);
  }
  return (
    <section className="panel">
      <h2>{panel.title}</h2>
      <p className="help">{panel.help}</p>
      {panel.rows.length === 0 && <p>{panel.empty}</p>}
      <ul>
        {panel.rows.map((r) => {
          const details = r.why.length + r.records.length > 0 || r.news !== null;
          const expanded = open === r.champion && details;
          const content = (
            <>
              <Portrait name={r.champion} />
              <span className="who">
                <b>{r.champion}</b> {r.role}
                {r.player && `, ${r.player}`}
                {r.pocket && <em>pocket pick</em>}
                {r.news && (
                  <em className={r.news.word}>
                    {r.news.word} in {r.news.patches.join(", ")}
                  </em>
                )}
                {r.note && !expanded && <small>{r.note}</small>}
              </span>
              {r.chance !== null && (
                <span className="likely">
                  <meter min={0} max={20} value={r.chance} aria-hidden="true" />
                  {r.chance}%
                </span>
              )}
              {r.points !== null && <span className="points">{signed(r.points)}</span>}
            </>
          );
          return (
            <li key={r.champion} className={expanded ? "option expanded" : "option"}>
              {panel.clickable ? (
                <button className="row" disabled={busy} onClick={() => choose(r.champion)}>
                  {content}
                </button>
              ) : (
                <div className="row">{content}</div>
              )}
              {details && (
                <button
                  className="quiet why"
                  aria-expanded={expanded}
                  aria-label={`Why ${r.champion}`}
                  onClick={() => setOpen(expanded ? null : r.champion)}
                >
                  Why
                </button>
              )}
              {expanded && (
                <ul className="facts">
                  {r.why.map((f) => (
                    <li key={f.text}>
                      <span>{f.text}</span>
                      <b>{signed(f.points)}</b>
                    </li>
                  ))}
                  {r.records.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                  {r.news?.lines.map((line) => (
                    <li key={line} className="help">
                      {line}
                    </li>
                  ))}
                </ul>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

/** What the numbers count, and what they leave out. */
function Method() {
  return (
    <details className="method">
      <summary>What the numbers count</summary>
      <div>
        <h3>A pick</h3>
        <p>
          How the team does with the champion and how often it plays it, how all pro teams do with it,
          how contested it is, and how often the opponent bans it. Recent games count more. Points
          compare it with the average champion that fits an open role.
        </p>
      </div>
      <div>
        <h3>A ban</h3>
        <p>
          How likely the opponent is to pick the champion next, times the points it would give them.
          Bans don't move the win chance by themselves.
        </p>
      </div>
      <div>
        <h3>Not counted</h3>
        <p>
          Lines without a number next to them: who plays the champion, how it goes with your other
          picks or into their laner, and patch notes. They are records to read, not points. Saving a
          champion for a later game isn't counted either. That judgement is yours.
        </p>
      </div>
    </details>
  );
}

/** Champions whose name starts with the text come first, then those that contain it. */
export function search(champions: Champion[], text: string): Champion[] {
  const wanted = key(text);
  if (!wanted) return champions;
  const starts = champions.filter((c) => key(c.name).startsWith(wanted));
  const contains = champions.filter((c) => !starts.includes(c) && key(c.name).includes(wanted));
  const exact = starts.filter((c) => key(c.name) === wanted);
  return [...exact, ...starts.filter((c) => !exact.includes(c)), ...contains];
}

function Champions(props: { board: Board; choose: (name: string) => void; busy: boolean }) {
  const { board, choose, busy } = props;
  const { turn, champions, version } = board;
  const [text, setText] = useState("");
  const [role, setRole] = useState("All");
  const [typed, setTyped] = useState("");
  const input = useRef<HTMLInputElement>(null);

  // A new step starts with an empty search
  const [step, setStep] = useState(version);
  if (step !== version) {
    setStep(version);
    setText("");
  }

  useEffect(() => {
    const focus = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.target instanceof HTMLInputElement) return;
      e.preventDefault();
      input.current?.focus();
    };
    addEventListener("keydown", focus);
    return () => removeEventListener("keydown", focus);
  }, []);

  const shown = useMemo(
    () => search(champions, text).filter((c) => role === "All" || c.roles.includes(role)),
    [champions, text, role],
  );
  const first = text ? shown.find((c) => c.state === "open") : undefined;
  const verb = turn!.kind === "pick" ? "Pick" : "Ban";

  // Without the models there is no champion list, so any name can be typed
  if (!champions.length)
    return (
      <form
        className="panel champions"
        onSubmit={(e) => {
          e.preventDefault();
          if (typed.trim()) choose(typed.trim());
          setTyped("");
        }}
      >
        <label className="field">
          Champion
          <input value={typed} onChange={(e) => setTyped(e.target.value)} maxLength={40} />
        </label>
        <button className="primary" disabled={busy}>
          {verb}
        </button>
      </form>
    );

  return (
    <section className="panel champions">
      <form
        className="finder"
        role="search"
        onSubmit={(e) => {
          e.preventDefault();
          if (first && !busy) choose(first.name);
        }}
      >
        <input
          ref={input}
          type="search"
          autoFocus
          aria-label="Find a champion"
          placeholder="Type a champion"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <button className="primary" disabled={!first || busy}>
          {first ? `${verb} ${first.name}` : verb}
        </button>
      </form>
      <Choice
        legend="Role"
        hideLegend
        options={ROLES.map((r) => ({ value: r, label: r }))}
        value={role}
        onChange={setRole}
      />
      {shown.length === 0 && <p>No champion matches. Check the spelling or choose another role.</p>}
      <ul className="grid">
        {shown.map((c) => (
          <li key={c.name}>
            <button
              className={c === first ? "champion first" : "champion"}
              disabled={c.state !== "open" || busy}
              data-state={c.state}
              title={
                c.state === "locked"
                  ? `${c.name}: locked by Fearless`
                  : c.state === "used"
                    ? `${c.name}: already in this draft`
                    : c.name
              }
              onClick={() => choose(c.name)}
            >
              <Portrait name={c.name} />
              <span>{c.name}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** Earlier games: in hard Fearless these champions are locked for both teams. */
function Past({ board }: { board: Board }) {
  if (!board.past.length) return null;
  return (
    <section className="past">
      <h2>{board.mode === "hard" ? "Locked by Fearless for both teams" : "Played earlier"}</h2>
      {board.past.map((g, i) => (
        <div key={i} className="past-game">
          <h3>
            Game {i + 1}, won by {g.winner}
          </h3>
          {([[board.us, g.ours], [board.them, g.theirs]] as const).map(([team, picks]) => (
            <div key={team} className="past-team">
              <span>{team}</span>
              <ul aria-label={team}>
                {picks.map((c) => (
                  <li key={c}>
                    <Portrait name={c} />
                    <span>{c}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      ))}
    </section>
  );
}
