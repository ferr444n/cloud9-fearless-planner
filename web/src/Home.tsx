import { type FormEvent, useEffect, useState } from "react";
import { api, type SeriesSummary } from "./api";
import { Choice, TeamLogo } from "./parts";

function TeamField(props: {
  label: string;
  teams: string[] | null; // null: still loading
  value: string;
  onChange: (team: string) => void;
}) {
  return (
    <label className="field">
      {props.label}
      <span className="team-input">
        {props.value && <TeamLogo team={props.value} />}
        {!props.teams || props.teams.length ? (
          <select
            required
            disabled={!props.teams}
            value={props.value}
            onChange={(e) => props.onChange(e.target.value)}
          >
            <option value="">{props.teams ? "Choose a team" : "Loading teams…"}</option>
            {props.teams?.map((t) => (
              <option key={t}>{t}</option>
            ))}
          </select>
        ) : (
          <input
            required
            maxLength={60}
            value={props.value}
            onChange={(e) => props.onChange(e.target.value)}
          />
        )}
      </span>
    </label>
  );
}

export function Home({ go }: { go: (path: string) => void }) {
  const [teams, setTeams] = useState<string[] | null>(null);
  const [recent, setRecent] = useState<SeriesSummary[]>([]);
  const [team, setTeam] = useState("");
  const [opponent, setOpponent] = useState("");
  const [bestOf, setBestOf] = useState(3);
  const [error, setError] = useState("");

  useEffect(() => {
    document.title = "Fearless Planner";
    api.teams().then(
      (rows) => setTeams(rows.map((r) => r.name).sort((a, b) => a.localeCompare(b))),
      () => setTeams([]), // no trained models: type the names instead
    );
    api.recent().then(setRecent, (e) => setError(e.message));
  }, []);

  const start = async (event: FormEvent) => {
    event.preventDefault();
    const [us, them] = [team.trim(), opponent.trim()];
    if (!us || !them || us === them) {
      setError("Choose two different teams.");
      return;
    }
    try {
      const { id } = await api.create(us, them, bestOf);
      go(`/board/${id}?us=a`);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <main className="home">
      <form onSubmit={start}>
        <h1>Plan a Fearless series</h1>
        <p className="help">
          Record the draft as it happens. Each turn you see your best options, the opponent's likely
          next move, and what is locked.
        </p>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <div className="matchup">
          <TeamField label="Your team" teams={teams} value={team} onChange={setTeam} />
          <TeamField label="Opponent" teams={teams} value={opponent} onChange={setOpponent} />
        </div>
        <Choice
          legend="Series length"
          options={[1, 3, 5].map((n) => ({ value: n, label: `Best of ${n}` }))}
          value={bestOf}
          onChange={setBestOf}
        />
        <button className="primary">Start series</button>
      </form>
      {recent.length > 0 && (
        <section className="recent">
          <h2>Open series</h2>
          <ul>
            {recent.map((s) => (
              <li key={s.id}>
                <a
                  href={`/board/${s.id}?us=a`}
                  onClick={(e) => {
                    if (e.metaKey || e.ctrlKey || e.shiftKey) return;
                    e.preventDefault();
                    go(`/board/${s.id}?us=a`);
                  }}
                >
                  <TeamLogo team={s.team_a} />
                  <span>{s.team_a}</span>
                  <b>
                    {s.score[0]}–{s.score[1]}
                  </b>
                  <span>{s.team_b}</span>
                  <TeamLogo team={s.team_b} />
                </a>
              </li>
            ))}
          </ul>
        </section>
      )}
    </main>
  );
}
