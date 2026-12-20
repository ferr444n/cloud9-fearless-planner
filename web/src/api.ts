// Types of what the server sends (src/fearless/web/board.py) and the calls the app makes.

export type Us = "a" | "b";
export type Side = "blue" | "red";
export type Kind = "pick" | "ban";

export interface Cell {
  step: number;
  side: Side;
  kind: Kind;
  champion: string | null;
  role: string | null;
  state: "done" | "now" | "next";
  points: number | null;
}

export interface Row {
  champion: string;
  role: string | null;
  chance: number | null;
  points: number | null;
  note: string;
  why: { text: string; points: number }[];
  news: { word: string; patches: string[]; lines: string[] } | null;
  player: string | null;
  pocket: boolean;
  records: string[]; // past games, without points
}

export interface Panel {
  title: string;
  help: string;
  rows: Row[];
  clickable: boolean;
  empty: string;
}

export interface Pocket {
  player: string;
  role: string;
  champion: string;
  won: number;
  games: number;
}

export interface Lineups {
  teams: Record<string, { role: string; id: string | null }[]>;
  players: Record<string, { id: string; name: string }[]>; // by role
}

export interface Champion {
  name: string;
  roles: string[];
  state: "open" | "used" | "locked";
}

export interface Board {
  version: string;
  status: "setup" | "draft" | "result" | "over";
  us: string;
  them: string;
  best_of: number;
  mode: string;
  score: [number, number];
  winner: string | null;
  game_number: number;
  can_undo: boolean;
  past: { winner: string; ours: string[]; theirs: string[] }[];
  sides: { blue: string; red: string; first: string } | null;
  cells: Cell[];
  turn: { team: string; kind: Kind; step: number } | null;
  win_chance: { before: number; now: number } | null;
  data: { patch: string | null; until: string; behind: string | null } | null;
  check: { games: number; proven: boolean } | null;
  ours: Panel | null;
  theirs: Panel | null;
  pockets: Pocket[];
  lineups: Lineups | null;
  champions: Champion[];
}

export interface SeriesSummary {
  id: string;
  team_a: string;
  team_b: string;
  best_of: number;
  score: [number, number];
  winner: string | null;
}

export interface Images {
  champions: Record<string, { icon?: string; tile?: string }>;
  event: { cloud9?: string; jetbrains?: string };
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(
      path,
      body === undefined
        ? undefined
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          },
    );
  } catch {
    throw new ApiError(0, "Can't reach the server. Check that it's running.");
  }
  if (!response.ok) {
    const detail = await response.json().then(
      (data) => data.detail,
      () => null,
    );
    throw new ApiError(
      response.status,
      typeof detail === "string" ? detail : `The server answered with an error (${response.status}).`,
    );
  }
  return response.json();
}

export type Action =
  | { path: "games"; blue_team: string; first_pick_team: string }
  | { path: "actions"; champion: string | null }
  | { path: "result"; winner: string }
  | { path: "lineup"; team: string; role: string; player: string }
  | { path: "undo" };

export const api = {
  teams: () => call<{ name: string; elo: number }[]>("/teams"),
  recent: () => call<SeriesSummary[]>("/series"),
  images: () => call<Images>("/images"),
  create: (team_a: string, team_b: string, best_of: number) =>
    call<{ id: string }>("/series", { team_a, team_b, best_of }),
  board: (id: string, us: Us) => call<Board>(`/series/${encodeURIComponent(id)}/board?us=${us}`),
  version: (id: string) => call<{ version: string }>(`/series/${encodeURIComponent(id)}/version`),
  act: (id: string, at: string, { path, ...body }: Action) =>
    call<unknown>(`/series/${encodeURIComponent(id)}/${path}`, { at, ...body }),
};

/** Same simplification as `image_key` on the server: "Kai'Sa" and "kaisa" match. */
export const key = (name: string) => name.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
