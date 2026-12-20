import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { type Board, type Champion, key } from "./api";
import { BoardPage, search } from "./BoardPage";

const champion = (name: string, state: Champion["state"] = "open", roles = ["Mid"]): Champion => ({
  name,
  roles,
  state,
});

const board = (changes: Partial<Board> = {}): Board => ({
  version: "v1",
  status: "draft",
  us: "Alpha",
  them: "Beta",
  best_of: 3,
  mode: "hard",
  score: [0, 0],
  winner: null,
  game_number: 1,
  can_undo: true,
  past: [],
  sides: { blue: "Alpha", red: "Beta", first: "Alpha" },
  cells: [{ step: 1, side: "blue", kind: "ban", champion: null, role: null, state: "now", points: null }],
  turn: { team: "Alpha", kind: "ban", step: 1 },
  win_chance: { before: 55, now: 57.4 },
  data: { patch: "16.17", until: "2026-10-13", behind: null },
  check: { games: 1154, proven: false },
  ours: null,
  theirs: null,
  pockets: [],
  lineups: null,
  champions: [
    champion("Azir"),
    champion("Vi", "open", ["Jungle"]),
    champion("Viktor"),
    champion("Ahri", "locked"),
  ],
  ...changes,
});

let current: Board;
let refuse: { status: number; detail: string } | null;
let sent: { path: string; body: unknown }[];

beforeEach(() => {
  current = board();
  refuse = null;
  sent = [];
  vi.stubGlobal("fetch", async (path: string, options?: RequestInit) => {
    const answer = (status: number, data: unknown) =>
      new Response(JSON.stringify(data), { status });
    if (options?.method === "POST") {
      sent.push({ path, body: JSON.parse(String(options.body)) });
      return refuse ? answer(refuse.status, { detail: refuse.detail }) : answer(200, {});
    }
    return answer(200, path.endsWith("/version") ? { version: current.version } : current);
  });
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

const open = () => render(<BoardPage id="s1" us="a" go={() => {}} />);

test("names match however they are written", () => {
  expect(key("Kai'Sa")).toBe("kaisa");
  expect(key("LEVIATÁN")).toBe("leviatán");
  const names = ["Viktor", "Vi", "Anivia", "Azir"].map((n) => champion(n));
  expect(search(names, "vi").map((c) => c.name)).toEqual(["Vi", "Viktor", "Anivia"]);
});

test("typing and Enter records the champion with the board version", async () => {
  open();
  await userEvent.type(await screen.findByLabelText("Find a champion"), "vik{Enter}");
  expect(sent).toEqual([{ path: "/series/s1/actions", body: { at: "v1", champion: "Viktor" } }]);
});

test("Enter never chooses a locked champion", async () => {
  open();
  await userEvent.type(await screen.findByLabelText("Find a champion"), "ahri{Enter}");
  expect(sent).toEqual([]);
  expect(screen.getByTitle("Ahri: locked by Fearless")).toHaveProperty("disabled", true);
});

test("role filter", async () => {
  open();
  await userEvent.click(await screen.findByLabelText("Jungle"));
  expect(screen.queryByTitle("Azir")).toBeNull();
  expect(screen.getByTitle("Vi")).toBeTruthy();
});

test("a refused action shows why and reloads the board", async () => {
  open();
  const azir = await screen.findByTitle("Azir");
  refuse = { status: 409, detail: "The draft had already moved on, so nothing was changed." };
  current = board({ version: "v2", turn: { team: "Beta", kind: "ban", step: 2 } });
  await userEvent.click(azir);
  expect((await screen.findByRole("alert")).textContent).toContain("already moved on");
  expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("Beta bans");
});

test("a change on another screen appears by itself", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  open();
  await screen.findByText("Alpha bans");
  current = board({ version: "v2", turn: { team: "Beta", kind: "ban", step: 2 } });
  await act(() => vi.advanceTimersByTimeAsync(2100));
  await waitFor(() => expect(screen.getByText("Beta bans")).toBeTruthy());
});

test("suggestions show their reasons, the first one without a click", async () => {
  const row = (name: string, fact: string) => ({
    champion: name,
    role: "Mid",
    chance: null,
    points: 2.5,
    note: "",
    why: [{ text: fact, points: 1.5 }],
    news: null,
    player: null,
    pocket: false,
    records: [],
  });
  const rows = [row("Azir", "Alpha won 6 of 8"), row("Viktor", "Alpha won 3 of 4")];
  current = board({ ours: { title: "Our best picks", help: "", rows, clickable: true, empty: "" } });
  open();
  expect(await screen.findByText("Alpha won 6 of 8")).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Why Viktor" }));
  expect(screen.getByText("Alpha won 3 of 4")).toBeTruthy();
  expect(screen.queryByText("Alpha won 6 of 8")).toBeNull();
  expect(sent).toEqual([]); // looking at reasons never picks
});

test("win chance shows what the picks changed, and how far to trust it", async () => {
  open();
  expect((await screen.findByText(/before the draft/)).textContent).toContain("+2.4 points");
  expect(screen.getByText(/didn't clearly predict winners better/)).toBeTruthy();
});

test("says when the statistics are older than the game, and marks changed champions", async () => {
  const line = "16.23: Q - Conquering Sands, Damage: 60 ⇒ 70";
  const rows = [
    {
      champion: "Azir",
      role: "Mid",
      chance: 5,
      points: null,
      note: "",
      why: [],
      player: null,
    pocket: false,
    records: [],
    news: { word: "buffed", patches: ["16.23"], lines: [line] },
    },
  ];
  current = board({
    data: { patch: "16.17", until: "2026-10-13", behind: "16.24" },
    theirs: { title: "Their likely next ban", help: "", rows, clickable: false, empty: "" },
  });
  open();
  expect((await screen.findByText(/statistics stop at patch/)).textContent).toContain("16.24");
  expect(screen.getByText("buffed in 16.23")).toBeTruthy();
  expect(screen.queryByText(line)).toBeNull();
  await userEvent.click(screen.getByRole("button", { name: "Why Azir" }));
  expect(screen.getByText(line)).toBeTruthy();
});

test("without models any name can be typed", async () => {
  current = board({ champions: [] });
  open();
  await userEvent.type(await screen.findByLabelText("Champion"), "Azir");
  await userEvent.click(screen.getByRole("button", { name: "Ban" }));
  expect(sent[0]?.body).toEqual({ at: "v1", champion: "Azir" });
});

test("records of the player are shown without points, with pocket picks", async () => {
  const kled = {
    champion: "Kled",
    role: "Top",
    chance: 4,
    points: null,
    note: "",
    why: [],
    news: null,
    player: "Player One",
    pocket: true,
    records: ["Player One: won 6 of 7 on it since 2025"],
  };
  current = board({
    theirs: { title: "Their likely next pick", help: "", rows: [kled], clickable: false, empty: "" },
    pockets: [{ player: "Player One", role: "Top", champion: "Kled", won: 6, games: 7 }],
  });
  open();
  expect(await screen.findByText("Player One: won 6 of 7 on it since 2025")).toBeTruthy();
  expect(screen.getByText("pocket pick")).toBeTruthy();
  expect(screen.getByRole("heading", { name: "Beta pocket picks" })).toBeTruthy();
});

test("the coach can change who plays a role", async () => {
  const seat = (role: string, id: string | null) => ({ role, id });
  current = board({
    lineups: {
      teams: { Alpha: [seat("Top", "1")], Beta: [seat("Top", null)] },
      players: { Top: [{ id: "1", name: "One" }, { id: "2", name: "Two" }] },
    },
  });
  open();
  await userEvent.click(await screen.findByText("Players"));
  await userEvent.selectOptions(screen.getByLabelText("Alpha Top"), "Two");
  expect(sent).toEqual([
    { path: "/series/s1/lineup", body: { at: "v1", team: "Alpha", role: "TOP", player: "2" } },
  ]);
  expect(screen.getByLabelText("Beta Top")).toHaveProperty("value", "");
});
