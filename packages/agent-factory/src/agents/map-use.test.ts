/** The map-use log (`map-use.ts`): where lines land and how they are read back, over temporary stores and a temporary factory home. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { factoryHome } from "../base/home.ts";
import { readMapUse, recordMapUse, type MapUse } from "./map-use.ts";

let root: string;
const savedEnv = { MEMORY_STORE_ROOT: process.env.MEMORY_STORE_ROOT, PI_CODING_AGENT_DIR: process.env.PI_CODING_AGENT_DIR };

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "map-use-"));
  process.env.MEMORY_STORE_ROOT = join(root, "stores");
  process.env.PI_CODING_AGENT_DIR = join(root, "agent");
});
afterEach(() => {
  for (const [name, value] of Object.entries(savedEnv)) {
    if (value === undefined) delete process.env[name];
    else process.env[name] = value;
  }
  rmSync(root, { recursive: true, force: true });
});

const uses: MapUse[] = [
  { kind: "delivered", role: "coder", session: "s1", run: "task-1", target: "directory", path: "", level: "full", state: "none" },
  { kind: "read", role: "coder", session: "s1", run: "task-1", target: "file", path: "src/pi/a.ts", level: "usage", state: null },
  { kind: "write", role: "scout", session: "", author: "scout-1", directory: "src", outcome: "refused" },
  { kind: "note", role: "scout", session: "", author: "scout-1", path: "src/a.ts", outcome: "confirm" },
];

/** The uses of `plan` without their times. */
const usesRead = async (plan: string | null) => (await readMapUse(plan)).map(({ at: _at, ...use }) => use);

function makePlanFolder(plan: string): void {
  mkdirSync(join(root, "stores", plan), { recursive: true });
}

test("a plan's uses are read back in order with their fields, from the plan's file alone", async () => {
  makePlanFolder("plan");
  await recordMapUse("plan", uses.slice(0, 2));
  await recordMapUse("plan", uses.slice(2));

  expect(await usesRead("plan")).toEqual(uses);
  expect((await readMapUse("plan")).every((entry) => entry.at !== "")).toBe(true);
  expect(await readMapUse(null)).toEqual([]);
});

test("uses without a plan or its store folder are read back from the day files, oldest day first", async () => {
  await recordMapUse(null, uses.slice(0, 1));
  const dayFiles = join(factoryHome(), "map-use");
  const [today] = readdirSync(dayFiles).filter((name) => name.endsWith(".jsonl"));
  expect(today).toMatch(/^\d{4}-\d{2}-\d{2}\.jsonl$/);
  await recordMapUse("missing", uses.slice(1));
  const earlierLine = { op: "add", id: "map-use-1", seq: 1, at: "2026-01-01T00:00:00.000Z", by: "supervisor", data: { ...uses[1], session: "s0", run: "", role: undefined } };
  writeFileSync(join(dayFiles, "2026-01-01.jsonl"), `${JSON.stringify(earlierLine)}\n`);

  expect(await usesRead(null)).toEqual([{ ...uses[1], role: "supervisor", session: "s0", run: "" } as MapUse, ...uses]);
  expect(existsSync(join(root, "stores", "missing"))).toBe(false);
  expect(await readMapUse("missing")).toEqual([]);
});

test("a line of an older release is read back in today's shape, before the lines added to its file", async () => {
  makePlanFolder("plan/run");
  const olderLine = {
    op: "add", id: "map-use-1", seq: 1, at: "2026-01-01T00:00:00.000Z", by: "architect",
    data: { kind: "read", session: "s0", directory: "src/pi", path: "", overview: "stale", author: "", outcome: "" },
  };
  writeFileSync(join(root, "stores/plan/run/map-use.jsonl"), `${JSON.stringify(olderLine)}\n`);
  await recordMapUse("plan", uses.slice(0, 1));

  const converted: MapUse = { kind: "read", role: "architect", session: "s0", run: "", target: "directory", path: "src/pi", level: null, state: "stale" };
  expect(await usesRead("plan")).toEqual([converted, uses[0]!]);
});

test("a log that cannot be written does not reject", async () => {
  mkdirSync(join(root, "agent/factory"), { recursive: true });
  writeFileSync(join(root, "agent/factory/map-use"), "no folder");

  await recordMapUse(null, uses);

  makePlanFolder("plan");
  writeFileSync(join(root, "stores/plan/run"), "no folder");
  await recordMapUse("plan", uses);
});
