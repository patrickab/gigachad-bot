/**
 * The map-use log: one line per map delivery (launch contexts), read (`map_read`) and write (`map_write`).
 * - A `delivered` or `read` line names one folder or file, the level shown, the state of the text and the agent's run
 * - A `note` line per file note write, per confirmed path and per refused path: no number of the map section counts it
 * - Writers: the map tools and the launch contexts, through `recordMapUse`; reader: `plans.report`'s map section
 * - File of a plan with a store folder: `<memoryStoreRoot()>/<plan>/run/map-use.jsonl`; of all other work:
 *   `<factoryHome()>/map-use/<UTC day>.jsonl`, one per day because an append reads its whole file
 * - One item per use, `by` = the role (as `tool-failures.ts`); lines of older releases are answered in today's shape
 * - A failed write is reported as a tool failure of the factory, as a failed run fact is
 * - The plan's map section is kept as `run/map-report.json` (`MapReport`), so views read it without replaying the log
 */
import { existsSync } from "node:fs";
import { mkdir, readdir, readFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { choice, line, Log, record } from "memory-store";
import type { FileState, MapDetail, MapViewEntry } from "memory-store/repo-map";
import type { AgentRole } from "./agent-roles.ts";
import { factoryHome } from "../base/home.ts";
import { logFailedWrite, utcDay } from "../base/run-facts.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { ifMissing, writeAtomic } from "../base/util.ts";

/** What was rendered; `usage`: who uses a file's exports, no view. */
export type MapUseLevel = MapDetail | "usage";

/** State of the shown text at the moment of use; none = nothing written; null = the use shows no text (usage, tests). */
export type MapTextState = "current" | "check" | "stale" | "none" | null;

/** A map view's state, of a file or a directory, as this log records it. */
export function mapTextState(state: FileState): MapTextState {
  return state === "unexplored" ? "none" : state;
}

export type NoteOutcome = "write" | "confirm" | "refused";

/** Who used the map: `session` its own session id, `run` the id of what it works for ("" for a supervisor). */
export type MapUser = { role: AgentRole | "supervisor"; session: string; run: string };

/** The folder or file a use shows: its full repository-relative path ("" = the root); `level` null: written before levels were recorded. */
export type MapUseTarget = { target: "directory" | "file"; path: string; level: MapUseLevel | null; state: MapTextState };

/** The directory or file `entry` shows at `level`, none for an unknown one; a test path has no state, as the map keeps no text of it. */
export function shownTargets(entry: MapViewEntry, level: MapDetail): MapUseTarget[] {
  const { path } = entry;
  switch (entry.kind) {
    case "directory": return [{ target: "directory", path, level, state: mapTextState(entry.state) }];
    case "file": return [{ target: "file", path, level, state: mapTextState(entry.status.state) }];
    case "test-directory": return [{ target: "directory", path, level, state: null }];
    case "test-file": return [{ target: "file", path, level, state: null }];
    case "unknown": return [];
  }
}

export type MapUse =
  | ({ kind: "delivered" | "read" } & MapUser & MapUseTarget)
  | { kind: "write"; role: AgentRole; session: string; author: string; directory: string; outcome: "confirm" | "replace" | "refused" }
  | { kind: "note"; role: AgentRole; session: string; author: string; path: string; outcome: NoteOutcome };
export type MapUseEntry = MapUse & { at: string };

const mapUseRecord = record("map-use", {
  describe: "One delivery, read or write of the repository map by an agent",
  fields: {
    kind: choice(["delivered", "read", "write", "note"], { required: true }),
    session: line(),
    run: line(),
    target: choice(["directory", "file"], { nullable: true, describe: "Of a delivery or read; absent in lines of older releases" }),
    path: line(),
    level: line({ nullable: true }),
    state: line({ nullable: true }),
    directory: line({ describe: "Of an overview write, and of a delivery or read of older releases" }),
    overview: line({ describe: "The state in a delivery or read of older releases" }),
    author: line(),
    outcome: line(),
  },
});

const planFile = (plan: string) => join(memoryStoreRoot(), plan, "run", "map-use.jsonl");
const dayFilesDir = () => join(factoryHome(), "map-use");
const mapUseLog = (file: string) => new Log(mapUseRecord, file, {});

/** Append `uses` to `plan`'s log, or to today's file without a plan or its store folder; never throws. */
export async function recordMapUse(plan: string | null, uses: readonly MapUse[]): Promise<void> {
  if (uses.length === 0) return;
  try {
    await appendMapUse(plan, uses);
  } catch (error) {
    await logFailedWrite("map-use", uses[0]!.kind, error);
  }
}

/** One append per role. */
async function appendMapUse(plan: string | null, uses: readonly MapUse[]): Promise<void> {
  const hasPlanFolder = plan !== null && existsSync(join(memoryStoreRoot(), plan));
  const log = mapUseLog(hasPlanFolder ? planFile(plan) : join(dayFilesDir(), `${utcDay(new Date().toISOString())}.jsonl`));
  await mkdir(dirname(log.file), { recursive: true });
  const usesByRole = Map.groupBy(uses, (use) => use.role);
  for (const [role, roleUses] of usesByRole) {
    const changes = roleUses.map(({ role: _role, ...fields }) => ({ op: "add" as const, data: fields }));
    await log.appendWith(() => changes, role);
  }
}

/** The uses in `plan`'s file, or with null those of all day files; oldest first. */
export async function readMapUse(plan: string | null): Promise<MapUseEntry[]> {
  const files = plan === null ? await dayFiles() : [planFile(plan)];
  const items = await Promise.all(files.map((file) => mapUseLog(file).state()));
  return items.flat().map(entryOf);
}

async function dayFiles(): Promise<string[]> {
  const names = await ifMissing(readdir(dayFilesDir()), []);
  return names.filter((name) => name.endsWith(".jsonl")).sort().map((name) => join(dayFilesDir(), name));
}

type MapUseItem = Awaited<ReturnType<ReturnType<typeof mapUseLog>["state"]>>[number];

function entryOf(item: MapUseItem): MapUseEntry {
  const { at, kind, session, author } = item;
  if (kind === "note") return { at, kind, role: item.by as AgentRole, session, author, path: item.path, outcome: item.outcome as NoteOutcome };
  if (kind === "write") return { at, kind, role: item.by as AgentRole, session, author, directory: item.directory, outcome: item.outcome as "confirm" | "replace" | "refused" };
  const user = { role: item.by as MapUser["role"], session, run: item.run ?? "" };
  const isOlderLine = item.target == null;
  if (isOlderLine) return { at, kind, ...user, target: "directory", path: item.directory, level: null, state: item.overview as MapTextState };
  return { at, kind, ...user, target: item.target!, path: item.path, level: item.level as MapUseLevel, state: item.state as MapTextState };
}

/** The plan's use of the repository map (contract plans-report). */
export type MapReport = {
  pagesDelivered: number;
  pagesCurrent: number;
  confirms: number;
  replacements: number;
  refusedWrites: number;
  pagesCited: number;
  orchestratorReadsBeforeFirstTask: { wave: string; reads: number }[];
};

const mapReportFile = (store: string) => join(memoryStoreRoot(), store, "run", "map-report.json");

/** The map report last written for `store`; null before any. */
export async function readMapReport(store: string): Promise<MapReport | null> {
  const text = await ifMissing(readFile(mapReportFile(store), "utf8"), null);
  return text === null ? null : (JSON.parse(text) as MapReport);
}

export async function writeMapReport(store: string, report: MapReport): Promise<void> {
  await writeAtomic(mapReportFile(store), JSON.stringify(report));
}
