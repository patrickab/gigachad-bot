/**
 * How many cores a check or a probe books (contract core-budget, "Sizes"): what recent runs on this machine used.
 * - Pure: `coreFiguresOf` turns recorded commands into figures, `sizeOf` a figure into a size. `recordedSize` joins
 *   them to the machine's facts for `core-budget.ts`
 * - The figures are kept in `<factory home>/core-budget/sizes.json`; the first booking after `REFRESH_MS` renews them
 *   from the recent facts alone, so a booking never reads the whole history. Two renewing at once write the same
 * - Under a quota a run never shows more than it booked, so one that used it all counts as wanting one core more
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { CommandFact } from "../answers.ts";
import { coresUsed } from "../base/machine-usage.ts";
import { machineName, readRecentCommands } from "../base/run-facts.ts";
import { factoryHome } from "../base/settings.ts";
import { ifMissing, quantile, writeAtomic } from "../base/util.ts";

/** The uses whose size follows the recorded runs. */
export type RecordedUse = "check" | "probe";

/** The cores recent runs of a command wanted, with `command` null those of all commands of the use. */
export type CoreFigure = { use: RecordedUse; command: string | null; cores: number };

type KeptFigures = { refreshedAt: string; figures: CoreFigure[] };
type MeasuredRun = { use: RecordedUse; command: string; cores: number };

const DEFAULT_CORES: Record<RecordedUse, number> = { check: 2, probe: 4 };
const P95 = 0.95;
/** With fewer measured runs neither a command nor a use has a figure of its own: one short run must not size the rest. */
export const MIN_COMMAND_RUNS = 5;
/** How many of the latest runs a figure is taken from. */
const RECENT_RUNS = 50;
const RECENT_MS = 7 * 24 * 60 * 60_000;
const REFRESH_MS = 10 * 60_000;
/** From this share of its booked cores on a run used them all: starting up and shutting down keep the average below 1. */
const ALL_USED_SHARE = 0.9;

/** The figures `commands` show for `machine`: one per use and one per command, each with enough runs. */
export function coreFiguresOf(commands: readonly CommandFact[], machine: string): CoreFigure[] {
  const latestFirst = commands.filter((fact) => fact.machine === machine).sort((a, b) => Date.parse(b.endedAt) - Date.parse(a.endedAt));
  const runs = latestFirst.flatMap(measuredRun);
  const runsByUse = [...Map.groupBy(runs, ({ use }) => use).values()];
  const runsByCommand = [...Map.groupBy(runs, ({ use, command }) => JSON.stringify([use, command])).values()];
  return [
    ...runsByUse.filter(hasEnoughRuns).map((ofUse) => ({ use: ofUse[0]!.use, command: null, cores: recentP95(ofUse) })),
    ...runsByCommand.filter(hasEnoughRuns).map((ofCommand) => ({ use: ofCommand[0]!.use, command: ofCommand[0]!.command, cores: recentP95(ofCommand) })),
  ];
}

/** The cores a run of `command` books: by its own figure, else its use's, else the default. */
export function sizeOf(use: RecordedUse, command: string, figures: readonly CoreFigure[], suiteCores: number): number {
  const ofUse = figures.filter((figure) => figure.use === use);
  const figure = ofUse.find((candidate) => candidate.command === command) ?? ofUse.find((candidate) => candidate.command === null);
  const cores = Math.ceil(figure?.cores ?? DEFAULT_CORES[use]);
  return Math.min(Math.max(cores, 1), suiteCores);
}

/** `sizeOf` by the kept figures of this machine. */
export async function recordedSize(use: RecordedUse, command: string, suiteCores: number): Promise<number> {
  return sizeOf(use, command, await currentFigures(), suiteCores);
}

function hasEnoughRuns(runs: readonly MeasuredRun[]): boolean {
  return runs.length >= MIN_COMMAND_RUNS;
}

function measuredRun(fact: CommandFact): MeasuredRun[] {
  const { use, command, booking } = fact;
  const usedCores = coresUsed(fact);
  const isSizedByRecords = use === "check" || use === "probe";
  if (!isSizedByRecords || usedCores === null) return [];
  const hasUsedAll = booking !== null && usedCores >= booking.cores * ALL_USED_SHARE;
  return [{ use, command, cores: hasUsedAll ? booking.cores + 1 : usedCores }];
}

/** The 95th percentile over the latest of `runs`, which come latest first and are not empty. */
function recentP95(runs: readonly MeasuredRun[]): number {
  const cores = runs.slice(0, RECENT_RUNS).map((run) => run.cores);
  return quantile(cores.sort((a, b) => a - b), P95)!;
}

async function currentFigures(): Promise<CoreFigure[]> {
  const path = join(factoryHome(), "core-budget", "sizes.json");
  const nowMs = Date.now();
  const text = await ifMissing(readFile(path, "utf8"), null);
  const kept = text === null ? null : (JSON.parse(text) as KeptFigures);
  if (kept !== null && nowMs - Date.parse(kept.refreshedAt) < REFRESH_MS) return kept.figures;

  const figures = coreFiguresOf(await readRecentCommands(nowMs - RECENT_MS), machineName());
  const refreshed: KeptFigures = { refreshedAt: new Date(nowMs).toISOString(), figures };
  await writeAtomic(path, JSON.stringify(refreshed));
  return figures;
}
