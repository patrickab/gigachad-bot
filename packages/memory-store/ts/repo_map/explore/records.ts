/**
 * What the map's store remembers about exploring scouts: the memory-store Log `exploration-scouts.jsonl`, one item per scout.
 *
 * - An item is open from `recordStartedScout` until `settleScout` fills its `settlement` in one append
 * - One log holds the scouts of all explorations of the repository; `readScoutLog` answers those of one, while a scout id
 *   is unique over the whole log
 * - Holds only which scout worked on what: findings, impacts and statuses live in the exploration itself
 * - Consumes ts/scouting/job-log.ts, which keeps the log; provides the records to ./recorded-jobs.ts and the exploration
 *   passes
 */
import { json, line, record } from "../../plugin-kit.ts";
import { JobLog } from "../scouting/job-log.ts";
import type { ResolvedStore } from "../store.ts";
import type { ExplorationJob, SettledScout, StartedScout } from "./types.ts";

type Settlement = Pick<SettledScout, "failure" | "workflows">;

const scoutRecord = record("scout", {
  describe: "One scout's job in an exploration",
  fields: {
    scout_id: line({ required: true }),
    exploration: line({ required: true }),
    job: json<ExplorationJob>(),
    /** Null while the scout is open. */
    settlement: json<Settlement>({ nullable: true }),
  },
});

const scoutLog = new JobLog({
  file: "exploration-scouts.jsonl",
  record: scoutRecord,
  alreadyRecorded: (scoutId, logFile) => `scout ${scoutId} is already recorded in ${logFile}`,
  notOpen: (scoutId, logFile) => `scout ${scoutId} is not open in ${logFile}`,
});

/** The open and the settled scouts of `exploration`, each in the order they were started. */
export async function readScoutLog(store: ResolvedStore, exploration: string): Promise<{ open: StartedScout[]; settled: SettledScout[] }> {
  const open: StartedScout[] = [];
  const settled: SettledScout[] = [];
  const items = await scoutLog.read(store);
  for (const { scout_id: scoutId, job, settlement } of items.filter((item) => item.exploration === exploration)) {
    if (settlement === null) open.push({ scoutId, exploration, job });
    else settled.push({ scoutId, exploration, job, ...settlement });
  }
  return { open, settled };
}

/** Whether the log holds the scout, open or settled, for any exploration. */
export async function isScoutRecorded(store: ResolvedStore, scoutId: string): Promise<boolean> {
  const items = await scoutLog.read(store);
  return items.some((item) => item.scout_id === scoutId);
}

/** Remember a scout as open; throws when the log already holds it, for whatever exploration. */
export async function recordStartedScout(store: ResolvedStore, { scoutId, exploration, job }: StartedScout): Promise<void> {
  await scoutLog.recordStarted(store, { scout_id: scoutId, exploration, job });
}

/** Close the started scout; throws when it is not open. */
export async function settleScout(store: ResolvedStore, { scoutId, failure, workflows }: Omit<SettledScout, "exploration" | "job">): Promise<void> {
  await scoutLog.settle(store, scoutId, { failure, workflows });
}
