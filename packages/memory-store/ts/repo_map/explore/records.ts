/**
 * What the map's store remembers about exploring scouts: the memory-store Log `exploration-scouts.jsonl`, one item per scout.
 *
 * - An item is open from `recordStartedScout` until `settleScout` fills its `settlement` in one append
 * - One log holds the scouts of all explorations of the repository; `readScoutLog` answers those of one, while a scout id
 *   is unique over the whole log
 * - Holds only which scout worked on what: findings, ranks and statuses live in the exploration itself
 * - Every read goes through `readStoreLog`, also before an append: a malformed log fails both and is never rewritten
 * - Consumes ts/store.ts and memory-store's Log; provides the records to ./recorded-jobs.ts and the exploration passes
 */
import { join } from "node:path";
import { json, line, Log, record } from "../../plugin-kit.ts";
import { prepareStoreForAppend, readStoreLog, type ResolvedStore } from "../store.ts";
import type { ExplorationJob, SettledScout, StartedScout } from "./types.ts";

const SCOUT_LOG_FILE = "exploration-scouts.jsonl";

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

const scoutLog = (store: ResolvedStore): Log<typeof scoutRecord.fields> =>
  new Log(scoutRecord, join(store.directory, SCOUT_LOG_FILE), {});

/** The open and the settled scouts of `exploration`, each in the order they were started. */
export async function readScoutLog(store: ResolvedStore, exploration: string): Promise<{ open: StartedScout[]; settled: SettledScout[] }> {
  const open: StartedScout[] = [];
  const settled: SettledScout[] = [];
  const items = await readStoreLog(scoutLog(store));
  for (const { scout_id: scoutId, job, settlement } of items.filter((item) => item.exploration === exploration)) {
    if (settlement === null) open.push({ scoutId, exploration, job });
    else settled.push({ scoutId, exploration, job, ...settlement });
  }
  return { open, settled };
}

/** Whether the log holds the scout, open or settled, for any exploration. */
export async function isScoutRecorded(store: ResolvedStore, scoutId: string): Promise<boolean> {
  const items = await readStoreLog(scoutLog(store));
  return items.some((item) => item.scout_id === scoutId);
}

/** Remember a scout as open; throws when the log already holds it, for whatever exploration. */
export async function recordStartedScout(store: ResolvedStore, { scoutId, exploration, job }: StartedScout): Promise<void> {
  const log = scoutLog(store);
  await readStoreLog(log);
  await prepareStoreForAppend(store);
  await log.appendWith(({ items }) => {
    const isRecorded = items.some((item) => item.scout_id === scoutId);
    if (isRecorded) throw new Error(`scout ${scoutId} is already recorded in ${log.file}`);
    return [{ op: "add", data: { scout_id: scoutId, exploration, job, settlement: null } }];
  }, authorOf(scoutId));
}

/** Close the started scout; throws when it is not open. */
export async function settleScout(store: ResolvedStore, { scoutId, failure, workflows }: Omit<SettledScout, "exploration" | "job">): Promise<void> {
  const log = scoutLog(store);
  await readStoreLog(log);
  await prepareStoreForAppend(store);
  await log.appendWith(({ items }) => {
    const openItem = items.find((item) => item.scout_id === scoutId && item.settlement === null);
    if (openItem === undefined) throw new Error(`scout ${scoutId} is not open in ${log.file}`);
    return [{ op: "edit", id: openItem.id, data: { settlement: { failure, workflows } } }];
  }, authorOf(scoutId));
}

const authorOf = (scoutId: string): string => `scout:${scoutId}`;
