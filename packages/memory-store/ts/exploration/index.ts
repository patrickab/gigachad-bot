/**
 * Library entry of the exploration plugin, published as `memory-store/exploration`: many agents record and judge
 * findings of one search through a repository, and a report is rendered from them.
 * - An exploration is a memory_store with two logs: `exploration.jsonl` holds its one `exploration` item,
 *   `findings.jsonl` its findings
 * - The roles differ only in their schemas here; the rules every write must keep are in `records.ts`
 * - Stores and renders only: starts no agent and calls no model
 * - Works with `records.ts` and `report.ts`, with the core through `ts/plugin-kit.ts`; `cli.ts` is its command line
 */
import { join } from "node:path";
import {
  createMemoryStore, insideRoot, isMemoryStore, Log, MemoryStoreError, resolveRoot, Role, schema, splitPath,
  type RecordTool, type StoreOptions,
} from "../plugin-kit.ts";
import { EXPLORATION_RECORD, FINDING_RECORD, type Exploration } from "./records.ts";
import { reportMarkdown } from "./report.ts";

export { FINDING_KINDS, RANKS, STATUSES, type Exploration, type Finding } from "./records.ts";

/** A finder adds and lists findings; a judge also settles them. */
export type ExplorationRole = "finder" | "judge";
export type ExplorationStart = { goal: string; yardstick: string; repository: string };

const FINDING_FIELDS = Object.values(FINDING_RECORD.fields);
const PROPOSAL_FIELDS = FINDING_FIELDS.filter((field) => field.required);
const { status, status_reason, rank, duplicate_of } = FINDING_RECORD.fields;

const EXPLORATION_SCHEMAS = {
  reader: schema({ fields: Object.values(EXPLORATION_RECORD.fields), ops: ["list"], writable: {} }),
};
const FINDING_SCHEMAS = {
  finder: schema({ fields: FINDING_FIELDS, ops: ["add", "list"], writable: { add: PROPOSAL_FIELDS } }),
  judge: schema({
    fields: FINDING_FIELDS,
    ops: ["add", "edit", "list"],
    writable: { add: PROPOSAL_FIELDS, edit: [status, status_reason, rank, duplicate_of] },
  }),
};

type ExplorationLog = Log<typeof EXPLORATION_RECORD.fields>;
type FindingLog = Log<typeof FINDING_RECORD.fields>;
type StartedExploration = { exploration: Exploration; explorationLog: ExplorationLog; findingLog: FindingLog };

async function explorationFolder(path: string, options: StoreOptions): Promise<string> {
  const root = resolveRoot(options.root);
  return insideRoot(root, join(root, ...splitPath(path)));
}

function openExplorationLog(folder: string): ExplorationLog {
  return new Log(EXPLORATION_RECORD, join(folder, "exploration.jsonl"), EXPLORATION_SCHEMAS);
}

/** The exploration at `path`; throws `not_found` when none was started there. */
async function openExploration(path: string, options: StoreOptions): Promise<StartedExploration> {
  const folder = await explorationFolder(path, options);
  const explorationLog = openExplorationLog(folder);
  const [exploration] = (await isMemoryStore(folder)) ? await explorationLog.state() : [];
  if (!exploration) throw new MemoryStoreError("not_found", `no exploration at ${path}`);
  const findingLog = new Log(FINDING_RECORD, join(folder, "findings.jsonl"), FINDING_SCHEMAS);
  return { exploration, explorationLog, findingLog };
}

/** Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already. */
export async function startExploration(exploration: string, start: ExplorationStart, options: StoreOptions = {}): Promise<void> {
  // Checked before the memory_store is created too, so that a refused start leaves none behind.
  const values = EXPLORATION_RECORD.check(start);
  EXPLORATION_RECORD.validate?.({ id: "exploration-1", values, changes: values, items: [] });

  await createMemoryStore(exploration, [], options);
  const log = openExplorationLog(await explorationFolder(exploration, options));
  await log.appendWith(({ items }) => {
    if (items.length > 0) throw new MemoryStoreError("refused", `the exploration ${exploration} exists already`);
    return [{ op: "add", data: values }];
  }, "start");
}

/** The tool `exploration` through which an agent of `role` works on a started exploration. */
export async function explorationTool(exploration: string, role: ExplorationRole, options: StoreOptions = {}): Promise<RecordTool> {
  const { explorationLog, findingLog } = await openExploration(exploration, options);
  return new Role(role, [[explorationLog, "reader"], [findingLog, role]]).tool("exploration");
}

/** The report of a started exploration as Markdown. */
export async function renderReport(exploration: string, options: StoreOptions = {}): Promise<string> {
  const started = await openExploration(exploration, options);
  return reportMarkdown(started.exploration, await started.findingLog.state());
}
