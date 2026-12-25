/**
 * Library entry of the exploration plugin, published as `memory-store/exploration`: many agents record and judge
 * findings of one search through a repository, and a report is rendered from them.
 * - An exploration is a memory_store with two logs: `exploration.jsonl` holds its one `exploration` item,
 *   `findings.jsonl` its findings
 * - Findings are resolved by `resolveFindings` and opened again by `reopenFindings`, several in one append, all or
 *   nothing, never through a role's tool; a tool's list leaves resolved findings out unless asked for all
 * - The roles differ only in their schemas here; the rules every write must keep are in `records.ts`
 * - Agents write one record at a time through their role's tool; a program that holds whole reports loads them with
 *   `addFindings` and `settleFindings`, which bear the same report twice
 * - `addFindings` takes a finding again once the held one is resolved as fixed or obsolete: whoever reports it then has
 *   still seen the problem
 * - `settleFindings` changes only findings whose judgement is due (`isJudgementDue`): proposed ones and duplicates of a
 *   rejected finding, unless resolved; any other verdict is final there
 * - Stores and renders only: starts no agent and calls no model
 * - Works with `records.ts` and `report.ts`, with the core through `ts/plugin-kit.ts`; `cli.ts` is its command line
 */
import { readdir, stat } from "node:fs/promises";
import { join } from "node:path";
import {
  createMemoryStore, insideRoot, isMemoryStore, Log, MemoryStoreError, resolveRoot, Role, schema, splitPath,
  type RecordTool, type StoreOptions,
} from "../plugin-kit.ts";
import {
  EXPLORATION_RECORD, FINDING_RECORD, isJudgementDue, isResolved, isResolvedAsGone, OPEN_RESOLUTION, resolvingFinding, UNASSESSED,
  type Exploration, type Finding,
} from "./records.ts";
import { kindCounts, overviewMarkdown, reportMarkdown } from "./report.ts";

export { COMPLEXITY_SCALE, FINDING_KINDS, GAIN_SCALE, isJudgementDue, isResolved, LEVELS, RANKS, RESOLUTIONS, STATUSES, type Exploration, type Finding } from "./records.ts";

/** A finder adds and lists findings; a judge also settles them. */
export type ExplorationRole = "finder" | "judge";
export type ExplorationStart = { goal: string; yardstick: string; repository: string };
/** What a finder says about a finding; its verdict comes from a judge. */
export type FindingProposal = Pick<
  Finding,
  "title" | "kind" | "area" | "file" | "line" | "evidence" | "proposed_change" | "expected_gain" | "added_complexity" | "rank" | "boundary"
>;
export interface FindingVerdict {
  id: string;
  status: "confirmed" | "rejected" | "duplicate";
  status_reason: string;
  rank?: Finding["rank"];
  /** `gain` and `complexity` are required to confirm. */
  gain?: NonNullable<Finding["gain"]>;
  complexity?: NonNullable<Finding["complexity"]>;
  duplicate_of?: string;
}
/** What a caller says to resolve findings; the date of the marking is set here. */
export interface Resolution {
  resolution: NonNullable<Finding["resolution"]>;
  /** The commit the findings were checked at; only `dropped` needs none. */
  commit?: string;
  reason: string;
}
export interface RefusedVerdict {
  id: string;
  refusal: string;
}

const FINDING_FIELDS = Object.values(FINDING_RECORD.fields);
const { status, status_reason, rank, gain, complexity, duplicate_of, session } = FINDING_RECORD.fields;
const RESOLUTION_FIELD_NAMES = Object.keys(OPEN_RESOLUTION);
/** What a finder never writes; every other field belongs to the proposal, the optional `boundary` too. */
const NON_PROPOSAL_FIELDS: readonly (typeof FINDING_FIELDS)[number][] = [
  status, status_reason, gain, complexity, duplicate_of, session,
  ...FINDING_FIELDS.filter((field) => RESOLUTION_FIELD_NAMES.includes(field.name)),
];
const PROPOSAL_FIELDS = FINDING_FIELDS.filter((field) => !NON_PROPOSAL_FIELDS.includes(field));
const UNPROPOSED = Object.fromEntries(NON_PROPOSAL_FIELDS.map((field) => [field.name, field.initial]));

const EXPLORATION_SCHEMAS = {
  reader: schema({ fields: Object.values(EXPLORATION_RECORD.fields), ops: ["list"], writable: {} }),
};
const FINDING_SCHEMAS = {
  finder: schema({ fields: FINDING_FIELDS, ops: ["add", "list"], writable: { add: PROPOSAL_FIELDS } }),
  judge: schema({
    fields: FINDING_FIELDS,
    ops: ["add", "edit", "list"],
    writable: { add: PROPOSAL_FIELDS, edit: [status, status_reason, rank, gain, complexity, duplicate_of] },
  }),
};

type ExplorationLog = Log<typeof EXPLORATION_RECORD.fields>;
type StartedExploration = { exploration: Exploration; explorationLog: ExplorationLog; findingLog: FindingLog };

/**
 * The findings of one exploration; one stored before `boundary`, an assessment, a resolution or `session` existed reads as without
 * them, also in a role's tool.
 */
class FindingLog extends Log<typeof FINDING_RECORD.fields> {
  constructor(folder: string) {
    super(FINDING_RECORD, join(folder, "findings.jsonl"), FINDING_SCHEMAS);
  }

  override async state(): Promise<Finding[]> {
    const findings = await super.state();
    return findings.map((finding) => ({ ...OPEN_RESOLUTION, ...UNASSESSED, ...finding, boundary: finding.boundary ?? [], session: finding.session ?? "" }));
  }

  protected override listIndex(schemaName: string, findings: Finding[], { all = false, ...filters }: Record<string, unknown>): string {
    if (typeof all !== "boolean") throw new MemoryStoreError("invalid", `all must be true or false, got ${JSON.stringify(all)}`);
    const listed = all ? findings : findings.filter((finding) => !isResolved(finding, findings));
    // Refuses a wrong filter before it is used to count.
    const index = super.listIndex(schemaName, listed, filters);
    const matching = findings.filter((finding) => Object.entries(filters).every(([field, value]) => finding[field as keyof Finding] === value));
    return [index, ...kindCounts(matching, findings)].join("\n");
  }
}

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
  return { exploration, explorationLog, findingLog: new FindingLog(folder) };
}

/** When `file` was last written, null when there is none. */
async function changedAt(file: string): Promise<number | null> {
  try {
    return (await stat(file)).mtimeMs;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}

/** `sessions` narrows to the findings these agent sessions recorded. */
type SessionScope = { sessions?: readonly string[] };

/** The paths of the explorations kept for `repository`, a memory_store's name, the last changed first; with `sessions` only those holding a finding of one, an unreadable one left out. */
export async function listExplorations(repository: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string[]> {
  const parent = `${repository}/explorations`;
  const folder = await explorationFolder(parent, options).catch((error: unknown) => {
    // A folder name such as `.os` cannot be a memory_store, so nothing is kept for it.
    if (error instanceof MemoryStoreError && error.code === "invalid_path") return null;
    throw error;
  });
  if (folder === null) return [];
  const entries = await readdir(folder, { withFileTypes: true }).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });
  const names = entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name);
  const dated = await Promise.all(names.map(async (name) => {
    const started = await changedAt(join(folder, name, "exploration.jsonl"));
    // One without findings yet counts from its start; a folder never started is no exploration.
    return started === null ? [] : [{ path: `${parent}/${name}`, changed: (await changedAt(join(folder, name, "findings.jsonl"))) ?? started }];
  }));
  const paths = dated.flat().toSorted((left, right) => right.changed - left.changed).map(({ path }) => path);
  if (sessions === undefined) return paths;
  const holdsOwn = await Promise.all(paths.map(async (path) => {
    // One broken exploration must not hide the others; the unscoped list still names it, and reading it there tells why.
    const findings = await readFindings(path, options).catch(() => []);
    return findings.some(({ session }) => sessions.includes(session));
  }));
  return paths.filter((_, index) => holdsOwn[index]);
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

/** `data` as a proposal, a missing `boundary` as []; throws `invalid` naming the field that breaks a rule of the record. */
export function findingProposal(data: unknown): FindingProposal {
  const isObject = typeof data === "object" && data !== null && !Array.isArray(data);
  if (!isObject) throw new MemoryStoreError("invalid", `a finding must be an object of fields, got ${JSON.stringify(data)}`);
  const unknownField = Object.keys(data).find((name) => !PROPOSAL_FIELDS.some((field) => field.name === name));
  if (unknownField !== undefined) throw new MemoryStoreError("invalid", `field ${unknownField} is not part of a proposed finding`);

  const proposal = { boundary: [], ...data };
  const values = FINDING_RECORD.check({ ...UNPROPOSED, ...proposal });
  FINDING_RECORD.validate?.({ id: "finding-1", values, changes: values, items: [] });
  return proposal as unknown as FindingProposal;
}

/** Every finding of a started exploration, in the order added. */
export async function readFindings(exploration: string, options: StoreOptions = {}): Promise<Finding[]> {
  const { findingLog } = await openExploration(exploration, options);
  return findingLog.state();
}

/**
 * Adds `proposals` in one append, all or nothing, and answers those added.
 * One whose title, kind, file and line a held finding has already is skipped, so a report can be loaded twice;
 * a held one resolved as fixed or obsolete does not count.
 */
export async function addFindings(
  exploration: string,
  proposals: readonly FindingProposal[],
  by: string,
  options: StoreOptions = {},
): Promise<Finding[]> {
  const { findingLog } = await openExploration(exploration, options);
  const checkedProposals = proposals.map(findingProposal);
  const added = await findingLog.appendWith(({ items }) => {
    const heldKeys = new Set(items.filter((finding) => !isResolvedAsGone(finding, items)).map(repetitionKey));
    const newProposals = checkedProposals.filter((proposal) => {
      const key = repetitionKey(proposal);
      const isNew = !heldKeys.has(key);
      heldKeys.add(key);
      return isNew;
    });
    return newProposals.map((data) => ({ op: "add", data }));
  }, by);
  const addedIds = new Set(added?.map((action) => action.id));
  return findingLog.query((finding) => addedIds.has(finding.id));
}

/** Equal for two reports of one finding. */
function repetitionKey({ title, kind, file, line }: FindingProposal): string {
  return JSON.stringify([title, kind, file, line]);
}

/**
 * Applies each verdict on its own, in order, and answers the refused ones.
 * One on a finding whose judgement is not due, or that repeats its link to a rejected original, changes nothing and is
 * no refusal, so a report can be loaded twice.
 */
export async function settleFindings(
  exploration: string,
  verdicts: readonly FindingVerdict[],
  by: string,
  options: StoreOptions = {},
): Promise<RefusedVerdict[]> {
  const { findingLog } = await openExploration(exploration, options);
  const refused: RefusedVerdict[] = [];
  for (const verdict of verdicts) {
    try {
      await settleFinding(findingLog, verdict, by);
    } catch (error) {
      const isRefusedVerdict = error instanceof MemoryStoreError && (error.code === "invalid" || error.code === "not_found");
      if (!isRefusedVerdict) throw error;
      refused.push({ id: verdict.id, refusal: error.message });
    }
  }
  return refused;
}

async function settleFinding(findingLog: FindingLog, { id, ...verdict }: FindingVerdict, by: string): Promise<void> {
  const resolutionField = Object.keys(verdict).find((name) => RESOLUTION_FIELD_NAMES.includes(name));
  if (resolutionField !== undefined) throw new MemoryStoreError("invalid", `field ${resolutionField} is not part of a verdict`);
  // The log takes a field set to undefined for a wrong value.
  const givenFields = Object.fromEntries(Object.entries(verdict).filter(([, value]) => value !== undefined));
  // A new verdict on a former duplicate must not keep the link to its rejected original.
  const data = { duplicate_of: duplicate_of.initial, ...givenFields };
  await findingLog.appendWith(({ items }) => {
    const finding = items.find((item) => item.id === id);
    if (finding === undefined) throw new MemoryStoreError("not_found", `the exploration has no finding ${id}`);
    const repeatsLink = finding.status === "duplicate" && verdict.duplicate_of === finding.duplicate_of;
    return isJudgementDue(finding, items) && !repeatsLink ? [{ op: "edit", id, data }] : null;
  }, by);
}

/** Marks the findings `ids` resolved, all or none, their verdicts unchanged; a resolution one has already is replaced. */
export async function resolveFindings(
  exploration: string,
  ids: readonly string[],
  resolution: Resolution,
  by: string,
  options: StoreOptions = {},
): Promise<void> {
  const unknownField = Object.keys(resolution).find((name) => !["resolution", "commit", "reason"].includes(name));
  if (unknownField !== undefined) throw new MemoryStoreError("invalid", `field ${unknownField} is not part of a resolution`);
  const { findingLog } = await openExploration(exploration, options);
  const data = {
    resolution: resolution.resolution,
    resolved_commit: resolution.commit ?? "",
    resolved_on: new Date().toISOString().slice(0, 10),
    resolution_reason: resolution.reason,
  };
  await findingLog.appendWith(() => [...new Set(ids)].map((id) => ({ op: "edit", id, data })), by);
}

/** Takes the resolutions of the findings `ids` away, all or none; throws `refused` when one has none of its own. */
export async function reopenFindings(exploration: string, ids: readonly string[], by: string, options: StoreOptions = {}): Promise<void> {
  const { findingLog } = await openExploration(exploration, options);
  await findingLog.appendWith(({ items }) => [...new Set(ids)].map((id) => {
    refuseWithoutOwnResolution(id, items);
    return { op: "edit", id, data: OPEN_RESOLUTION };
  }), by);
}

function refuseWithoutOwnResolution(id: string, findings: readonly Finding[]): void {
  const finding = findings.find((item) => item.id === id);
  if (finding === undefined) throw new MemoryStoreError("not_found", `the exploration has no finding ${id}`);
  if (finding.resolution) return;
  const resolving = resolvingFinding(finding, findings);
  const why = resolving ? `has no resolution of its own: it is resolved through ${resolving.id}` : "is not resolved";
  throw new MemoryStoreError("refused", `${id} ${why}`);
}

/** The report of a started exploration as Markdown: its open findings, with `all` the resolved ones too. */
export async function renderReport(exploration: string, options: StoreOptions & { all?: boolean } = {}): Promise<string> {
  const started = await openExploration(exploration, options);
  return reportMarkdown(started.exploration, await started.findingLog.state(), { all: options.all });
}

/** The short form of a started exploration as Markdown: open findings by priority, then what waits, was closed or settled; with `sessions` only theirs. */
export async function renderOverview(exploration: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string> {
  const started = await openExploration(exploration, options);
  return overviewMarkdown(started.exploration, await started.findingLog.state(), { sessions });
}
