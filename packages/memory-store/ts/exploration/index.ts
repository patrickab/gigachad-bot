/**
 * Library entry of the exploration plugin, published as `memory-store/exploration`: many agents record and judge
 * findings of one search through a repository, and a report is rendered from them.
 * - An exploration is a memory_store with two logs: `exploration.jsonl` holds its one `exploration` item,
 *   `findings.jsonl` its findings
 * - Findings are resolved by `resolveFindings` and opened again by `reopenFindings`, several in one append, all or
 *   nothing, never through a role's tool; a tool's list leaves resolved findings out unless asked for all
 * - A finding stored in an old format reads and is written to as one in the present shape: `FindingLog` turns it on the
 *   way out, in `state` and in the items a write decides on
 * - The roles differ only in their schemas here; the rules every write must keep are in `records.ts`
 * - Agents write one record at a time through their role's tool; a program that holds whole reports loads them with
 *   `addFindings` and `settleFindings`, which bear the same report twice
 * - `addFindings` takes a finding again once the held one is resolved as fixed or obsolete: whoever reports it then has
 *   still seen the problem
 * - `settleFindings` changes only findings whose judgement is due (`isJudgementDue`): proposed ones and duplicates of a
 *   rejected finding, unless resolved; any other verdict is final there
 * - What agents report while working on something else goes into the exploration `reported` of their repository, which the
 *   first report creates; `reported.ts` decides what a report does
 * - Stores and renders only: starts no agent and calls no model
 * - Works with `records.ts`, `reported.ts` and `report.ts`, with the core through `ts/plugin-kit.ts`; `cli.ts` is its command line
 */
import { readdir, stat } from "node:fs/promises";
import { join } from "node:path";
import {
  createMemoryStore, insideRoot, isMemoryStore, Log, MemoryStoreError, resolveRoot, Role, schema, splitPath,
  type Action, type Change, type LogView, type RecordTool, type StoreOptions,
} from "../plugin-kit.ts";
import {
  currentFinding, evidencePlace, EXPLORATION_RECORD, FINDING_RECORD, isJudgementDue, isResolved, isResolvedAsGone, isSeenBy, OPEN_RESOLUTION,
  repetitionKey, resolvingFinding, type Exploration, type Finding,
} from "./records.ts";
import type { FindingReport } from "./report-tool.ts";
import { categoryCounts, overviewMarkdown, reportMarkdown } from "./report.ts";
import {
  decideReport, importChange, newImports, type ImportedFinding, type ReportDecision, type ReportOutcome, type ReportSource,
} from "./reported.ts";

export {
  COMPLEXITY_SCALE, evidencePlace, EXPLORATION_CATEGORIES, GAIN_SCALE, isJudgementDue, isResolved, LEVELS, RESOLUTIONS, STATUSES,
  type Exploration, type Finding, type Sighting,
} from "./records.ts";
export { IMPACTS, type Evidence, type FindingReport } from "./report-tool.ts";
export {
  categoryNumbers, outdatedFindings, reportAnswer, type CategoryNumbers, type ImportedFinding, type ReportOutcome, type ReportSource,
} from "./reported.ts";

/** The name of the exploration that holds a repository's reported findings. */
export const REPORTED_EXPLORATION = "reported";

/** A finder adds and lists findings; a judge also settles them. */
export type ExplorationRole = "finder" | "judge";
export type ExplorationStart = { goal: string; yardstick: string; repository: string };
/** What a finder says about a finding; its verdict comes from a judge. */
export type FindingProposal = Pick<Finding, "title" | "category" | "impact" | "area" | "problem" | "evidence" | "boundary">;
export interface FindingVerdict {
  id: string;
  status: "confirmed" | "rejected" | "duplicate";
  status_reason: string;
  impact?: Finding["impact"];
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
const { title, category, impact, area, problem, evidence, boundary, status, status_reason, gain, complexity, duplicate_of } = FINDING_RECORD.fields;
const RESOLUTION_FIELD_NAMES = Object.keys(OPEN_RESOLUTION);
/** What a finder writes. */
const PROPOSAL_FIELDS: typeof FINDING_FIELDS = [title, category, impact, area, problem, evidence, boundary];
const NON_PROPOSAL_FIELDS = FINDING_FIELDS.filter((field) => !PROPOSAL_FIELDS.includes(field));
const UNPROPOSED = Object.fromEntries(NON_PROPOSAL_FIELDS.map((field) => [field.name, field.initial]));

const EXPLORATION_SCHEMAS = {
  reader: schema({ fields: Object.values(EXPLORATION_RECORD.fields), ops: ["list"], writable: {} }),
};
const FINDING_SCHEMAS = {
  finder: schema({ fields: FINDING_FIELDS, ops: ["add", "list"], writable: { add: PROPOSAL_FIELDS } }),
  judge: schema({
    fields: FINDING_FIELDS,
    ops: ["add", "edit", "list"],
    writable: { add: PROPOSAL_FIELDS, edit: [status, status_reason, impact, gain, complexity, duplicate_of] },
  }),
};

type ExplorationLog = Log<typeof EXPLORATION_RECORD.fields>;
type StartedExploration = { exploration: Exploration; explorationLog: ExplorationLog; findingLog: FindingLog };

type FindingFields = typeof FINDING_RECORD.fields;

/** The findings of one exploration, whatever format they were stored in, in the present shape. */
class FindingLog extends Log<FindingFields> {
  constructor(folder: string) {
    super(FINDING_RECORD, join(folder, "findings.jsonl"), FINDING_SCHEMAS);
  }

  override async state(): Promise<Finding[]> {
    return (await super.state()).map(currentFinding);
  }

  override async appendWith(decide: (view: LogView<FindingFields>) => Change<FindingFields>[] | null | Promise<Change<FindingFields>[] | null>, by: string): Promise<Action[] | null> {
    return super.appendWith((view) => decide({ ...view, items: view.items.map(currentFinding) }), by);
  }

  protected override listIndex(schemaName: string, findings: Finding[], { all = false, ...filters }: Record<string, unknown>): string {
    if (typeof all !== "boolean") throw new MemoryStoreError("invalid", `all must be true or false, got ${JSON.stringify(all)}`);
    const listed = all ? findings : findings.filter((finding) => !isResolved(finding, findings));
    // Refuses a wrong filter before it is used to count.
    const index = super.listIndex(schemaName, listed, filters);
    const matching = findings.filter((finding) => Object.entries(filters).every(([field, value]) => finding[field as keyof Finding] === value));
    return [withPlaces(index, findings), ...categoryCounts(matching, findings)].join("\n");
  }
}

/** `index` with the places of each finding, which the log's index leaves out: it shows only one-line fields. */
function withPlaces(index: string, findings: readonly Finding[]): string {
  const evidenceById = new Map(findings.map((finding) => [finding.id, finding.evidence]));
  const indexLines = index.split("\n").map((indexLine) => {
    const places = evidenceById.get(indexLine.split(" ", 1)[0]!)?.map(evidencePlace).join(", ");
    return places ? `${indexLine} | places: ${places.replace(/\s*[\r\n]\s*/g, " ")}` : indexLine;
  });
  return indexLines.join("\n");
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

/** `sessions` narrows to the findings these agent sessions or chats recorded or saw again. */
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
    return findings.some((finding) => isSeenBy(finding, sessions));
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

/** `data` as a proposal, a missing `area` as "" and a missing `boundary` as []; throws `invalid` naming the field that breaks a rule of the record. */
export function findingProposal(data: unknown): FindingProposal {
  const isObject = typeof data === "object" && data !== null && !Array.isArray(data);
  if (!isObject) throw new MemoryStoreError("invalid", `a finding must be an object of fields, got ${JSON.stringify(data)}`);
  const unknownField = Object.keys(data).find((name) => !PROPOSAL_FIELDS.some((field) => field.name === name));
  if (unknownField !== undefined) throw new MemoryStoreError("invalid", `field ${unknownField} is not part of a proposed finding`);

  const proposal = { area: "", boundary: [], ...data };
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
 * One whose title, category and places of evidence a held finding has already is skipped, so a report can be loaded twice;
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

const reportedPath = (repository: string): string => `${repository}/explorations/${REPORTED_EXPLORATION}`;

/** The log of the findings reported in `repository`, a memory_store's name; started when there is none. */
async function reportedLog(repository: string, options: StoreOptions): Promise<FindingLog> {
  const path = reportedPath(repository);
  const started = await unlessCode("not_found", openExploration(path, options)).catch((error: unknown) => {
    if (!(error instanceof MemoryStoreError) || error.code !== "invalid_path") throw error;
    const rule = 'must not start with a dot and may hold only letters, digits, ".", "_" and "-"';
    throw new MemoryStoreError("invalid_path", `no finding can be kept for the repository folder "${repository}": its name ${rule}`);
  });
  if (started) return started.findingLog;
  const start = {
    goal: `What agents noticed in ${repository} while working on something else`,
    yardstick: "It has real leverage and is worth acting on",
    repository,
  };
  // Refused when a parallel first report started it meanwhile.
  await unlessCode("refused", startExploration(path, start, options));
  return (await openExploration(path, options)).findingLog;
}

/** The result of `work`, undefined when it fails with `code`. */
async function unlessCode<Result>(code: MemoryStoreError["code"], work: Promise<Result>): Promise<Result | undefined> {
  try {
    return await work;
  } catch (error) {
    if (error instanceof MemoryStoreError && error.code === code) return undefined;
    throw error;
  }
}

/** Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats. */
export async function reportFinding(
  repository: string,
  report: FindingReport,
  source: ReportSource,
  options: StoreOptions = {},
): Promise<ReportOutcome> {
  findingProposal(report);
  const findingLog = await reportedLog(repository, options);
  let decision!: ReportDecision;
  const written = await findingLog.appendWith(({ items }) => {
    decision = decideReport(report, source, items, new Date().toISOString());
    return [decision.change];
  }, source.by);
  const finding = (await findingLog.get(written![0]!.id!))!;
  const { change, ...outcome } = decision;
  return { ...outcome, finding };
}

/** Adds those whose `imported_from` the log does not hold yet, in one append per role; never counted as duplicates of each other. */
export async function importFindings(
  repository: string,
  findings: ImportedFinding[],
  options: StoreOptions = {},
): Promise<{ imported: number; skipped: number }> {
  if (findings.length === 0) return { imported: 0, skipped: 0 };
  const findingLog = await reportedLog(repository, options);
  let imported = 0;
  for (const [role, findingsOfRole] of Map.groupBy(findings, ({ by }) => by)) {
    const added = await findingLog.appendWith(({ items }) => newImports(findingsOfRole, items).map(importChange), role);
    imported += added!.length;
  }
  return { imported, skipped: findings.length - imported };
}

/** The reported findings in log order; `[]` when none was ever reported. */
export async function readReportedFindings(repository: string, options: StoreOptions = {}): Promise<Finding[]> {
  const reading = unlessCode("not_found", readFindings(reportedPath(repository), options));
  // A folder name such as `.os` cannot be a memory_store, so nothing is kept for it.
  return (await unlessCode("invalid_path", reading)) ?? [];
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
