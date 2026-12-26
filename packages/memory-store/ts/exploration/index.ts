/**
 * Library entry of the exploration plugin, published as `memory-store/exploration`: many agents record and check
 * findings of one search through a repository, and a report is rendered from them.
 * - An exploration is a memory_store with two logs: `exploration.jsonl` holds its one `exploration` item,
 *   `findings.jsonl` its findings
 * - Findings are resolved by `resolveFindings` and opened again by `reopenFindings`, several in one append, all or
 *   nothing, never through a role's tool; a tool's list leaves resolved findings out unless asked for all
 * - A finding stored in an old format reads and is written to as one in the present shape: `FindingLog` turns it on the
 *   way out, in `state` and in the items a write decides on
 * - The rules every write must keep are in `records.ts`
 * - Agents add one record at a time through the finder's tool; a program that holds whole reports loads them with
 *   `addFindings` and `applyExplainerReport`, which bear the same report twice
 * - `addFindings` takes a finding again once the held one is resolved as fixed or obsolete: whoever reports it then has
 *   still seen the problem
 * - What agents report while working on something else goes into the exploration `reported` of their repository, which the
 *   first report or clean-up request creates; `reported.ts` decides what a report does
 * - An explainer is an agent that checks and explains findings: `explainer.ts` words its request and decides what its
 *   answer does. Whoever runs one keeps the clock and the queue
 * - A requested clean-up of all findings of a repository is noted on the exploration `reported` until it is finished
 * - Stores and renders only: starts no agent and calls no model
 * - What the app's Findings panel reads and dismisses is in `panel.ts`, published from here
 * - Works with `records.ts`, `reported.ts`, `explainer.ts`, `report.ts` and `panel.ts`, with the core through `ts/plugin-kit.ts`;
 *   `cli.ts` is its command line
 */
import { readdir, stat } from "node:fs/promises";
import { join } from "node:path";
import {
  createMemoryStore, insideRoot, isMemoryStore, Log, MemoryStoreError, resolveRoot, Role, schema, splitPath,
  type Action, type Change, type LogView, type RecordTool, type StoreOptions,
} from "../plugin-kit.ts";
import {
  currentFinding, EXPLORATION_RECORD, FINDING_RECORD, isJudgementDue, isResolved, isResolvedAsGone, isSeenBy, OPEN_RESOLUTION, placesLine,
  repetitionKey, resolvingFinding, type Exploration, type Finding,
} from "./records.ts";
import {
  briefText, checkedOutcomes, decideExplainerReport, failureChanges, type ExplainerDecision, type ExplainerReport, type ExplainerRun, type UnusedOutcome,
} from "./explainer.ts";
import { checkedEvidence, type FindingReport } from "./report-tool.ts";
import { categoryCounts, overviewMarkdown, reportMarkdown } from "./report.ts";
import {
  decideReport, importChange, newImports, REPORTED_EXPLORATION, type ImportedFinding, type ReportDecision, type ReportOutcome, type ReportSource,
} from "./reported.ts";

export {
  COMPLEXITY_SCALE, EXPLORATION_CATEGORIES, GAIN_SCALE, isJudgementDue, isResolved, LEVELS, placesLine, RESOLUTIONS, STATUSES,
  type ExplainFailure, type Explanation, type Exploration, type Finding, type Level, type Sighting, type Solution,
} from "./records.ts";
export {
  explanationState, isClosedByExplainer, leftToCleanUp, MAX_CLEANED_TOGETHER, MAX_EXPLAINED_TOGETHER, parseExplainerReport, waitingForExplanation,
  type ExplainerReport, type ExplainerRun, type ExplainerRunKind, type ExplanationState, type FindingOutcome,
} from "./explainer.ts";
export { IMPACTS, type Evidence, type FindingReport } from "./report-tool.ts";
export {
  categoryNumbers, outdatedFindings, REPORTED_EXPLORATION, reportAnswer, type CategoryNumbers, type ImportedFinding, type ReportOutcome, type ReportSource,
} from "./reported.ts";
export {
  dismissFindings, readFindingDetails, readFindingsPanel, type FindingDetails, type FindingHead, type FindingRef,
  type FindingSection, type FindingsPanel, type PanelRequest, type PanelSection,
} from "./panel.ts";

/** A finder adds and lists findings. */
export type ExplorationRole = "finder";
export type ExplorationStart = { goal: string; yardstick: string; repository: string };
/** What a finder says about a finding; its verdict comes later. */
export type FindingProposal = Pick<Finding, "title" | "category" | "impact" | "area" | "problem" | "evidence" | "boundary">;
/** What a caller says to resolve findings; the date of the marking is set here. */
export interface Resolution {
  resolution: NonNullable<Finding["resolution"]>;
  /** The commit the findings were checked at; only `dropped` needs none. */
  commit?: string;
  reason: string;
}

const FINDING_FIELDS = Object.values(FINDING_RECORD.fields);
const { title, category, impact, area, problem, evidence, boundary } = FINDING_RECORD.fields;
/** What a finder writes. */
const PROPOSAL_FIELDS: typeof FINDING_FIELDS = [title, category, impact, area, problem, evidence, boundary];
const NON_PROPOSAL_FIELDS = FINDING_FIELDS.filter((field) => !PROPOSAL_FIELDS.includes(field));
const UNPROPOSED = Object.fromEntries(NON_PROPOSAL_FIELDS.map((field) => [field.name, field.initial]));

const EXPLORATION_SCHEMAS = {
  reader: schema({
    fields: Object.values(EXPLORATION_RECORD.fields).filter((field) => field !== EXPLORATION_RECORD.fields.clean_up_requested_on),
    ops: ["list"],
    writable: {},
  }),
};
const FINDING_SCHEMAS = {
  finder: schema({ fields: FINDING_FIELDS, ops: ["add", "list"], writable: { add: PROPOSAL_FIELDS } }),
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
  const findingById = new Map(findings.map((finding) => [finding.id, finding]));
  const indexLines = index.split("\n").map((indexLine) => {
    const finding = findingById.get(indexLine.split(" ", 1)[0]!);
    const places = finding && placesLine(finding);
    return places ? `${indexLine} | places: ${places}` : indexLine;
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
  const values = EXPLORATION_RECORD.check({ clean_up_requested_on: "", ...start });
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

/** `data` as a proposal with its evidence as checked, a missing `area` as "" and a missing `boundary` as []; throws `invalid` naming the field that breaks a rule of the record. */
export function findingProposal(data: unknown): FindingProposal {
  const isObject = typeof data === "object" && data !== null && !Array.isArray(data);
  if (!isObject) throw new MemoryStoreError("invalid", `a finding must be an object of fields, got ${JSON.stringify(data)}`);
  const unknownField = Object.keys(data).find((name) => !PROPOSAL_FIELDS.some((field) => field.name === name));
  if (unknownField !== undefined) throw new MemoryStoreError("invalid", `field ${unknownField} is not part of a proposed finding`);

  const proposal = { area: "", boundary: [], ...data };
  const values = FINDING_RECORD.check({ ...UNPROPOSED, ...proposal });
  FINDING_RECORD.validate?.({ id: "finding-1", values, changes: values, items: [] });
  return { ...proposal, evidence: values.evidence!.map(checkedEvidence) } as unknown as FindingProposal;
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

export const reportedPath = (repository: string): string => `${repository}/explorations/${REPORTED_EXPLORATION}`;

/** The exploration of the findings reported in `repository`, a memory_store's name; started when there is none. */
async function reportedExploration(repository: string, options: StoreOptions): Promise<StartedExploration> {
  const path = reportedPath(repository);
  const started = await unlessCode("not_found", openExploration(path, options)).catch((error: unknown) => {
    if (!(error instanceof MemoryStoreError) || error.code !== "invalid_path") throw error;
    const rule = 'must not start with a dot and may hold only letters, digits, ".", "_" and "-"';
    throw new MemoryStoreError("invalid_path", `no finding can be kept for the repository folder "${repository}": its name ${rule}`);
  });
  if (started) return started;
  const start = {
    goal: `What agents noticed in ${repository} while working on something else`,
    yardstick: "It has real leverage and is worth acting on",
    repository,
  };
  // Refused when a parallel caller started it meanwhile.
  await unlessCode("refused", startExploration(path, start, options));
  return openExploration(path, options);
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
  const { findingLog } = await reportedExploration(repository, options);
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
  const { findingLog } = await reportedExploration(repository, options);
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

/** Records a clean-up of all explorations of `repository` and answers its time; throws `refused` when one is not finished. */
export async function requestCleanUp(repository: string, options: StoreOptions = {}): Promise<string> {
  const { explorationLog } = await reportedExploration(repository, options);
  const requestedOn = new Date().toISOString();
  await explorationLog.appendWith(({ items: [exploration] }) => {
    const unfinished = exploration!.clean_up_requested_on;
    if (unfinished) throw new MemoryStoreError("refused", `the clean-up of ${repository} requested at ${unfinished} is not finished`);
    return [{ op: "edit", id: exploration!.id, data: { clean_up_requested_on: requestedOn } }];
  }, "clean-up");
  return requestedOn;
}

/** The time of the unfinished clean-up of `repository`, null without one. */
export async function requestedCleanUp(repository: string, options: StoreOptions = {}): Promise<string | null> {
  const started = await unlessCode("not_found", openExploration(reportedPath(repository), options));
  // An exploration stored before the field existed lacks it.
  return started?.exploration.clean_up_requested_on || null;
}

/** Takes the request of a clean-up away; changes nothing without one. */
export async function finishCleanUp(repository: string, options: StoreOptions = {}): Promise<void> {
  const started = await unlessCode("not_found", openExploration(reportedPath(repository), options));
  await started?.explorationLog.appendWith(({ items: [exploration] }) => {
    if (!exploration!.clean_up_requested_on) return null;
    return [{ op: "edit", id: exploration!.id, data: { clean_up_requested_on: "" } }];
  }, "clean-up");
}

/** Whether a clean-up is requested and not finished; one small read, for a panel that asks every few seconds. */
export async function isCleanUpRunning(repository: string, options: StoreOptions = {}): Promise<boolean> {
  // A folder name such as `.os` cannot be a memory_store, so nothing is ever requested for it.
  return Boolean(await unlessCode("invalid_path", requestedCleanUp(repository, options)));
}

/** The agent's whole request: instructions, the given findings in full, one line per other open finding of that log. */
export async function explainerBrief(run: ExplainerRun, options: StoreOptions = {}): Promise<string> {
  return briefText(run, await readFindings(run.exploration, options));
}

/**
 * Applies every usable outcome of `report` in one append; a report applied twice changes nothing the second time.
 * `by` names the run, so give each run its own: a second clean-up report under the same name does not count as a new check.
 *
 * - `missed`: the given findings still without an outcome
 * - `refused`: the outcomes on other findings that were not applied
 */
export async function applyExplainerReport(
  run: ExplainerRun,
  report: ExplainerReport,
  by: string,
  options: StoreOptions = {},
): Promise<{ missed: UnusedOutcome[]; refused: UnusedOutcome[] }> {
  const { findingLog } = await openExploration(run.exploration, options);
  const { findings: outcomes } = checkedOutcomes(report);
  let decision!: ExplainerDecision;
  await findingLog.appendWith(({ items }) => {
    decision = decideExplainerReport(run, outcomes, items, by, new Date().toISOString());
    return decision.changes;
  }, by);
  return { missed: decision.missed, refused: decision.refused };
}

/** Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up. */
export async function recordExplainFailure(run: ExplainerRun, reason: string, by: string, options: StoreOptions = {}): Promise<void> {
  if (run.kind === "clean-up") return;
  const { findingLog } = await openExploration(run.exploration, options);
  await findingLog.appendWith(({ items }) => failureChanges(run, reason, items, new Date().toISOString()), by);
}

/**
 * Marks the findings `ids` resolved, all or none, their verdicts unchanged; a resolution one has already is replaced.
 * With `isIncluded` those it refuses are left as they are.
 */
export async function resolveFindings(
  exploration: string,
  ids: readonly string[],
  resolution: Resolution,
  by: string,
  { isIncluded = () => true, ...options }: StoreOptions & { isIncluded?: (finding: Finding) => boolean } = {},
): Promise<void> {
  const unknownField = Object.keys(resolution).find((name) => !["resolution", "commit", "reason"].includes(name));
  if (unknownField !== undefined) throw new MemoryStoreError("invalid", `field ${unknownField} is not part of a resolution`);
  const { findingLog } = await openExploration(exploration, options);
  const data = {
    resolution: resolution.resolution,
    resolved_commit: resolution.commit ?? "",
    resolved_on: new Date().toISOString().slice(0, 10),
    resolution_reason: resolution.reason,
    closed_by: "user" as const,
  };
  await findingLog.appendWith(({ items }) => {
    // An unknown id stays in, for the log to refuse.
    const includedIds = [...new Set(ids)].filter((id) => items.every((finding) => finding.id !== id || isIncluded(finding)));
    return includedIds.map((id) => ({ op: "edit", id, data }));
  }, by);
}

/**
 * Opens the findings `ids` again, all or none, and marks them so that no explainer closes them again.
 * Takes a resolution away and makes a rejected finding proposed; throws `refused` for one that has neither.
 */
export async function reopenFindings(exploration: string, ids: readonly string[], by: string, options: StoreOptions = {}): Promise<void> {
  const { findingLog } = await openExploration(exploration, options);
  await findingLog.appendWith(({ items }) => [...new Set(ids)].map((id) => {
    const { status } = closedFinding(id, items);
    const withoutRejection = status === "rejected" ? { status: "proposed" as const, status_reason: "" } : {};
    return { op: "edit", id, data: { ...OPEN_RESOLUTION, ...withoutRejection, explain_failures: [], reopened_on: new Date().toISOString() } };
  }), by);
}

/** The finding `id`; throws unless it is rejected or has a resolution of its own. */
function closedFinding(id: string, findings: readonly Finding[]): Finding {
  const finding = findings.find((item) => item.id === id);
  if (finding === undefined) throw new MemoryStoreError("not_found", `the exploration has no finding ${id}`);
  if (finding.resolution || finding.status === "rejected") return finding;
  const resolving = resolvingFinding(finding, findings);
  const why = resolving ? `has no resolution of its own: it is resolved through ${resolving.id}` : "is not resolved";
  throw new MemoryStoreError("refused", `${id} ${why}`);
}

/** The report of a started exploration as Markdown: its open findings, with `all` the resolved ones too. */
export async function renderReport(exploration: string, options: StoreOptions & { all?: boolean } = {}): Promise<string> {
  const started = await openExploration(exploration, options);
  return reportMarkdown(started.exploration, await started.findingLog.state(), { all: options.all });
}

/** The short form of a started exploration as Markdown: open findings by priority, then what is not checked, was closed or settled; with `sessions` only theirs. */
export async function renderOverview(exploration: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string> {
  const started = await openExploration(exploration, options);
  return overviewMarkdown(started.exploration, await started.findingLog.state(), { sessions });
}
