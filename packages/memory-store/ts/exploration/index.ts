/**
 * The library `memory-store/exploration`: agents record, check and explain the problems they find in a repository, and
 * reports are rendered from them. It stores and renders only: it starts no agent and calls no model.
 */
import { readdir, stat } from "node:fs/promises";
import { join } from "node:path";
import {
  createMemoryStore, ifMissing, insideRoot, isMemoryStore, isRecord, Log, MemoryStoreError, resolveRoot, schema, splitPath,
  type Action, type Change, type LogView, type StoreOptions,
} from "../plugin-kit.ts";
import {
  currentFinding, EXPLORATION_RECORD, FINDING_RECORD, isJudgementDue, isResolved, isResolvedAsGone, isSeenBy, objectAt, OPEN_RESOLUTION, placesLine,
  PROPOSED_FIELDS, repetitionKey, resolvingFinding, type Exploration, type Finding, type FindingProposal,
} from "./records.ts";
import {
  briefText, checkedOutcomes, decideExplainerReport, failureChanges, type ExplainerDecision, type ExplainerRun, type UnusedOutcome,
} from "./explainer.ts";
import { checkedEvidence, type FindingReport } from "./report-tool.ts";
import { categoryCounts, overviewMarkdown, reportMarkdown } from "./report.ts";
import {
  decideReport, importChange, newImports, REPORTED_EXPLORATION, type ImportedFinding, type ReportDecision, type ReportOutcome, type ReportSource,
} from "./reported.ts";

export {
  COMPLEXITY_SCALE, EXPLORATION_CATEGORIES, GAIN_SCALE, isJudgementDue, isResolved, LEVELS, placesLine, RESOLUTIONS, STATUSES,
  type ExplainFailure, type Explanation, type Exploration, type Finding, type FindingProposal, type Level, type Sighting, type Solution,
} from "./records.ts";
export {
  explanationState, isClosedByExplainer, leftToCleanUp, MAX_CLEANED_TOGETHER, MAX_EXPLAINED_TOGETHER, readExplainerAnswer, waitingForExplanation,
  type ExplainerReport, type ExplainerRun, type ExplainerRunKind, type ExplanationState, type FindingOutcome,
} from "./explainer.ts";
export { IMPACTS, type Evidence, type FindingReport } from "./report-tool.ts";
export type { AgentAnswer } from "../plugin-kit.ts";
export {
  categoryNumbers, outdatedFindings, REPORTED_EXPLORATION, reportAnswer, type CategoryNumbers, type ImportedFinding, type ReportOutcome, type ReportSource,
} from "./reported.ts";
export {
  dismissFindings, readFindingDetails, readFindingsPanel, type FindingDetails, type FindingHead, type FindingRef,
  type FindingSection, type FindingsPanel, type PanelRequest, type PanelSection,
} from "./panel.ts";

/** What a caller says to resolve findings; the date of the marking is set here. */
export interface Resolution {
  resolution: NonNullable<Finding["resolution"]>;
  /** The commit the findings were checked at; only `dropped` needs none. */
  commit?: string;
  reason: string;
}

const FINDING_FIELDS = Object.values(FINDING_RECORD.fields);
/** What a finder writes. Taken from the record, as a schema knows only the record's own fields. */
const PROPOSAL_FIELDS: typeof FINDING_FIELDS = Object.keys(PROPOSED_FIELDS).map((name) => FINDING_RECORD.fields[name as keyof typeof PROPOSED_FIELDS]);
const NON_PROPOSAL_FIELDS = FINDING_FIELDS.filter((field) => !PROPOSAL_FIELDS.includes(field));
const UNPROPOSED = Object.fromEntries(NON_PROPOSAL_FIELDS.map((field) => [field.name, field.initial]));

const FINDING_SCHEMAS = {
  finder: schema({
    fields: FINDING_FIELDS,
    ops: ["add", "list"],
    writable: { add: PROPOSAL_FIELDS },
    indexExtra: (finding) => {
      const places = placesLine(finding as typeof finding & Pick<Finding, "evidence">);
      return places && `places: ${places}`;
    },
  }),
};

type ExplorationLog = Log<typeof EXPLORATION_RECORD.fields>;
type StartedExploration = { exploration: Exploration; explorationLog: ExplorationLog; findingLog: FindingLog };

type FindingFields = typeof FINDING_RECORD.fields;

/** The findings of one exploration, those stored in the old format too in the present shape. */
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
    return [index, ...categoryCounts(matching, findings)].join("\n");
  }
}

async function explorationFolder(path: string, options: StoreOptions): Promise<string> {
  const root = resolveRoot(options.root);
  return insideRoot(root, join(root, ...splitPath(path)));
}

function openExplorationLog(folder: string): ExplorationLog {
  return new Log(EXPLORATION_RECORD, join(folder, "exploration.jsonl"), {});
}

/** Throws `not_found` when no exploration was started at `path`. */
async function openExploration(path: string, options: StoreOptions): Promise<StartedExploration> {
  const folder = await explorationFolder(path, options);
  const explorationLog = openExplorationLog(folder);
  const [exploration] = (await isMemoryStore(folder)) ? await explorationLog.state() : [];
  if (!exploration) throw new MemoryStoreError("not_found", `no exploration at ${path}`);
  return { exploration, explorationLog, findingLog: new FindingLog(folder) };
}

/** When `file` was last written, null when there is none. */
async function changedAt(file: string): Promise<number | null> {
  const stats = await ifMissing(stat(file), null);
  return stats && stats.mtimeMs;
}

/** `sessions` narrows to the findings these agent sessions or chats recorded or saw again. */
type SessionScope = { sessions?: readonly string[] };

/** Whether anything can be kept for `repository`: a folder name such as `.os` cannot be a memory store. */
export async function canHoldExplorations(repository: string, options: StoreOptions = {}): Promise<boolean> {
  const folder = await unlessCode("invalid_path", explorationFolder(`${repository}/explorations`, options));
  return folder !== undefined;
}

/**
 * The paths of the explorations of `repository`, the last changed first; none for a name that cannot be a memory store.
 * With `sessions` only those holding a finding of one; a damaged exploration is then left out.
 */
export async function listExplorations(repository: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string[]> {
  if (!(await canHoldExplorations(repository, options))) return [];
  const parent = `${repository}/explorations`;
  const folder = await explorationFolder(parent, options);
  const entries = await ifMissing(readdir(folder, { withFileTypes: true }), []);
  const names = entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name);
  const dated = await Promise.all(names.map(async (name) => {
    const started = await changedAt(join(folder, name, "exploration.jsonl"));
    return started === null ? [] : [{ path: `${parent}/${name}`, changed: (await changedAt(join(folder, name, "findings.jsonl"))) ?? started }];
  }));
  const paths = dated.flat().toSorted((left, right) => right.changed - left.changed).map(({ path }) => path);
  if (sessions === undefined) return paths;
  const holdsOwn = await Promise.all(paths.map(async (path) => {
    const findings = await readFindingsUnlessDamaged(path, options);
    return findings !== null && findings.some((finding) => isSeenBy(finding, sessions));
  }));
  return paths.filter((_, index) => holdsOwn[index]);
}

/**
 * Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and `repository`.
 * Throws `invalid` for a wrong `start` and `refused` when the exploration exists already.
 */
export async function startExploration(exploration: string, start: unknown, options: StoreOptions = {}): Promise<void> {
  // Checked before the memory store is created too, so that a refused start leaves none behind.
  const values = EXPLORATION_RECORD.check({ clean_up_requested_on: "", ...objectAt(start, "start") });
  EXPLORATION_RECORD.validate?.({ id: "exploration-1", values, changes: values, items: [] });

  await createMemoryStore(exploration, [], options);
  const log = openExplorationLog(await explorationFolder(exploration, options));
  await log.appendWith(({ items }) => {
    if (items.length > 0) throw new MemoryStoreError("refused", `the exploration ${exploration} exists already`);
    return [{ op: "add", data: values }];
  }, "start");
}

/** `list` shows the finding `id` in full, or without one an index of those matching `data`. */
export type FinderRequest = { op: "add"; data: Record<string, unknown> } | { op: "list"; id?: string; data?: Record<string, unknown> };

/** The text a finder gets for its request; a refused one is answered too. Throws `not_found` for an unknown exploration. */
export async function answerFinder(exploration: string, request: FinderRequest, options: StoreOptions = {}): Promise<{ text: string; isError: boolean }> {
  const { findingLog } = await openExploration(exploration, options);
  const id = request.op === "list" ? request.id : undefined;
  // The log reads `id` and `reason` beside the fields: one inside `data` must not count as such.
  const answer = await findingLog.answer("finder", request.op, { ...request.data, id, reason: undefined }, "finder");
  return { text: answer.content.map((part) => part.text).join("\n"), isError: answer.isError === true };
}

/** `data` checked, with defaults for a missing `area` or `boundary`; throws `invalid` naming the wrong field. */
export function findingProposal(data: unknown): FindingProposal {
  if (!isRecord(data)) throw new MemoryStoreError("invalid", `a finding must be an object of fields, got ${JSON.stringify(data)}`);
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

const UNREADABLE_FILE_CODES: readonly unknown[] = ["EACCES", "EPERM", "EISDIR"];

function isDamagedExploration(error: unknown): boolean {
  return error instanceof MemoryStoreError || UNREADABLE_FILE_CODES.includes((error as NodeJS.ErrnoException).code);
}

/** The findings of `exploration`, null when its stored data is damaged or unreadable; any other error is thrown. */
export async function readFindingsUnlessDamaged(exploration: string, options: StoreOptions): Promise<Finding[] | null> {
  try {
    return await readFindings(exploration, options);
  } catch (error) {
    if (isDamagedExploration(error)) return null;
    throw error;
  }
}

/**
 * Adds `proposals`, all or none, and answers those added. One whose title, category and places of evidence a held finding
 * has already is skipped, unless that one is resolved as fixed or obsolete.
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

/** The exploration of the findings reported in `repository`, started when there is none. */
async function reportedExploration(repository: string, options: StoreOptions): Promise<StartedExploration> {
  if (!(await canHoldExplorations(repository, options))) {
    const rule = 'must not start with a dot and may hold only letters, digits, ".", "_" and "-"';
    throw new MemoryStoreError("invalid_path", `no finding can be kept for the repository folder "${repository}": its name ${rule}`);
  }
  const path = reportedPath(repository);
  const started = await unlessCode("not_found", openExploration(path, options));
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

/** Adds the findings whose `imported_from` is not held yet; they never count as repeats of each other. */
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

/** The reported findings in the order added; `[]` when none was ever reported. */
export async function readReportedFindings(repository: string, options: StoreOptions = {}): Promise<Finding[]> {
  if (!(await canHoldExplorations(repository, options))) return [];
  return (await unlessCode("not_found", readFindings(reportedPath(repository), options))) ?? [];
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
  if (!(await canHoldExplorations(repository, options))) return null;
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

/** Whether a clean-up is requested and not finished. */
export async function isCleanUpRunning(repository: string, options: StoreOptions = {}): Promise<boolean> {
  return (await requestedCleanUp(repository, options)) !== null;
}

/** The explainer's whole request: instructions, the given findings in full, one line per other open finding. */
export async function explainerBrief(run: ExplainerRun, options: StoreOptions = {}): Promise<string> {
  return briefText(run, await readFindings(run.exploration, options));
}

/**
 * Applies every usable outcome of `report`, an `ExplainerReport`; throws `invalid` for one of another shape.
 * `by` names the run: a report applied again under the same name changes nothing, so each run needs a name of its own.
 */
export async function applyExplainerReport(
  run: ExplainerRun,
  report: unknown,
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
 * Marks the findings `ids` resolved, all or none; their verdicts stay and an earlier resolution is replaced.
 * Those `isIncluded` refuses are left as they are.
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
 * Opens the findings `ids` again, all or none, so that no explainer closes them again; a rejected one becomes proposed.
 * Throws `refused` for one that is neither resolved nor rejected.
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

/** The report as Markdown: the unresolved findings, with `all` the resolved ones too. */
export async function renderReport(exploration: string, options: StoreOptions & { all?: boolean } = {}): Promise<string> {
  const started = await openExploration(exploration, options);
  return reportMarkdown(started.exploration, await started.findingLog.state(), { all: options.all });
}

/** The short form as Markdown: open findings by priority, then those not checked, closed and settled. */
export async function renderOverview(exploration: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string> {
  const started = await openExploration(exploration, options);
  return overviewMarkdown(started.exploration, await started.findingLog.state(), { sessions });
}
