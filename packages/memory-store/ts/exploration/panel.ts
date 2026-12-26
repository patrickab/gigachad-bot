/**
 * What the app's Findings panel reads of a repository's explorations and dismisses in them; published through
 * `index.ts`. Alone decides the sections, their order and the scope: readers draw what they get.
 * - Ids are unique only within one exploration, so a finding is named by exploration and id
 * - A collapsed section answers its refs only, its findings once asked in `open`
 * - Git is asked once per answer, for the findings answered in full
 * - With `sessions` the panel holds what these saw; when they saw nothing, all of the repository
 * - An exploration that cannot be read is left out; an unreadable log of reported findings fails the read
 * - A head carries the explanation only in `important`; `explanationState` is told everywhere, the details carry both
 * - Works with `index.ts` for the logs and the clean-up, `explainer.ts` for what became of a finding's explanation,
 *   `reported.ts` for states and numbers, `report.ts` for the order within categories
 */
import { MemoryStoreError, type StoreOptions } from "../plugin-kit.ts";
import { explanationState, isClosedByExplainer, type ExplanationState } from "./explainer.ts";
import { isCleanUpRunning, listExplorations, readFindings, reportedPath, resolveFindings } from "./index.ts";
import { evidencePlace, isSeenBy, type Explanation, type Finding, type Level } from "./records.ts";
import { categoriesOf, byPriority } from "./report.ts";
import { IMPACTS, type Evidence } from "./report-tool.ts";
import { categoryNumbers, outdatedFindings, stateOf, type CategoryNumbers } from "./reported.ts";

export interface FindingRef {
  /** `<repository>/explorations/<name>` */
  exploration: string;
  id: string;
}

export interface FindingHead extends FindingRef {
  /** The id without `finding-`. */
  number: string;
  category: string;
  impact: Finding["impact"];
  title: string;
  /** The place of the first evidence, "" without one. */
  place: string;
  gain: Level | null;
  complexity: Level | null;
  /** 1 = seen once. */
  sightings: number;
  isOutdated: boolean;
  explanationState: ExplanationState;
  /** Null outside the section `important`. */
  explanation: Explanation | null;
  /** Why the explainer closed it, "" outside the section `closedByExplainer`. */
  closedReason: string;
}

export interface FindingDetails extends FindingRef {
  number: string;
  category: string;
  impact: Finding["impact"];
  title: string;
  problem: string;
  evidence: Evidence[];
  gain: Level | null;
  complexity: Level | null;
  statusReason: string;
  explanationState: ExplanationState;
  explanation: Explanation | null;
  /** Stored in the old format only, else "", as `expectedGain` and `addedComplexity`. */
  proposedChange: string;
  expectedGain: string;
  addedComplexity: string;
  session: string;
  chat: string;
  task: string;
  wave: string;
  plan: string;
  sightings: Finding["sightings"];
  isOutdated: boolean;
}

export interface FindingSection {
  /** Every finding of the section, in order. */
  refs: FindingRef[];
  /** Null for a collapsed section nobody asked for. */
  findings: FindingHead[] | null;
}

export type PanelSection = "medium" | "closedByExplainer";

export interface FindingsPanel {
  scope: "own" | "repository";
  /** The open reported findings of impact critical and high. */
  important: FindingSection;
  medium: FindingSection;
  /** Of the reported findings and the shown exploration, the last changed first. */
  closedByExplainer: FindingSection;
  /** The explorations' paths, the last changed first, without the log of reported findings. */
  explorations: string[];
  /** The one shown in `explored`. */
  exploration: string | null;
  explored: FindingSection;
  /** Of all reported findings of the repository, the most reported first. */
  categories: (Omit<CategoryNumbers, "sightings"> & { category: string })[];
  isCleanUpRunning: boolean;
}

export interface PanelRequest {
  /** The repository's primary checkout, read by git to tell which findings are outdated. */
  directory: string;
  /** Agent sessions or chats. */
  sessions?: readonly string[];
  /** The path of the exploration to show; the first listed one when it is not among them. */
  exploration?: string;
  /** The collapsed sections to answer in full. */
  open?: readonly PanelSection[];
}

const BLANK_DISMISS_REASON = "Dismissed without a reason";

/** A finding and the log that holds it. */
interface LogFinding {
  exploration: string;
  finding: Finding;
}

interface Log {
  exploration: string;
  findings: Finding[];
}

export async function readFindingsPanel(repository: string, request: PanelRequest, options: StoreOptions = {}): Promise<FindingsPanel> {
  const { directory, sessions, open = [] } = request;
  const { reported, explored } = await readLogs(repository, options);

  const isOwn = (finding: Finding): boolean => sessions !== undefined && isSeenBy(finding, sessions);
  const isOwnScope = [reported, ...explored].some((log) => log.findings.some(isOwn));
  const isInScope = (finding: Finding): boolean => !isOwnScope || isOwn(finding);

  const listed = explored.filter((log) => !isOwnScope || log.findings.some(isOwn));
  const shown = listed.find((log) => log.exploration === request.exploration) ?? listed[0];

  const urgent = logFindings(reported.exploration, reported.findings.filter((finding) => isOpen(finding) && isInScope(finding)).toSorted(byUrgency));
  const important = urgent.filter(({ finding }) => finding.impact !== "medium");
  const medium = urgent.filter(({ finding }) => finding.impact === "medium");
  const shownFindings = shown ? logFindings(shown.exploration, byCategory(shown.findings.filter((finding) => isOpen(finding) && isInScope(finding)))) : [];
  const closedByExplainer = [reported, ...(shown ? [shown] : [])]
    .flatMap((log) => logFindings(log.exploration, log.findings.filter((finding) => isClosedByExplainer(finding) && isInScope(finding))))
    .toSorted((left, right) => right.finding.at.localeCompare(left.finding.at));

  const isMediumOpen = open.includes("medium");
  const isClosedOpen = open.includes("closedByExplainer");
  const answeredInFull = [...important, ...shownFindings, ...(isMediumOpen ? medium : []), ...(isClosedOpen ? closedByExplainer : [])];
  const outdated = await outdatedAmong(answeredInFull, directory);
  const section = (entries: LogFinding[], { isCollapsed = false, isExplained = false } = {}): FindingSection => ({
    refs: entries.map(({ exploration, finding }) => ({ exploration, id: finding.id })),
    findings: isCollapsed ? null : entries.map((entry) => findingHead(entry, { isOutdated: outdated.has(entry), isExplained })),
  });

  return {
    scope: isOwnScope ? "own" : "repository",
    important: section(important, { isExplained: true }),
    medium: section(medium, { isCollapsed: !isMediumOpen }),
    closedByExplainer: section(closedByExplainer, { isCollapsed: !isClosedOpen }),
    explorations: listed.map((log) => log.exploration),
    exploration: shown?.exploration ?? null,
    explored: section(shownFindings),
    categories: orderedCategories(reported.findings),
    isCleanUpRunning: await isCleanUpRunning(repository, options),
  };
}

/** The details of `refs` in the order asked; throws `not_found` for an unknown one. */
export async function readFindingDetails(refs: readonly FindingRef[], directory: string, options: StoreOptions = {}): Promise<FindingDetails[]> {
  const explorations = [...new Set(refs.map((ref) => ref.exploration))];
  const logs = new Map(await Promise.all(explorations.map(async (path) => [path, await readFindings(path, options)] as const)));
  const entries = refs.map(({ exploration, id }): LogFinding => {
    const finding = logs.get(exploration)!.find((item) => item.id === id);
    if (!finding) throw new MemoryStoreError("not_found", `${exploration} has no finding ${id}`);
    return { exploration, finding };
  });
  const outdated = await outdatedAmong(entries, directory);
  return entries.map((entry) => findingDetails(entry, outdated.has(entry)));
}

/**
 * Resolves the open ones of `refs` as dropped, log after log; findings already closed are left as they are.
 * A blank `reason` is stored as "Dismissed without a reason".
 */
export async function dismissFindings(refs: readonly FindingRef[], reason: string, by: string, options: StoreOptions = {}): Promise<void> {
  const resolution = { resolution: "dropped" as const, reason: reason.trim() === "" ? BLANK_DISMISS_REASON : reason };
  for (const [exploration, refsOfLog] of Map.groupBy(refs, (ref) => ref.exploration)) {
    const ids = refsOfLog.map((ref) => ref.id);
    await resolveFindings(exploration, ids, resolution, by, { ...options, isIncluded: isOpen });
  }
}

/** The log of reported findings and, the last changed first, the readable explorations beside it. */
async function readLogs(repository: string, options: StoreOptions): Promise<{ reported: Log; explored: Log[] }> {
  const reportedExploration = reportedPath(repository);
  const paths = await listExplorations(repository, options);
  const reportedFindings = paths.includes(reportedExploration) ? await readFindings(reportedExploration, options) : [];
  const otherLogs = await Promise.all(paths.filter((path) => path !== reportedExploration).map(async (path) => {
    // One broken exploration must not hide the reported findings and the other explorations.
    const findings = await readFindings(path, options).catch(() => null);
    return findings && { exploration: path, findings };
  }));
  return {
    reported: { exploration: reportedExploration, findings: reportedFindings },
    explored: otherLogs.filter((log) => log !== null),
  };
}

function logFindings(exploration: string, findings: readonly Finding[]): LogFinding[] {
  return findings.map((finding) => ({ exploration, finding }));
}

function isOpen(finding: Finding): boolean {
  return finding.status !== "duplicate" && stateOf(finding) === "open";
}

/** Critical first; within an impact the more often seen, then the one first seen last. */
function byUrgency(left: Finding, right: Finding): number {
  return (
    IMPACTS.indexOf(left.impact) - IMPACTS.indexOf(right.impact) ||
    right.sightings.length - left.sightings.length ||
    right.sightings[0]!.date.localeCompare(left.sightings[0]!.date)
  );
}

/** Grouped by category in the report's order, the most valuable of each first. */
function byCategory(findings: readonly Finding[]): Finding[] {
  return categoriesOf(findings).flatMap((category) => findings.filter((finding) => finding.category === category).toSorted(byPriority));
}

function orderedCategories(findings: readonly Finding[]): FindingsPanel["categories"] {
  return Object.entries(categoryNumbers(findings))
    .map(([category, { sightings, ...numbers }]) => ({ category, ...numbers }))
    .toSorted((left, right) => right.reported - left.reported);
}

/** The entries whose finding is outdated in the checkout `directory`. */
async function outdatedAmong(entries: readonly LogFinding[], directory: string): Promise<Set<LogFinding>> {
  // Ids repeat between logs, so each entry goes under its index.
  const outdatedIds = await outdatedFindings(entries.map(({ finding }, index) => ({ ...finding, id: String(index) })), directory);
  return new Set(entries.filter((_, index) => outdatedIds.has(String(index))));
}

/** What a head and the details of a finding share. */
function findingSummary({ exploration, finding }: LogFinding, isOutdated: boolean) {
  const { id, category, impact, title, gain, complexity } = finding;
  return {
    exploration,
    id,
    number: id.replace("finding-", ""),
    category,
    impact,
    title,
    gain: gain ?? null,
    complexity: complexity ?? null,
    isOutdated,
    explanationState: explanationState(finding, exploration),
  };
}

function findingHead(entry: LogFinding, { isOutdated, isExplained }: { isOutdated: boolean; isExplained: boolean }): FindingHead {
  const { finding } = entry;
  const { evidence, sightings, explanation } = finding;
  const firstEvidence = evidence[0];
  return {
    ...findingSummary(entry, isOutdated),
    place: firstEvidence ? evidencePlace(firstEvidence) : "",
    sightings: sightings.length,
    explanation: isExplained ? explanation : null,
    closedReason: isClosedByExplainer(finding) ? finding.resolution_reason || finding.status_reason : "",
  };
}

function findingDetails(entry: LogFinding, isOutdated: boolean): FindingDetails {
  const { finding } = entry;
  const { problem, evidence, explanation, session, chat, task, wave, plan, sightings } = finding;
  return {
    ...findingSummary(entry, isOutdated),
    problem,
    evidence,
    explanation,
    statusReason: finding.status_reason,
    proposedChange: finding.proposed_change,
    expectedGain: finding.expected_gain,
    addedComplexity: finding.added_complexity,
    session,
    chat,
    task,
    wave,
    plan,
    sightings,
  };
}
