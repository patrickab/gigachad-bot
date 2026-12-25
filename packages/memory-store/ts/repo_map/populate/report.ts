/**
 * Formats what `repo-map populate` prints on stdout: the dry-run listing and the report of a run (pure).
 *
 * - Consumes the shapes of ./types.ts (outcomes from fan-out) and ../scouting/types.ts (notes groups, scout runs), the
 *   overviews pass's groups and outcomes (./overview-pass.ts), the check's plan and outcome (../checks/types.ts), those of
 *   the workflow, decoupling and judge passes (../explore/types.ts) and repo-map's FileState and RenderResult
 * - Provides `dryRunListing` and `runReport`, used by ./populate.ts
 * - A pass that did not run (`--only`) is null and has no section; each section that ran shows its groups, scouts
 *   started, written and missed per group (each missed path named), scout failures, its wall time and its cost
 * - A check's section names every page checked, skipped, unchecked and uncheckable, every correction and every wrong
 *   documentation; texts written by scouts are put on one line each, so that they cannot break the layout
 * - An exploring run ends with the exploration's rendered report, unchanged; without an exploration no line about findings
 *   appears, except in a check that collected an earlier run's scout and stored its findings
 * - A scout counts as started when the factory answered it with an id; a cost line appears only when at least
 *   one answer of its pass carried a cost
 * - An overviews pass that asked for directories and wrote none gets one line naming the likely cause: the
 *   factory on PATH takes no structured overview; never in any other case
 * - The before and after lines count the files per state and those with and without a note
 */
import {
  ERROR_KINDS,
  type CheckGroupOutcome,
  type CheckOutcome,
  type CheckPlan,
  type Correction,
  type SourceLine,
  type UncheckedPage,
  type WrongDocumentation,
} from "../checks/types.ts";
import type {
  DecouplingOutcome,
  DecouplingPlan,
  JudgeOutcome,
  JudgePlan,
  LeftOver,
  WorkflowOutcome,
  WorkflowPlan,
} from "../explore/types.ts";
import type { FileState, RenderResult } from "../index.ts";
import type { Group, ScoutRun, SizedFile } from "../scouting/types.ts";
import type { OverviewGroup, OverviewGroupOutcome } from "./overview-pass.ts";
import type { GroupOutcome, PassName } from "./types.ts";

export type StateCounts = Record<FileState, number>;

/** A snapshot's files counted per state and by whether they have a note. */
export interface FileCounts {
  states: StateCounts;
  withNote: number;
  withoutNote: number;
}

/** What one pass of a run did; outcomes in run order. */
export interface PassSummary<Outcome> {
  outcomes: readonly Outcome[];
  wallTimeSeconds: number;
}

/** What one check of a run did. */
export interface CheckSummary extends CheckOutcome {
  wallTimeSeconds: number;
}

/** What one exploring pass of a run did. */
export type TimedOutcome<Outcome> = Outcome & { wallTimeSeconds: number };

/** Everything a run's report shows; a pass that did not run is null. */
export interface RunSummary {
  notes: PassSummary<GroupOutcome> | null;
  noteCheck: CheckSummary | null;
  overviews: PassSummary<OverviewGroupOutcome> | null;
  overviewCheck: CheckSummary | null;
  workflows: TimedOutcome<WorkflowOutcome> | null;
  decoupling: TimedOutcome<DecouplingOutcome> | null;
  judgement: TimedOutcome<JudgeOutcome> | null;
  skipped: readonly string[];
  tooLarge: readonly SizedFile[];
  countsBefore: FileCounts;
  countsAfter: FileCounts;
  wallTimeSeconds: number;
  render: RenderResult;
  /** null when the work directory was removed. */
  keptWorkDirectory: string | null;
  /** The rendered report of the exploration the run worked in; null without one. */
  explorationReport: string | null;
}

/** The groups a dry run would start per pass; a pass that would not run is null. */
export interface DryRunSummary {
  notesGroups: readonly Group[] | null;
  noteCheck: CheckPlan | null;
  overviewGroups: readonly OverviewGroup[] | null;
  overviewCheck: CheckPlan | null;
  workflows: WorkflowPlan | null;
  decoupling: DecouplingPlan | null;
  judgement: JudgePlan | null;
  skipped: readonly string[];
  tooLarge: readonly SizedFile[];
}

/** What every outcome of a pass carries, whatever its group. */
interface PassOutcome {
  group: { index: number };
  written: readonly string[];
  missed: readonly string[];
  scoutRuns: readonly ScoutRun[];
}

const FILE_STATES: readonly FileState[] = ["unexplored", "stale", "check", "current"];
const NO_STRUCTURED_OVERVIEW_CAUSE =
  "Likely cause: the scouts' map_write of the factory on PATH takes no structured overview " +
  "(an installed release older than the one with structured overview writes)";

/** Per pass that would run its groups and what no scout gets; all but the notes pass are planned from what is stored now. */
export function dryRunListing(summary: DryRunSummary): string {
  const lines = [`Dry run: nothing started, nothing written.`];
  if (summary.notesGroups !== null) {
    lines.push("Notes pass:", ...notesGroupLines(summary.notesGroups), ...skippedLines(summary));
  }
  if (summary.noteCheck !== null) lines.push(...checkPlanLines("notes", summary.noteCheck));
  if (summary.overviewGroups !== null) {
    lines.push("Overviews pass (estimated from the map as it is now):", ...overviewGroupLines(summary.overviewGroups));
  }
  if (summary.overviewCheck !== null) lines.push(...checkPlanLines("overviews", summary.overviewCheck));
  if (summary.workflows !== null) lines.push(...workflowPlanLines(summary.workflows));
  if (summary.decoupling !== null) lines.push(...decouplingPlanLines(summary.decoupling));
  if (summary.judgement !== null) lines.push(...judgePlanLines(summary.judgement));
  return lines.join("\n") + "\n";
}

export function runReport(summary: RunSummary): string {
  const isExploring = summary.explorationReport !== null;
  const lines: string[] = [];
  if (summary.notes !== null) {
    lines.push("Notes pass:", ...notesGroupLines(summary.notes.outcomes.map((outcome) => outcome.group)));
    lines.push(...skippedLines(summary), ...passLines("notes", summary.notes));
  }
  if (summary.noteCheck !== null) lines.push(...checkLines("notes", summary.noteCheck, isExploring));
  if (summary.overviews !== null) {
    lines.push("Overviews pass:", ...overviewGroupLines(summary.overviews.outcomes.map((outcome) => outcome.group)));
    lines.push(...passLines("overviews", summary.overviews), ...overviewCauseLines(summary.overviews.outcomes));
  }
  if (summary.overviewCheck !== null) lines.push(...checkLines("overviews", summary.overviewCheck, isExploring));
  if (summary.workflows !== null) lines.push(...workflowLines(summary.workflows));
  if (summary.decoupling !== null) lines.push(...decouplingLines(summary.decoupling));
  if (summary.judgement !== null) lines.push(...judgeLines(summary.judgement));
  lines.push(
    `Files before: ${fileCountsText(summary.countsBefore)}`,
    `Files after: ${fileCountsText(summary.countsAfter)}`,
    `Wall time: ${summary.wallTimeSeconds.toFixed(1)} s`,
    ...renderLines(summary.render),
  );
  if (summary.keptWorkDirectory !== null) lines.push(`Work directory kept: ${summary.keptWorkDirectory}`);
  const report = lines.join("\n") + "\n";
  return summary.explorationReport === null ? report : `${report}\n${summary.explorationReport}`;
}

/** Per group its written and missed items, then the pass's scouts started, wall time and cost. */
function passLines(passName: PassName, pass: PassSummary<PassOutcome>): string[] {
  const scoutRuns = pass.outcomes.flatMap((outcome) => outcome.scoutRuns);
  return [
    ...pass.outcomes.flatMap((outcome) => outcomeLines(passName, outcome)),
    `Scouts started: ${startedScoutCount(scoutRuns)}`,
    `Wall time of the ${passName} pass: ${pass.wallTimeSeconds.toFixed(1)} s`,
    ...costLines(scoutRuns),
  ];
}

function checkPlanLines(checkedPages: PassName, plan: CheckPlan): string[] {
  return [
    `Check of ${checkedPages} (planned from the map as it is now):`,
    ...plannedGroupLines(plan.groups.map((paths) => paths.map(directoryLabel))),
    ...pathListLines("Already checked", plan.alreadyChecked.map(directoryLabel)),
    ...pathListLines("Not checkable", plan.uncheckable.map(uncheckedPageText)),
  ];
}

function plannedGroupLines(groups: readonly (readonly string[])[]): string[] {
  if (groups.length === 0) return ["Groups: none"];
  return ["Groups:", ...groups.map((names, index) => `  ${index + 1}. ${names.join(", ")}`)];
}

function workflowPlanLines(plan: WorkflowPlan): string[] {
  const toExplore =
    plan.workflows === null
      ? ["Workflows to explore: a scout lists them first"]
      : pathListLines("Workflows to explore", plan.workflows.map(onOneLine));
  return [
    "Workflow pass (planned from the exploration as it is now):",
    ...toExplore,
    ...pathListLines("Explored before, in any scope", plan.alreadyExplored.map(onOneLine)),
  ];
}

function decouplingPlanLines(plan: DecouplingPlan): string[] {
  return [
    "Decoupling pass (planned from the map and the exploration as they are now):",
    ...plannedGroupLines(plan.groups),
    ...pathListLines("Already examined", plan.alreadyExamined),
  ];
}

function judgePlanLines(plan: JudgePlan): string[] {
  return ["Judge pass (planned from the findings recorded so far):", ...plannedGroupLines(plan.groups)];
}

/** The pages by what became of them, what the scouts found, then scouts, wall time and cost. */
function checkLines(checkedPages: PassName, check: CheckSummary, isExploring: boolean): string[] {
  const { groups } = check;
  const scoutRuns = groups.flatMap((group) => group.scoutRuns);
  const findingCount = groups.reduce((sum, group) => sum + group.findingCount, 0);
  const showsFindingCount = isExploring || findingCount > 0;
  return [
    `Check of ${checkedPages}:`,
    ...groups.flatMap(checkGroupLines),
    ...pathListLines("Checked", groups.flatMap((group) => group.checked).map(directoryLabel)),
    ...pathListLines("Skipped as already checked", check.alreadyChecked.map(directoryLabel)),
    ...pathListLines("Left unchecked", groups.flatMap((group) => group.unchecked).map(uncheckedPageText)),
    ...pathListLines("Not checkable", check.uncheckable.map(uncheckedPageText)),
    ...correctionLines(groups.flatMap((group) => group.corrections)),
    ...wrongDocumentationLines(groups.flatMap((group) => group.wrongDocumentation)),
    ...(showsFindingCount ? [findingCountLine(findingCount)] : []),
    ...effortLines(`check of ${checkedPages}`, scoutRuns, check.wallTimeSeconds),
  ];
}

function workflowLines(pass: TimedOutcome<WorkflowOutcome>): string[] {
  const listFailureLines = pass.listFailure === null ? [] : [`Listing the workflows failed, so others can be unexplored: ${onOneLine(pass.listFailure)}`];
  return [
    "Workflow pass:",
    ...listFailureLines,
    ...scoutFailureLines(pass.scoutRuns),
    ...pathListLines("Explored", pass.explored.map(onOneLine)),
    ...pathListLines("Explored before, in any scope", pass.alreadyExplored.map(onOneLine)),
    ...pathListLines("Left unexplored", pass.unexplored.map(leftOverText)),
    findingCountLine(pass.findingCount),
    ...effortLines("workflow pass", pass.scoutRuns, pass.wallTimeSeconds),
  ];
}

function decouplingLines(pass: TimedOutcome<DecouplingOutcome>): string[] {
  return [
    "Decoupling pass:",
    ...scoutFailureLines(pass.scoutRuns),
    ...pathListLines("Examined", pass.examined),
    ...pathListLines("Skipped as already examined", pass.alreadyExamined),
    ...pathListLines("Left unexamined", pass.unexamined.map(leftOverText)),
    findingCountLine(pass.findingCount),
    ...effortLines("decoupling pass", pass.scoutRuns, pass.wallTimeSeconds),
  ];
}

/** The ids of the findings by their verdict; those an aborted run's judge settled can lie outside the scope, the unjudged cannot. */
function judgeLines(pass: TimedOutcome<JudgeOutcome>): string[] {
  return [
    "Judge pass:",
    ...scoutFailureLines(pass.scoutRuns),
    ...pathListLines("Confirmed", pass.confirmed),
    ...pathListLines("Rejected", pass.rejected),
    ...pathListLines("Duplicates", pass.duplicates),
    ...pathListLines("Left unjudged in the scope", pass.unjudged.map(leftOverText)),
    ...effortLines("judge pass", pass.scoutRuns, pass.wallTimeSeconds),
  ];
}

function leftOverText({ name, reason }: LeftOver): string {
  return `${onOneLine(name)}: ${onOneLine(reason)}`;
}

/** Without those an earlier run or an earlier load of the same report had added. */
function findingCountLine(findingCount: number): string {
  return `Findings added in this run: ${findingCount}`;
}

/** Scouts, wall time and cost of a pass that also collects the scouts an aborted run left open. */
function effortLines(passLabel: string, scoutRuns: readonly ScoutRun[], wallTimeSeconds: number): string[] {
  return [
    `Scouts started or collected from an earlier run: ${startedScoutCount(scoutRuns)}`,
    `Wall time of the ${passLabel}: ${wallTimeSeconds.toFixed(1)} s`,
    ...costLines(scoutRuns),
  ];
}

function checkGroupLines(group: CheckGroupOutcome): string[] {
  return [
    `Group ${group.index}: ${group.checked.length} checked, ${group.unchecked.length} left unchecked`,
    ...scoutFailureLines(group.scoutRuns),
  ];
}

function uncheckedPageText(page: UncheckedPage): string {
  return `${directoryLabel(page.path)}: ${onOneLine(page.reason)}`;
}

function correctionLines(corrections: readonly Correction[]): string[] {
  if (corrections.length === 0) return ["Corrections: none"];
  return [
    `Corrections: ${corrections.length} (${errorKindCountsText(corrections)})`,
    ...corrections.flatMap((correction) => findingLines(directoryLabel(correction.path), correction)),
  ];
}

/** Only the kinds that occur, the most frequent first. */
function errorKindCountsText(corrections: readonly Correction[]): string {
  const counts = ERROR_KINDS.map((errorKind) => ({
    errorKind,
    count: corrections.filter((correction) => correction.errorKind === errorKind).length,
  }));
  const occurring = counts.filter(({ count }) => count > 0).sort((left, right) => right.count - left.count);
  return occurring.map(({ errorKind, count }) => `${errorKind} ${count}`).join(", ");
}

function wrongDocumentationLines(wrongDocumentation: readonly WrongDocumentation[]): string[] {
  if (wrongDocumentation.length === 0) return ["Wrong docstrings, comments and READMEs: none"];
  return [
    `Wrong docstrings, comments and READMEs, left as they are: ${wrongDocumentation.length}`,
    ...wrongDocumentation.flatMap((finding) => findingLines(sourceLineText(finding.place), finding)),
  ];
}

/** An empty correction means that the claim was deleted. */
function findingLines(place: string, finding: Omit<WrongDocumentation, "place">): string[] {
  return [
    `  - ${place} (${finding.errorKind})`,
    `      wrong: ${onOneLine(finding.claim)}`,
    `      correct: ${onOneLine(finding.correction) || "(claim deleted)"}`,
    `      evidence: ${finding.evidence.map(sourceLineText).join(", ")}`,
  ];
}

function sourceLineText({ path, line }: SourceLine): string {
  return `${path}:${line}`;
}

function onOneLine(text: string): string {
  return text.trim().replace(/\s+/g, " ");
}

/** The likely-cause line when the pass asked for at least one directory and wrote none. */
function overviewCauseLines(outcomes: readonly OverviewGroupOutcome[]): string[] {
  const askedCount = outcomes.reduce((sum, outcome) => sum + outcome.written.length + outcome.missed.length, 0);
  const writtenCount = outcomes.reduce((sum, outcome) => sum + outcome.written.length, 0);
  const isNoneWrittenOfAsked = askedCount > 0 && writtenCount === 0;
  return isNoneWrittenOfAsked ? [NO_STRUCTURED_OVERVIEW_CAUSE] : [];
}

/** The render's output directory, then each file it wrote and each it removed, relative to that directory. */
function renderLines(render: RenderResult): string[] {
  return [
    `Render: ${render.outDir}`,
    ...pathListLines("Rendered files written", render.written),
    ...pathListLines("Rendered files removed", render.removed),
  ];
}

function pathListLines(title: string, paths: readonly string[]): string[] {
  if (paths.length === 0) return [`${title}: none`];
  return [`${title}:`, ...paths.map((path) => `  - ${path}`)];
}

function notesGroupLines(groups: readonly Group[]): string[] {
  if (groups.length === 0) return ["Groups: none"];
  const listed = groups.map(
    (group) => `  ${group.index}. ${group.parts.join(", ")}: ${group.files.length} files, ${tokensText(group.tokens)} tokens`,
  );
  return ["Groups:", ...listed];
}

function overviewGroupLines(groups: readonly OverviewGroup[]): string[] {
  if (groups.length === 0) return ["Groups: none"];
  const listed = groups.map((group) => {
    const directoriesText = group.directories.map((directory) => directoryLabel(directory.path)).join(", ");
    return `  ${group.index}. depth ${group.depth}: ${directoriesText} (${tokensText(group.tokens)} tokens)`;
  });
  return ["Groups:", ...listed];
}

/** The root "" as ".", every other directory as its path. */
function directoryLabel(directoryPath: string): string {
  return directoryPath === "" ? "." : directoryPath;
}

function tokensText(tokens: number): string {
  return tokens.toLocaleString("en-US");
}

function skippedLines({ skipped, tooLarge }: Pick<RunSummary, "skipped" | "tooLarge">): string[] {
  const oversized = tooLarge.map((file) => `${file.path} (${file.tokens.toLocaleString("en-US")} tokens)`);
  return [...pathListLines("Skipped by Repomix", skipped), ...pathListLines("Too large for a scout", oversized)];
}

function fileCountsText(counts: FileCounts): string {
  const stateCountsText = FILE_STATES.map((state) => `${state} ${counts.states[state]}`).join(", ");
  return `${stateCountsText}; with a note ${counts.withNote}, without ${counts.withoutNote}`;
}

function outcomeLines(passName: PassName, outcome: PassOutcome): string[] {
  const label = passName === "notes" ? (path: string) => path : directoryLabel;
  return [
    `Group ${outcome.group.index}: ${outcome.written.length} ${passName} written, ${outcome.missed.length} missed`,
    ...outcome.missed.map((path) => `  missed: ${label(path)}`),
    ...scoutFailureLines(outcome.scoutRuns),
  ];
}

function startedScoutCount(scoutRuns: readonly ScoutRun[]): number {
  return scoutRuns.filter((run) => run.scoutId !== null).length;
}

function scoutFailureLines(scoutRuns: readonly ScoutRun[]): string[] {
  return scoutRuns.flatMap((run) => (run.failure === null ? [] : [`  scout failure: ${run.failure}`]));
}

function costLines(scoutRuns: readonly ScoutRun[]): string[] {
  const costs = scoutRuns.flatMap((run) => (run.costDollars === null ? [] : [run.costDollars]));
  if (costs.length === 0) return [];
  const totalDollars = costs.reduce((sum, cost) => sum + cost, 0);
  return [`Scout cost: $${totalDollars.toFixed(2)}`];
}
