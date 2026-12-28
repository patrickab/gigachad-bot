/** Formats what `repo-map populate` prints: the listing of a dry run and the report of a run. */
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
import type { ExploringPass } from "../explore/types.ts";
import type { FileState, RenderResult } from "../index.ts";
import { ROOT_DIRECTORY } from "../paths.ts";
import {
  costLines,
  effortLines,
  findingCountLine,
  onOneLine,
  pathListLines,
  plannedGroupLines,
  scoutFailureLines,
  startedScoutCount,
} from "../scouting/report-lines.ts";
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

/** Outcomes in run order. */
export interface PassSummary<Outcome> {
  outcomes: readonly Outcome[];
  wallTimeSeconds: number;
}

export interface CheckSummary extends CheckOutcome {
  wallTimeSeconds: number;
}

export interface ExploringSummary {
  pass: ExploringPass;
  outcome: unknown;
  wallTimeSeconds: number;
}

export interface ExploringPlan {
  pass: ExploringPass;
  plan: unknown;
}

/** A pass that did not run is null. */
export interface RunSummary {
  notes: PassSummary<GroupOutcome> | null;
  noteCheck: CheckSummary | null;
  overviews: PassSummary<OverviewGroupOutcome> | null;
  overviewCheck: CheckSummary | null;
  /** In run order, only those that ran. */
  exploringPasses: readonly ExploringSummary[];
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

/** A pass that would not run is null. */
export interface DryRunSummary {
  notesGroups: readonly Group[] | null;
  noteCheck: CheckPlan | null;
  overviewGroups: readonly OverviewGroup[] | null;
  overviewCheck: CheckPlan | null;
  /** In run order, only those that would run. */
  exploringPlans: readonly ExploringPlan[];
  skipped: readonly string[];
  tooLarge: readonly SizedFile[];
}

interface PassOutcome {
  group: { index: number };
  written: readonly string[];
  missed: readonly string[];
  scoutRuns: readonly ScoutRun[];
}

const FILE_STATES: readonly FileState[] = ["unexplored", "stale", "check", "current"];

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
  lines.push(...summary.exploringPlans.flatMap(({ pass, plan }) => pass.planLines(plan)));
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
    lines.push(...passLines("overviews", summary.overviews));
  }
  if (summary.overviewCheck !== null) lines.push(...checkLines("overviews", summary.overviewCheck, isExploring));
  lines.push(
    ...summary.exploringPasses.flatMap(({ pass, outcome, wallTimeSeconds }) => pass.outcomeLines(outcome, wallTimeSeconds)),
    `Files before: ${fileCountsText(summary.countsBefore)}`,
    `Files after: ${fileCountsText(summary.countsAfter)}`,
    `Wall time: ${summary.wallTimeSeconds.toFixed(1)} s`,
    ...renderLines(summary.render),
  );
  if (summary.keptWorkDirectory !== null) lines.push(`Work directory kept: ${summary.keptWorkDirectory}`);
  const report = lines.join("\n") + "\n";
  return summary.explorationReport === null ? report : `${report}\n${summary.explorationReport}`;
}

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

/** The render's output directory, then each file it wrote and each it removed, relative to that directory. */
function renderLines(render: RenderResult): string[] {
  return [
    `Render: ${render.outDir}`,
    ...pathListLines("Rendered files written", render.written),
    ...pathListLines("Rendered files removed", render.removed),
  ];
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
  return directoryPath === ROOT_DIRECTORY ? "." : directoryPath;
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
