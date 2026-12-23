/**
 * Formats what `repo-map populate` prints on stdout: the dry-run listing and the report of a run (pure).
 *
 * - Consumes the shapes of ./types.ts (notes groups from split, outcomes from fan-out), the overviews pass's groups
 *   and outcomes (./overview-views.ts, ./overview-pass.ts) and repo-map's FileState and RenderResult
 * - Provides `dryRunListing` and `runReport`, used by ./populate.ts
 * - A pass that did not run (`--only`) is null and has no section; each section that ran shows its groups, scouts
 *   started, written and missed per group (each missed path named), scout failures, its wall time and its cost
 * - A scout counts as started when the factory answered it with an id; a cost line appears only when at least
 *   one answer of its pass carried a cost
 * - An overviews pass that asked for directories and wrote none gets one line naming the likely cause: the
 *   factory on PATH takes no structured overview; never in any other case
 * - The before and after lines count the files per state and those with and without a note
 */
import type { FileState, RenderResult } from "../index.ts";
import type { OverviewGroupOutcome } from "./overview-pass.ts";
import type { OverviewGroup } from "./overview-views.ts";
import type { Group, GroupOutcome, PassName, ScoutRun, SizedFile } from "./types.ts";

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

/** Everything a run's report shows; a pass that did not run is null. */
export interface RunSummary {
  notes: PassSummary<GroupOutcome> | null;
  overviews: PassSummary<OverviewGroupOutcome> | null;
  skipped: readonly string[];
  tooLarge: readonly SizedFile[];
  countsBefore: FileCounts;
  countsAfter: FileCounts;
  wallTimeSeconds: number;
  render: RenderResult;
  /** null when the work directory was removed. */
  keptWorkDirectory: string | null;
}

/** The groups a dry run would start per pass; a pass that would not run is null. */
export interface DryRunSummary {
  notesGroups: readonly Group[] | null;
  overviewGroups: readonly OverviewGroup[] | null;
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

/** Per pass that would run its groups; the overviews groups marked as an estimate; then the files no scout gets. */
export function dryRunListing(summary: DryRunSummary): string {
  const lines = [`Dry run: nothing started, nothing written.`];
  if (summary.notesGroups !== null) {
    lines.push("Notes pass:", ...notesGroupLines(summary.notesGroups), ...skippedLines(summary));
  }
  if (summary.overviewGroups !== null) {
    lines.push("Overviews pass (estimated from the map as it is now):", ...overviewGroupLines(summary.overviewGroups));
  }
  return lines.join("\n") + "\n";
}

export function runReport(summary: RunSummary): string {
  const lines: string[] = [];
  if (summary.notes !== null) {
    lines.push("Notes pass:", ...notesGroupLines(summary.notes.outcomes.map((outcome) => outcome.group)));
    lines.push(...skippedLines(summary), ...passLines("notes", summary.notes));
  }
  if (summary.overviews !== null) {
    lines.push("Overviews pass:", ...overviewGroupLines(summary.overviews.outcomes.map((outcome) => outcome.group)));
    lines.push(...passLines("overviews", summary.overviews), ...overviewCauseLines(summary.overviews.outcomes));
  }
  lines.push(
    `Files before: ${fileCountsText(summary.countsBefore)}`,
    `Files after: ${fileCountsText(summary.countsAfter)}`,
    `Wall time: ${summary.wallTimeSeconds.toFixed(1)} s`,
    ...renderLines(summary.render),
  );
  if (summary.keptWorkDirectory !== null) lines.push(`Work directory kept: ${summary.keptWorkDirectory}`);
  return lines.join("\n") + "\n";
}

/** Per group its written and missed items, then the pass's scouts started, wall time and cost. */
function passLines(passName: PassName, pass: PassSummary<PassOutcome>): string[] {
  const scoutRuns = pass.outcomes.flatMap((outcome) => outcome.scoutRuns);
  return [
    ...pass.outcomes.flatMap((outcome) => outcomeLines(passName, outcome)),
    `Scouts started: ${scoutRuns.filter((run) => run.scoutId !== null).length}`,
    `Wall time of the ${passName} pass: ${pass.wallTimeSeconds.toFixed(1)} s`,
    ...costLines(scoutRuns),
  ];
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
  const failures = outcome.scoutRuns.flatMap((run) => (run.failure === null ? [] : [run.failure]));
  const label = passName === "notes" ? (path: string) => path : directoryLabel;
  return [
    `Group ${outcome.group.index}: ${outcome.written.length} ${passName} written, ${outcome.missed.length} missed`,
    ...outcome.missed.map((path) => `  missed: ${label(path)}`),
    ...failures.map((failure) => `  scout failure: ${failure}`),
  ];
}

function costLines(scoutRuns: readonly ScoutRun[]): string[] {
  const costs = scoutRuns.flatMap((run) => (run.costDollars === null ? [] : [run.costDollars]));
  if (costs.length === 0) return [];
  const totalDollars = costs.reduce((sum, cost) => sum + cost, 0);
  return [`Scout cost: $${totalDollars.toFixed(2)}`];
}
