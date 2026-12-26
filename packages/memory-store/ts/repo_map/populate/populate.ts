/**
 * The run of `repo-map populate` on one repository: checks the preflight, runs the notes pass (measure -> split -> fan
 * out), the check of the notes, the overviews pass (./overview-pass.ts), the check of the overviews, in an exploring run the
 * exploring passes, then the render and the report.
 *
 * - Consumes ../scouting/measure.ts, ../scouting/split.ts, ./fan-out.ts, ./overview-pass.ts, ./report.ts, the check pass
 *   (../checks/check-pass.ts), the list of exploring passes and the run's exploration (../explore/), `renderReport` of
 *   `memory-store/exploration` and repo-map's `readRepository`, `renderMap` and `headCommit`
 * - Provides `populate`, `PreflightError` and the default group sizes, used by ../cli/populate.ts, which resolves the
 *   repository argument
 * - `scope` limits every pass to the given paths, the overviews of their ancestors are left alone; `pages` limits the check
 *   to exactly these pages
 * - With `explorationName` the checks record findings too, and the exploring passes run; the exploration is started before the
 *   first pass, never by a dry run
 * - `only` runs one pass, the check being one of both kinds of page; `--rewrite` reaches the two writing passes;
 *   `--dry-run` starts no scout and lists the groups of every pass that would run, those of the overviews and of the
 *   checks predicted from the map, those of the exploring passes from the map and the exploration as they are now
 * - The notes are checked before the overviews are written, because overviews are written from them
 * - A check gets no scout for a page whose writing scout of this run may still run: the page stays unchecked, so the run is
 *   incomplete and a later one checks it
 * - Invariants:
 *   - The work directory is a `mkdtemp` under the system temp directory, never inside the repository; removed when
 *     the run completes, kept and named in the report or the error otherwise
 *   - Complete means no file and no directory missed, no page left unchecked, uncheckable pages aside,
 *     and every exploring pass complete by its own word; what was written is kept either way and the render runs whenever
 *     the passes returned
 *   - The only paths written inside the repository are `.docs/module-map.md` and `.docs/map/**`, by repo-map's
 *     `renderMap`; populate writes no file there itself; `--dry-run` writes nothing there
 *   - `repomix` is required on PATH only when the notes pass or the check runs, `factory` unless the run is a dry run
 *   - Usage and preflight problems throw PreflightError before any work starts; other errors are failures underway
 */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { renderReport } from "memory-store/exploration";
import { checkNotes, checkOverviews, planCheck } from "../checks/check-pass.ts";
import type { CheckOutcome, CheckPassOptions, CheckPlan, PageKind } from "../checks/types.ts";
import { explorationPath, openRunExploration } from "../explore/findings.ts";
import { EXPLORING_PASSES } from "../explore/index.ts";
import type { ExplorePassOptions, ExplorePlanOptions, ExploringPass } from "../explore/types.ts";
import {
  headCommit,
  readRepository,
  renderMap,
  resolveStore,
  type DirectoryView,
  type FileView,
  type ResolvedStore,
} from "../index.ts";
import { isInScope, measureTokens } from "../scouting/measure.ts";
import { splitIntoGroups } from "../scouting/split.ts";
import type { Group, ScoutRun, SizedFile } from "../scouting/types.ts";
import { populateGroups, populationCandidates } from "./fan-out.ts";
import { predictOverviewGroups, writeOverviews, type OverviewGroupOutcome } from "./overview-pass.ts";
import {
  dryRunListing,
  runReport,
  type CheckSummary,
  type ExploringPlan,
  type ExploringSummary,
  type FileCounts,
  type PassSummary,
} from "./report.ts";
import type { GroupOutcome, PassName } from "./types.ts";

const WORK_DIRECTORY_PREFIX = "repo-map-populate-";
const MILLISECONDS_PER_SECOND = 1000;

export const DEFAULT_TARGET_TOKENS = 40_000;
export const DEFAULT_OVERVIEW_TARGET_TOKENS = 25_000;

export interface PopulateOptions {
  /** Tokens per group of notes, written or checked. */
  targetTokens: number;
  /** Estimated tokens of view text per group of overviews, written or checked. */
  overviewTargetTokens: number;
  /** Every file and every directory of the map is a candidate and is written anew. */
  isRewrite: boolean;
  isDryRun: boolean;
  /** Repository-relative files or directories the run is limited to, every pass; empty for the whole repository. */
  scope: readonly string[];
  /** Exactly the pages to check, "" the root overview, instead of those in `scope`; empty unless `only` is the check. */
  pages: readonly string[];
  /** The one pass to run; null runs all. */
  only: PassName | null;
  /** The exploration to start or continue; null for a run that records no findings and has no exploring pass. */
  explorationName: string | null;
}

/** report: the text for stdout; isComplete: nothing a scout was asked for is left over (always true for a dry run). */
export interface PopulateResult {
  report: string;
  isComplete: boolean;
}

/** A usage or preflight problem, found before any work started. */
export class PreflightError extends Error {}

/** The exploration a run works in; path: its memory_store path, which may not be started yet. */
interface RunExploration {
  name: string;
  path: string;
  store: ResolvedStore;
}

/** What one run works with; factoryCommand is null for a dry run, exploration for a run without one. */
interface RunContext {
  repositoryDir: string;
  options: PopulateOptions;
  factoryCommand: string | null;
  exploration: RunExploration | null;
  workDirectory: string;
  startedAt: number;
}

/** The notes pass's plan: its groups, the candidates Repomix skipped and those too large for a scout. */
interface NotesPlan {
  groups: Group[];
  skipped: string[];
  tooLarge: SizedFile[];
}

/** Populate the map of the repository whose worktree has the top level `repositoryDir` (absolute). */
export async function populate(repositoryDir: string, options: PopulateOptions): Promise<PopulateResult> {
  const startedAt = performance.now();
  await refuseWithoutCommit(repositoryDir);
  const factoryCommand = preflight(options);
  const exploration = options.explorationName === null ? null : await locateExploration(repositoryDir, options.explorationName);
  const workDirectory = await mkdtemp(join(tmpdir(), WORK_DIRECTORY_PREFIX));
  try {
    const result = await run({ repositoryDir, options, factoryCommand, exploration, workDirectory, startedAt });
    if (result.isComplete) await rm(workDirectory, { recursive: true, force: true });
    return result;
  } catch (error) {
    if (error instanceof PreflightError) {
      await rm(workDirectory, { recursive: true, force: true });
      throw error;
    }
    throw new Error(`${(error as Error).message} (work directory kept: ${workDirectory})`, { cause: error });
  }
}

async function refuseWithoutCommit(repositoryDir: string): Promise<void> {
  try {
    await headCommit(repositoryDir);
  } catch (error) {
    throw new PreflightError(`${repositoryDir} is no git repository with a commit: ${(error as Error).message}`);
  }
}

async function locateExploration(repositoryDir: string, name: string): Promise<RunExploration> {
  const store = await resolveStore(repositoryDir);
  try {
    return { name, path: explorationPath(store, name), store };
  } catch (error) {
    throw new PreflightError(`--explore: ${(error as Error).message}`);
  }
}

function runsPass(options: PopulateOptions, passName: PassName): boolean {
  return options.only === null || options.only === passName;
}

/** In run order; for a run with an exploration only. */
function exploringPassesOf(options: PopulateOptions): ExploringPass[] {
  return EXPLORING_PASSES.filter((pass) => runsPass(options, pass.name));
}

/** The factory command resolved on PATH, null for a dry run, which needs none. */
function preflight(options: PopulateOptions): string | null {
  // Without PATH given, Bun.which searches the PATH the process started with
  const searchPath = { PATH: process.env.PATH };
  const needsRepomix = runsPass(options, "notes") || runsPass(options, "check");
  if (needsRepomix && Bun.which("repomix", searchPath) === null) throw new PreflightError("repomix is not on PATH");
  if (options.isDryRun) return null;
  const factoryCommand = Bun.which("factory", searchPath);
  if (factoryCommand === null) throw new PreflightError("factory is not on PATH");
  return factoryCommand;
}

async function run(context: RunContext): Promise<PopulateResult> {
  const { repositoryDir, options, factoryCommand, exploration, workDirectory } = context;
  const { files: filesBefore, directories } = await readRepository(repositoryDir);
  refuseUnknownPaths(options, filesBefore, directories);
  const notesPlan = runsPass(options, "notes") ? await planNotes(context, filesBefore) : null;
  if (factoryCommand === null) return dryRun(context, notesPlan);
  if (exploration !== null) await openRunExploration(exploration.store, exploration.name);

  const notes =
    notesPlan === null ? null : await timedPass(() => runNotesPass(context, factoryCommand, filesBefore, notesPlan.groups));
  const heldFiles = heldPaths(notes?.outcomes ?? [], (group) => group.files);
  const noteCheck = runsPass(options, "check")
    ? await timedCheck(() => checkNotes({ ...checkOptions("note", context, factoryCommand), heldPaths: heldFiles }))
    : null;
  const overviews = runsPass(options, "overviews") ? await timedPass(() => runOverviewsPass(context, factoryCommand)) : null;
  const heldDirectories = heldPaths(overviews?.outcomes ?? [], (group) => group.directories);
  const overviewCheck = runsPass(options, "check")
    ? await timedCheck(() => checkOverviews({ ...checkOptions("overview", context, factoryCommand), heldPaths: heldDirectories }))
    : null;
  const exploringPasses = await runExploringPasses(context, factoryCommand);
  const render = await renderMap(repositoryDir);
  const filesAfter = (await readRepository(repositoryDir)).files;

  const outcomes = [...(notes?.outcomes ?? []), ...(overviews?.outcomes ?? [])];
  const checkGroups = [...(noteCheck?.groups ?? []), ...(overviewCheck?.groups ?? [])];
  const isEverythingWritten = outcomes.every((outcome) => outcome.missed.length === 0);
  const isEverythingChecked = checkGroups.every((group) => group.unchecked.length === 0);
  const isEverythingExplored = exploringPasses.every(({ pass, outcome }) => pass.isComplete(outcome));
  const isComplete = isEverythingWritten && isEverythingChecked && isEverythingExplored;
  const report = runReport({
    notes,
    noteCheck,
    overviews,
    overviewCheck,
    exploringPasses,
    skipped: notesPlan?.skipped ?? [],
    tooLarge: notesPlan?.tooLarge ?? [],
    countsBefore: fileCounts(filesBefore),
    countsAfter: fileCounts(filesAfter),
    wallTimeSeconds: secondsSince(context.startedAt),
    render,
    keptWorkDirectory: isComplete ? null : workDirectory,
    explorationReport: exploration && (await renderReport(exploration.path, { root: exploration.store.root })),
  });
  return { report, isComplete };
}

/** One after the other, as a later pass builds on what an earlier one found; none without an exploration. */
async function runExploringPasses(context: RunContext, factoryCommand: string): Promise<ExploringSummary[]> {
  const { repositoryDir, options, exploration, workDirectory } = context;
  if (exploration === null) return [];
  const passOptions: ExplorePassOptions = { repositoryDir, factoryCommand, workDirectory, scope: options.scope, exploration: exploration.path };
  const summaries: ExploringSummary[] = [];
  for (const pass of exploringPassesOf(options)) {
    const startedAt = performance.now();
    const outcome = await pass.run(passOptions);
    summaries.push({ pass, outcome, wallTimeSeconds: secondsSince(startedAt) });
  }
  return summaries;
}

/** The paths of every group with a scout that may still run and write them. */
function heldPaths<WrittenGroup>(
  outcomes: readonly { group: WrittenGroup; scoutRuns: readonly ScoutRun[] }[],
  pagesOf: (group: WrittenGroup) => readonly { path: string }[],
): string[] {
  const heldOutcomes = outcomes.filter(({ scoutRuns }) => scoutRuns.some((scoutRun) => scoutRun.mayStillRun));
  return heldOutcomes.flatMap(({ group }) => pagesOf(group).map((page) => page.path));
}

/** Throws for a path of the scope or a page that the map does not have. */
function refuseUnknownPaths(options: PopulateOptions, files: readonly FileView[], directories: readonly DirectoryView[]): void {
  const unknownPath = options.scope.find((path) => !files.some((file) => isInScope(file.path, [path])));
  if (unknownPath !== undefined) throw new PreflightError(`--path ${unknownPath} holds no file of the map`);
  const mapPaths = new Set([...files, ...directories].map((entry) => entry.path));
  const unknownPage = options.pages.find((page) => !mapPaths.has(page));
  if (unknownPage !== undefined) throw new PreflightError(`--page ${unknownPage} is neither a file nor a directory of the map`);
}

async function planNotes(context: RunContext, filesBefore: readonly FileView[]): Promise<NotesPlan> {
  const candidates = populationCandidates(filesBefore, context.options.isRewrite).filter((path) => isInScope(path, context.options.scope));
  const measurement = await measureTokens(context.repositoryDir, candidates, context.workDirectory);
  return { groups: splitIntoGroups(measurement.files, context.options.targetTokens), skipped: measurement.skipped, tooLarge: measurement.tooLarge };
}

async function dryRun(context: RunContext, notesPlan: NotesPlan | null): Promise<PopulateResult> {
  const { repositoryDir, options } = context;
  const overviewGroups = runsPass(options, "overviews")
    ? await predictOverviewGroups(repositoryDir, options.overviewTargetTokens, options.isRewrite, options.scope)
    : null;
  const report = dryRunListing({
    notesGroups: notesPlan?.groups ?? null,
    noteCheck: await planCheckIfRun("note", context),
    overviewGroups,
    overviewCheck: await planCheckIfRun("overview", context),
    exploringPlans: await planExploringPasses(context),
    skipped: notesPlan?.skipped ?? [],
    tooLarge: notesPlan?.tooLarge ?? [],
  });
  return { report, isComplete: true };
}

async function planExploringPasses({ repositoryDir, options, exploration }: RunContext): Promise<ExploringPlan[]> {
  if (exploration === null) return [];
  const planOptions: ExplorePlanOptions = { repositoryDir, scope: options.scope, exploration: exploration.path };
  const plans: ExploringPlan[] = [];
  for (const pass of exploringPassesOf(options)) plans.push({ pass, plan: await pass.plan(planOptions) });
  return plans;
}

function runNotesPass(
  context: RunContext,
  factoryCommand: string,
  filesBefore: readonly FileView[],
  groups: readonly Group[],
): Promise<GroupOutcome[]> {
  const replacedNoteVersions = context.options.isRewrite ? noteVersions(filesBefore) : new Map<string, string>();
  const { repositoryDir, workDirectory } = context;
  return populateGroups({ repositoryDir, groups, workDirectory, factoryCommand, replacedNoteVersions });
}

function runOverviewsPass(context: RunContext, factoryCommand: string): Promise<OverviewGroupOutcome[]> {
  const { repositoryDir, workDirectory, options } = context;
  const { overviewTargetTokens: targetTokens, isRewrite, scope } = options;
  return writeOverviews({ repositoryDir, targetTokens, isRewrite, scope, workDirectory, factoryCommand });
}

/** null when the run has no check. */
async function planCheckIfRun(kind: PageKind, context: RunContext): Promise<CheckPlan | null> {
  return runsPass(context.options, "check") ? planCheck(kind, checkPlanOptions(kind, context)) : null;
}

function checkOptions(kind: PageKind, context: RunContext, factoryCommand: string): CheckPassOptions {
  return { ...checkPlanOptions(kind, context), factoryCommand };
}

function checkPlanOptions(kind: PageKind, context: RunContext): Omit<CheckPassOptions, "factoryCommand"> {
  const { repositoryDir, workDirectory, options, exploration } = context;
  const targetTokens = kind === "note" ? options.targetTokens : options.overviewTargetTokens;
  return { repositoryDir, workDirectory, targetTokens, scope: options.scope, pages: options.pages, exploration: exploration?.path ?? null };
}

async function timedCheck(runCheck: () => Promise<CheckOutcome>): Promise<CheckSummary> {
  const startedAt = performance.now();
  const outcome = await runCheck();
  return { ...outcome, wallTimeSeconds: secondsSince(startedAt) };
}

async function timedPass<Outcome>(runPass: () => Promise<Outcome[]>): Promise<PassSummary<Outcome>> {
  const startedAt = performance.now();
  const outcomes = await runPass();
  return { outcomes, wallTimeSeconds: secondsSince(startedAt) };
}

function secondsSince(startedAt: number): number {
  return (performance.now() - startedAt) / MILLISECONDS_PER_SECOND;
}

/** path -> note version of every file with a note. */
function noteVersions(files: readonly FileView[]): Map<string, string> {
  const versions = new Map<string, string>();
  for (const file of files) {
    if (file.note !== null) versions.set(file.path, file.note.version);
  }
  return versions;
}

function fileCounts(files: readonly FileView[]): FileCounts {
  const counts: FileCounts = { states: { unexplored: 0, stale: 0, check: 0, current: 0 }, withNote: 0, withoutNote: 0 };
  for (const file of files) {
    counts.states[file.status.state] += 1;
    if (file.note === null) counts.withoutNote += 1;
    else counts.withNote += 1;
  }
  return counts;
}
