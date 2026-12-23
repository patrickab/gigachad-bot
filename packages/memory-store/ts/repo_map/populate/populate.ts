/**
 * The run of `repo-map populate`: resolves the repository, checks the preflight, runs the notes pass (measure -> split -> fan
 * out), then the overviews pass (./overview-pass.ts), then the render and the report.
 *
 * - Consumes ./measure.ts, ./split.ts, ./fan-out.ts, ./overview-pass.ts, ./report.ts and repo-map's
 *   `readRepository`, `renderMap`, `headCommit` and `listRepositories`
 * - Provides `populate` and `PreflightError`, used by ../cli/populate.ts
 * - `scope` limits both passes to the given paths; the overviews of their ancestors are left alone
 * - `only` runs one pass; `--rewrite` reaches both passes; `--dry-run` starts no scout and lists the groups of every
 *   pass that would run, the overviews groups predicted from the map as it is now
 * - Invariants:
 *   - The work directory is a `mkdtemp` under the system temp directory, never inside the repository; removed when
 *     the run completes, kept and named in the report or the error otherwise
 *   - Complete means no file and no directory missed; what was written is kept either way and the render runs
 *     whenever the passes returned
 *   - The only paths written inside the repository are `.docs/module-map.md` and `.docs/map/**`, by repo-map's
 *     `renderMap`; populate writes no file there itself; `--dry-run` writes nothing there
 *   - `repomix` is required on PATH only when the notes pass runs, `factory` unless the run is a dry run
 *   - Usage and preflight problems throw PreflightError before any work starts; other errors are failures underway
 */
import { mkdtemp, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { headCommit, listRepositories, readRepository, renderMap, type FileView } from "../index.ts";
import { populateGroups } from "./fan-out.ts";
import { isInScope, measureTokens, populationCandidates } from "./measure.ts";
import { predictOverviewGroups, writeOverviews, type OverviewGroupOutcome } from "./overview-pass.ts";
import { dryRunListing, runReport, type FileCounts, type PassSummary } from "./report.ts";
import { splitIntoGroups } from "./split.ts";
import type { Group, GroupOutcome, PassName, SizedFile } from "./types.ts";

const WORK_DIRECTORY_PREFIX = "repo-map-populate-";
const MILLISECONDS_PER_SECOND = 1000;

export interface PopulateOptions {
  /** A repository path, or the name of a repository repo-map knows. */
  repository: string;
  /** Tokens per notes group. */
  targetTokens: number;
  /** Estimated tokens of view text per overviews group. */
  overviewTargetTokens: number;
  /** Every file and every directory of the map is a candidate and is written anew. */
  isRewrite: boolean;
  isDryRun: boolean;
  /** Repository-relative files or directories the run is limited to, both passes; empty for the whole repository. */
  scope: readonly string[];
  /** The one pass to run; null runs both. */
  only: PassName | null;
}

/** report: the text for stdout; isComplete: no file and no directory was missed (always true for a dry run). */
export interface PopulateResult {
  report: string;
  isComplete: boolean;
}

/** A usage or preflight problem, found before any work started. */
export class PreflightError extends Error {}

/** What one run works with; factoryCommand is null for a dry run. */
interface RunContext {
  repositoryDir: string;
  options: PopulateOptions;
  factoryCommand: string | null;
  workDirectory: string;
  startedAt: number;
}

/** The notes pass's plan: its groups, the candidates Repomix skipped and those too large for a scout. */
interface NotesPlan {
  groups: Group[];
  skipped: string[];
  tooLarge: SizedFile[];
}

export async function populate(options: PopulateOptions): Promise<PopulateResult> {
  const startedAt = performance.now();
  const repositoryDir = await resolveRepository(options.repository);
  const factoryCommand = preflight(options);
  const workDirectory = await mkdtemp(join(tmpdir(), WORK_DIRECTORY_PREFIX));
  try {
    const result = await run({ repositoryDir, options, factoryCommand, workDirectory, startedAt });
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

/** The directory as given when it exists, else the checkout of the repository repo-map knows by that name. */
async function resolveRepository(repository: string): Promise<string> {
  const repositoryDir = (await isDirectory(repository)) ? resolve(repository) : await knownCheckoutDir(repository);
  try {
    await headCommit(repositoryDir);
  } catch (error) {
    throw new PreflightError(`${repositoryDir} is no git repository with a commit: ${(error as Error).message}`);
  }
  return repositoryDir;
}

async function isDirectory(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isDirectory();
  } catch {
    return false;
  }
}

async function knownCheckoutDir(name: string): Promise<string> {
  const known = (await listRepositories()).find((repository) => repository.name === name);
  if (known === undefined) throw new PreflightError(`${name} is neither a directory nor a repository repo-map knows`);
  if (!known.isAvailable) throw new PreflightError(`repository ${name} is not available at ${known.checkoutDir}`);
  return known.checkoutDir;
}

function runsPass(options: PopulateOptions, passName: PassName): boolean {
  return options.only === null || options.only === passName;
}

/** The factory command resolved on PATH, null for a dry run, which needs none. */
function preflight(options: PopulateOptions): string | null {
  if (runsPass(options, "notes") && Bun.which("repomix") === null) throw new PreflightError("repomix is not on PATH");
  if (options.isDryRun) return null;
  const factoryCommand = Bun.which("factory");
  if (factoryCommand === null) throw new PreflightError("factory is not on PATH");
  return factoryCommand;
}

async function run(context: RunContext): Promise<PopulateResult> {
  const { repositoryDir, options, factoryCommand, workDirectory } = context;
  const filesBefore = (await readRepository(repositoryDir)).files;
  const unknownPath = options.scope.find((path) => !filesBefore.some((file) => isInScope(file.path, [path])));
  if (unknownPath !== undefined) throw new PreflightError(`--path ${unknownPath} holds no file of the map`);
  const notesPlan = runsPass(options, "notes") ? await planNotes(context, filesBefore) : null;
  if (factoryCommand === null) return dryRun(context, notesPlan);

  const notes =
    notesPlan === null ? null : await timedPass(() => runNotesPass(context, factoryCommand, filesBefore, notesPlan.groups));
  const overviews = runsPass(options, "overviews") ? await timedPass(() => runOverviewsPass(context, factoryCommand)) : null;
  const render = await renderMap(repositoryDir);
  const filesAfter = (await readRepository(repositoryDir)).files;

  const outcomes = [...(notes?.outcomes ?? []), ...(overviews?.outcomes ?? [])];
  const isComplete = outcomes.every((outcome) => outcome.missed.length === 0);
  const report = runReport({
    notes,
    overviews,
    skipped: notesPlan?.skipped ?? [],
    tooLarge: notesPlan?.tooLarge ?? [],
    countsBefore: fileCounts(filesBefore),
    countsAfter: fileCounts(filesAfter),
    wallTimeSeconds: secondsSince(context.startedAt),
    render,
    keptWorkDirectory: isComplete ? null : workDirectory,
  });
  return { report, isComplete };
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
  const report = dryRunListing({ notesGroups: notesPlan?.groups ?? null, overviewGroups, skipped: notesPlan?.skipped ?? [], tooLarge: notesPlan?.tooLarge ?? [] });
  return { report, isComplete: true };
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
