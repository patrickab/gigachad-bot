/**
 * The overviews pass: writes directory overviews through scouts, depth by depth from the deepest directory up to the root.
 *
 * - Consumes ../scouting/directory-views.ts (view texts, sizes, groups), `runScoutJobs` of ../scouting/scout-rounds.ts
 *   (factory calls, check, one retry), `writeParts` of ../scouting/pack.ts and repo-map's `readDirectories` (overview state)
 * - Provides `writeOverviews` (the pass) and `predictOverviewGroups` (its estimate for --dry-run), used by populate
 * - Invariants:
 *   - A depth starts only after every scout of the depth below ended or ran over the engine's time limit; its candidates and view texts are read then,
 *     so a parent made stale by a child written below is a candidate and its view shows the child's new overview
 *   - A scout may write exactly its group's directories (`writes`, the root sent as ".")
 *   - A group's parts go to `<workDirectory>/overviews-<group index>`, its retry's to `-retry`, read anew there
 *   - Under rewrite a directory counts as written only when its overview has another version than before the pass
 */
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { readDirectories } from "../index.ts";
import type { DirectoryView } from "../index.ts";
import {
  depthOf,
  estimatedTokens,
  groupDirectories,
  parentOf,
  readDirectoryViewTexts,
  type SizedDirectory,
} from "../scouting/directory-views.ts";
import { isInScope } from "../scouting/measure.ts";
import { writeParts } from "../scouting/pack.ts";
import { runScoutJobs, type ScoutPass } from "../scouting/scout-rounds.ts";
import type { ScoutRun } from "../scouting/types.ts";

const ROOT_DIRECTORY = "";
const ROOT_WRITES_ENTRY = ".";

export interface OverviewPassOptions {
  repositoryDir: string;
  targetTokens: number;
  isRewrite: boolean;
  /** Paths the pass is limited to; empty for every directory. */
  scope: readonly string[];
  workDirectory: string;
  factoryCommand: string;
}

/** One scout's directories: all of one depth, sorted by path. index: 1-based over the whole pass in run order. */
export interface OverviewGroup {
  index: number;
  depth: number;
  directories: SizedDirectory[];
  tokens: number;
}

/** written: the group's directories with a structured, current overview after the pass (under isRewrite: also a new version); missed: the others. */
export interface OverviewGroupOutcome {
  group: OverviewGroup;
  written: string[];
  missed: string[];
  scoutRuns: ScoutRun[];
}

/** Whether the directory has no overview, a free-prose one (no summary), or a stale one. */
export function needsOverview(directory: DirectoryView): boolean {
  const { overview } = directory;
  if (overview === null) return true;
  const isFreeProse = overview.parts.summary === null;
  const isStale = overview.stale.length > 0;
  return isFreeProse || isStale;
}

function ancestorsOf(directoryPath: string): string[] {
  const ancestors: string[] = [];
  for (let current = directoryPath; current !== ROOT_DIRECTORY; ) {
    current = parentOf(current);
    ancestors.push(current);
  }
  return ancestors;
}

/**
 * Pure: the directories a run will ask for, predicted from one snapshot, sorted by path.
 * Every directory that needs an overview and every ancestor of one (a written child makes its parent stale);
 * with isRewrite every directory.
 */
export function predictedOverviewCandidates(directories: readonly DirectoryView[], isRewrite: boolean): string[] {
  const directoryPaths = new Set(directories.map((directory) => directory.path));
  const candidates = new Set<string>();
  for (const directory of directories) {
    if (!isRewrite && !needsOverview(directory)) continue;
    candidates.add(directory.path);
    for (const ancestor of ancestorsOf(directory.path)) {
      if (directoryPaths.has(ancestor)) candidates.add(ancestor);
    }
  }
  return [...candidates].sort();
}

/** Runs the pass, deepest depth first; outcomes in run order. */
export async function writeOverviews(options: OverviewPassOptions): Promise<OverviewGroupOutcome[]> {
  const { repositoryDir, targetTokens, isRewrite, scope } = options;
  const { directories } = await readDirectories(repositoryDir);
  const versionsBeforePass = overviewVersions(directories);
  const overviewsPass = createOverviewsPass(options, versionsBeforePass);

  const outcomes: OverviewGroupOutcome[] = [];
  for (const depth of depthsDeepestFirst(directories)) {
    const candidates = await candidatesAtDepth(repositoryDir, depth, isRewrite, scope);
    if (candidates.length === 0) continue;
    const viewTexts = await readDirectoryViewTexts(repositoryDir, candidates);
    const groups = groupsOfDepth(depth, candidates, viewTexts, targetTokens, outcomes.length + 1);
    const jobs = groups.map((group) => ({
      paths: group.directories.map((directory) => directory.path),
      deliveryDirectory: join(options.workDirectory, `overviews-${group.index}`),
    }));
    const jobOutcomes = await runScoutJobs(overviewsPass, jobs);
    outcomes.push(...groups.map((group, groupIndex) => ({ group, ...jobOutcomes[groupIndex] })));
  }
  return outcomes;
}

/** The groups a run would start, estimated from the map as it is now (for --dry-run); deepest depth first. */
export async function predictOverviewGroups(
  repositoryDir: string,
  targetTokens: number,
  isRewrite: boolean,
  scope: readonly string[],
): Promise<OverviewGroup[]> {
  const { directories } = await readDirectories(repositoryDir);
  const candidates = predictedOverviewCandidates(directories, isRewrite).filter((path) => isInScope(path, scope));
  const viewTexts = await readDirectoryViewTexts(repositoryDir, candidates);

  const groups: OverviewGroup[] = [];
  for (const depth of depthsDeepestFirst(directories)) {
    const candidatesOfDepth = candidates.filter((path) => depthOf(path) === depth);
    groups.push(...groupsOfDepth(depth, candidatesOfDepth, viewTexts, targetTokens, groups.length + 1));
  }
  return groups;
}

/** The whole text a scout gets. */
function overviewConcern(directories: readonly string[], partPaths: readonly string[], isRewrite: boolean): string {
  const rewriteRules = isRewrite ? ["- Every overview is written anew from its view, never confirmed, even a current one"] : [];
  return [
    `Write one structured repo-map directory overview for each of these ${directories.length} directories:`,
    ...directories.map((directory) => `- ${directoryLabel(directory)}`),
    "",
    "Their views are in these part files; read each whole, in this order (each fits one Read call):",
    ...partPaths.map((partPath) => `- ${partPath}`),
    "",
    "- Read these parts and no source file",
    "- Write each overview with `map_write`: a summary, a description only where it adds to the summary, and boundaries and whereToChange rows where they apply",
    "- Pass as `base` the overview version the directory's view shows; none when it shows no overview",
    "- An overview shown without a summary line is free prose written under earlier rules: write it anew, structured, never confirm it",
    ...rewriteRules,
    "- Follow the writer rules your tool carries",
    "",
  ].join("\n");
}

/** The root named unmistakably; every other directory as its path. */
function directoryLabel(directory: string): string {
  return directory === ROOT_DIRECTORY ? `${ROOT_WRITES_ENTRY} (the repository root)` : directory;
}

function createOverviewsPass(options: OverviewPassOptions, versionsBeforePass: ReadonlyMap<string, string>): ScoutPass {
  const { repositoryDir, factoryCommand, isRewrite } = options;
  return {
    repositoryDir,
    factoryCommand,
    prepare: async (paths, deliveryDirectory) => {
      const partPaths = await writeViewParts(repositoryDir, paths, deliveryDirectory);
      const writes = paths.map((path) => (path === ROOT_DIRECTORY ? ROOT_WRITES_ENTRY : path));
      return { concern: overviewConcern(paths, partPaths, isRewrite), writes };
    },
    missedOf: (paths) => missedDirectories(repositoryDir, paths, isRewrite ? versionsBeforePass : new Map()),
  };
}

/** Writes the view texts of `directories`, joined in path order, as part files into `deliveryDirectory` (created); their paths in reading order. */
async function writeViewParts(repositoryDir: string, directories: readonly string[], deliveryDirectory: string): Promise<string[]> {
  const viewTexts = await readDirectoryViewTexts(repositoryDir, directories);
  const sortedDirectories = [...directories].sort();
  const joinedViews = sortedDirectories.map((directory) => viewTextOf(viewTexts, directory)).join("\n");
  await mkdir(deliveryDirectory, { recursive: true });
  return writeParts(deliveryDirectory, "part", joinedViews);
}

/**
 * Those of `paths` that still need an overview, are no directory of the map, or still have the version that had
 * to be replaced; in the given order.
 */
async function missedDirectories(
  repositoryDir: string,
  paths: readonly string[],
  replacedOverviewVersions: ReadonlyMap<string, string>,
): Promise<string[]> {
  const { directories } = await readDirectories(repositoryDir);
  const directoryByPath = new Map(directories.map((directory) => [directory.path, directory]));
  return paths.filter((path) => {
    const directory = directoryByPath.get(path);
    if (directory === undefined || needsOverview(directory)) return true;
    const isVersionKept = directory.overview?.version === replacedOverviewVersions.get(path);
    return isVersionKept;
  });
}

/** The directories of `depth` a run asks for now, sorted by path. */
async function candidatesAtDepth(
  repositoryDir: string,
  depth: number,
  isRewrite: boolean,
  scope: readonly string[],
): Promise<string[]> {
  const { directories } = await readDirectories(repositoryDir);
  return directories
    .filter((directory) => depthOf(directory.path) === depth)
    .filter((directory) => isRewrite || needsOverview(directory))
    .filter((directory) => isInScope(directory.path, scope))
    .map((directory) => directory.path)
    .sort();
}

function viewTextOf(viewTexts: ReadonlyMap<string, string>, path: string): string {
  const viewText = viewTexts.get(path);
  if (viewText === undefined) throw new Error(`no view text read for ${path}`);
  return viewText;
}

/** The groups of one depth's candidates, sized by their view texts; indices from `firstIndex` on. */
function groupsOfDepth(
  depth: number,
  candidates: readonly string[],
  viewTexts: ReadonlyMap<string, string>,
  targetTokens: number,
  firstIndex: number,
): OverviewGroup[] {
  const sizedDirectories = candidates.map((path) => ({ path, tokens: estimatedTokens(viewTextOf(viewTexts, path)) }));
  return groupDirectories(sizedDirectories, targetTokens).map((directories, groupOffset) => ({
    index: firstIndex + groupOffset,
    depth,
    directories,
    tokens: directories.reduce((sum, directory) => sum + directory.tokens, 0),
  }));
}

/** Every depth from the deepest directory's down to 0. */
function depthsDeepestFirst(directories: readonly DirectoryView[]): number[] {
  if (directories.length === 0) return [];
  const deepestDepth = Math.max(...directories.map((directory) => depthOf(directory.path)));
  return Array.from({ length: deepestDepth + 1 }, (_, offset) => deepestDepth - offset);
}

/** Directory path -> its overview's version, for the directories that have one. */
function overviewVersions(directories: readonly DirectoryView[]): Map<string, string> {
  return new Map(directories.flatMap((directory) => (directory.overview === null ? [] : [[directory.path, directory.overview.version]])));
}
