/**
 * The map parts of a launch context, from the `repo-map` package's index and views, with the directories whose views
 * they deliver for the map-use log (`deliveredUses`, `map-use.ts`; the index counts as no delivery):
 * - `goalMap` (orchestrator, architect, planner): the index of directories only, and views chosen by the goal; its
 *   `full` views hold the interface lists unless the caller leaves them out, as the orchestrator does:
 *   - findings named by number with file evidence: `description` views, within a token budget, of the directories named
 *     outside the Constraints sections, then of the evidence
 *   - else `full` views of the directories named outside Constraints, `description` views of those only named there
 * - `goalNamesMapDirectory`: whether a goal names any directory, Constraints included; the orchestrator's model tier depends on it
 * - `taskMap` (coder, documenter, reviewer, scout): the index of directories only, the `description` views of the task's
 *   directories, and the repository owner's writer instructions for file notes (only the scout's context takes them);
 *   an overview a scout may write is shown whole, with the version a write names
 * - A map or instructions that cannot be read never fail a launch: the part names the error
 * - `agentMapView` (`map.agentView`): every part a role's launch may hold, rendered as above, with token estimates
 * - Each reads the map once and projects index and views from that read: `readDirectories`, which opens no note log, or
 *   the whole `readRepository` where `full` views may be shown
 * - Used by the launches of those roles (`wave/`, `plan/`, `task/`, `workspace/`, scouts) and `actions/actions-map.ts`
 */
import { statSync } from "node:fs";
import { join, posix } from "node:path";
import { readFindings, readReportedFindings, type Finding } from "memory-store/exploration";
import {
  directoryMapViewOf,
  headCommit,
  readDirectories,
  readRepository,
  readWriterInstructions,
  renderMapViews,
  renderOverview,
  renderRepositoryIndex,
  repositoryIndexOf,
  repoStoreName,
  type DirectoriesRead,
  type DirectoryMapView,
  type DirectoryPath,
  type RepositoryIndex,
  type RepositorySnapshot,
  type StoreOptions,
} from "memory-store/repo-map";
import type { MapAgentView, MapPartKind, MapViewPart, MapViewRole } from "../answers.ts";
import { estimatedTokens } from "./agent-contexts.ts";
import type { ContextInput } from "./context-launcher.ts";
import { mapTextState, type MapUse, type MapUser, type MapUseTarget } from "./map-use.ts";
import { errorText } from "../base/util.ts";

/** The map parts of a launch context and the views they hold. */
export type MapContext = { inputs: Partial<Record<ContextInput, string>>; delivered: MapUseTarget[] };

const ROOT_DIRECTORY: DirectoryPath = "";
/** The most the views of a goal with findings take together. */
const FINDING_VIEWS_MAX_TOKENS = 6000;

/** `finding-7`, or `findings` before a list of numbers on its line, such as `for this goal: 1 2 and 3`; no ranges. */
const FINDING_REFERENCE = /\bfinding-(\d+)|\bfindings?(?=[\s:])(?:[^\d\n.;]*:)?[ \t]*(\d+(?:[ \t,]+(?:and[ \t]+)?\d+)*)(?!\d|-\d)/gi;
const CONSTRAINTS_HEADING = /^#{1,6}[ \t]+Constraints[ \t]*$/im;
/** `<repository>/explorations/<name>`, also inside a longer path such as the log's file. */
const FINDING_LOG = /[\w.-]+\/explorations\/[\w.-]*[\w-]/;

/** The `delivered` lines of a launch context's map, for `recordMapUse`. */
export function deliveredUses(delivered: readonly MapUseTarget[], user: MapUser): MapUse[] {
  return delivered.map((view) => ({ kind: "delivered", ...user, ...view }));
}

type MapReadOptions = StoreOptions & { commit: string };

/** The store of `dir` and the commit its map is read at: `commit`, else HEAD. */
async function mapReadOptions(dir: string, commit: string | undefined): Promise<MapReadOptions> {
  return { store: await repoStoreName(dir), commit: commit ?? (await headCommit(dir)) };
}

const parentOf = (path: string): DirectoryPath => (path.includes("/") ? posix.dirname(path) : ROOT_DIRECTORY);

const directoryPathsOf = (read: Pick<DirectoriesRead, "directories">): DirectoryPath[] => read.directories.map((directory) => directory.path);

/** `directory`, else its nearest ancestor that is one of `mapDirectories`. */
function nearestMapDirectory(directory: DirectoryPath, mapDirectories: ReadonlySet<DirectoryPath>): DirectoryPath {
  let candidate = directory;
  while (candidate !== ROOT_DIRECTORY && !mapDirectories.has(candidate)) candidate = parentOf(candidate);
  return candidate;
}

/** The `description` views of `directories`, each a directory of `read`. */
function descriptionViewsOf(read: Pick<DirectoriesRead, "directories">, directories: readonly DirectoryPath[]): DirectoryMapView[] {
  return directories.map((directory) => directoryMapViewOf(read, directory, "description") as DirectoryMapView);
}

/** The `full` views of `directories`, each a directory of `snapshot`. */
function fullViewsOf(snapshot: RepositorySnapshot, directories: readonly DirectoryPath[]): DirectoryMapView[] {
  return directories.map((directory) => directoryMapViewOf(snapshot, directory, "full") as DirectoryMapView);
}

const withoutInterfaceLists = (views: readonly DirectoryMapView[]): DirectoryMapView[] => views.map((view) => ({ ...view, interfaces: undefined }));

/** What a launch context delivers with `view`; one shown without its interface lists counts as full. */
function deliveredView({ path, state, full }: DirectoryMapView): MapUseTarget {
  return { target: "directory", path, level: full === undefined ? "description" : "full", state: mapTextState(state) };
}

/** The index and the views rendered, with what the views deliver. */
function mapContext(index: RepositoryIndex, views: DirectoryMapView[], mapViews = renderMapViews(views)): MapContext {
  const mapIndex = renderRepositoryIndex(index);
  if (views.length === 0) return { inputs: { mapIndex }, delivered: [] };
  return { inputs: { mapIndex, mapViews }, delivered: views.map(deliveredView) };
}

/** The `views` rendered; a directory of `writableDirectories` that has an overview shows it as a refused write does. */
function renderTaskViews(read: DirectoriesRead, views: DirectoryMapView[], writableDirectories: readonly DirectoryPath[]): string {
  const rendered = views.map((view) => {
    const overview = read.directories.find((directory) => directory.path === view.path)?.overview;
    const isShownWhole = overview != null && writableDirectories.includes(view.path);
    return (isShownWhole ? renderOverview(view.path, overview) : renderMapViews([view])).trimEnd();
  });
  return `${rendered.join("\n\n")}\n`;
}

/** The map parts of a launch whose map cannot be read: the error alone, as not every role has a tool to read the map. */
function unreadableMap(error: unknown): MapContext {
  return { inputs: { mapIndex: `The map could not be read (${errorText(error)}).` }, delivered: [] };
}

/** The repository owner's writer instructions for file notes; absent without any, the error when unreadable. */
async function writerInstructionsInput(dir: string): Promise<string | undefined> {
  try {
    return (await readWriterInstructions(dir)) ?? undefined;
  } catch (error) {
    return `They could not be read (${errorText(error)}).`;
  }
}

/**
 * The map of a task's `paths` (repository-relative files or directories; none = the root): the index of directories
 * and the `description` views of the task's directories; and the writer instructions.
 * - A path's directory: itself when it ends in `/` or is a directory, else its dirname; then its nearest ancestor that
 *   is a directory of the map, so a folder the task creates counts as its existing parent
 * - `writableDirectories` (a scout's): their overviews are shown whole, with version and stale reasons
 */
export async function taskMap(dir: string, paths: readonly string[], commit?: string, writableDirectories: readonly DirectoryPath[] = []): Promise<MapContext> {
  const writerInstructions = await writerInstructionsInput(dir);
  const map = await taskDirectoriesMap(dir, paths, commit, writableDirectories);
  return { ...map, inputs: { ...map.inputs, writerInstructions } };
}

async function taskDirectoriesMap(
  dir: string,
  paths: readonly string[],
  commit: string | undefined,
  writableDirectories: readonly DirectoryPath[],
): Promise<MapContext> {
  try {
    const read = await readDirectories(dir, await mapReadOptions(dir, commit));
    const mapDirectories = new Set(directoryPathsOf(read));
    const taskDirectory = (path: string): DirectoryPath => {
      const trimmed = path.replace(/^\.\//, "").replace(/\/+$/, "");
      const isDirectory = path.endsWith("/") || statSync(join(dir, trimmed), { throwIfNoEntry: false })?.isDirectory() === true;
      return nearestMapDirectory(isDirectory ? trimmed : parentOf(trimmed), mapDirectories);
    };
    const taskDirectories = paths.length === 0 ? [ROOT_DIRECTORY] : [...new Set(paths.map(taskDirectory))];
    const views = descriptionViewsOf(read, taskDirectories);
    return mapContext(repositoryIndexOf(read, { files: false }), views, renderTaskViews(read, views, writableDirectories));
  } catch (error) {
    return unreadableMap(error);
  }
}

function mapViewPart(name: string, path: DirectoryPath, kind: MapPartKind, text: string): MapViewPart {
  return { name, path, kind, chars: text.length, tokens: estimatedTokens(text), text };
}

const tokensOf = (parts: readonly MapViewPart[]): number => parts.reduce((sum, part) => sum + part.tokens, 0);

/**
 * What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of
 * directories) and one part per directory a goal or task may name
 * (`on-demand`: its view at the role's detail), each rendered exactly as `taskMap` and, for a goal without findings,
 * `goalMap` render it.
 * - A map that cannot be read answers no parts and a `note` naming the error
 */
export async function agentMapView(dir: string, role: MapViewRole): Promise<MapAgentView> {
  const isGoalRole = role === "orchestrator";
  let index: RepositoryIndex;
  let views: DirectoryMapView[];
  try {
    const options = await mapReadOptions(dir, undefined);
    if (isGoalRole) {
      const snapshot = await readRepository(dir, options);
      index = repositoryIndexOf(snapshot, { files: false });
      views = withoutInterfaceLists(fullViewsOf(snapshot, directoryPathsOf(snapshot)));
    } else {
      const read = await readDirectories(dir, options);
      index = repositoryIndexOf(read, { files: false });
      views = descriptionViewsOf(read, directoryPathsOf(read));
    }
  } catch (error) {
    const note = `No map: it could not be read (${errorText(error)}).`;
    return { repo: dir, role, parts: [], alwaysTokens: 0, onDemandTokens: 0, totalTokens: 0, note };
  }
  const alwaysParts = [mapViewPart(isGoalRole ? "module map" : "map index", ROOT_DIRECTORY, "always", renderRepositoryIndex(index))];
  const onDemandParts = views.map((view) => mapViewPart(view.path === ROOT_DIRECTORY ? "(repository root)" : `${view.path}/`, view.path, "on-demand", renderMapViews([view])));
  const alwaysTokens = tokensOf(alwaysParts);
  const onDemandTokens = tokensOf(onDemandParts);
  return { repo: dir, role, parts: [...alwaysParts, ...onDemandParts], alwaysTokens, onDemandTokens, totalTokens: alwaysTokens + onDemandTokens };
}

/** The path-like tokens of `goal` (a run of path characters holding a `/`), cleaned of a leading `./` and trailing punctuation. */
function goalPathTokens(goal: string): string[] {
  const tokens = goal.match(/[A-Za-z0-9._/-]+/g) ?? [];
  return tokens.filter((token) => token.includes("/")).map((token) => token.replace(/^\.\//, "").replace(/[/.,:]+$/, ""));
}

/**
 * The directories of the map `read` that `goal` names (a path token that is a directory of the map, else its dirname
 * when that is one), in order of first mention, each once.
 */
function goalDirectories(read: Pick<DirectoriesRead, "directories">, goal: string): DirectoryPath[] {
  const mapDirectories = new Set(directoryPathsOf(read));
  const namedDirectory = (token: string): DirectoryPath | undefined => {
    if (mapDirectories.has(token)) return token;
    const parent = token.includes("/") ? posix.dirname(token) : undefined;
    return parent !== undefined && mapDirectories.has(parent) ? parent : undefined;
  };
  const namedDirectories = goalPathTokens(goal).flatMap((token) => namedDirectory(token) ?? []);
  return [...new Set(namedDirectories)];
}

/** `goal` without its Constraints sections, each reaching from its heading to the next one. */
function withoutConstraints(goal: string): string {
  const sections = goal.split(/^(?=#{1,6}[ \t])/m);
  return sections.filter((section) => !CONSTRAINTS_HEADING.test(section)).join("");
}

/**
 * The findings `goal` names by number, from the log it names, else from those reported in `repository`; none when that
 * log cannot be read, so a launch never fails on it.
 */
async function namedFindings(goal: string, repository: string): Promise<Finding[]> {
  const numberLists = Array.from(goal.matchAll(FINDING_REFERENCE), ([, single, list]) => single ?? list!);
  const ids = new Set(numberLists.flatMap((list) => list.match(/\d+/g)!).map((number) => `finding-${number}`));
  if (ids.size === 0) return [];
  const log = goal.match(FINDING_LOG)?.[0];
  try {
    const findings = log === undefined ? await readReportedFindings(repository) : await readFindings(log);
    return findings.filter((finding) => ids.has(finding.id));
  } catch {
    return [];
  }
}

/** The map directories of the files in the evidence of `findings`, those with the most findings first. */
function evidenceDirectories(read: Pick<DirectoriesRead, "directories">, findings: readonly Finding[]): DirectoryPath[] {
  const mapDirectories = new Set(directoryPathsOf(read));
  const findingCounts = new Map<DirectoryPath, number>();
  for (const finding of findings) {
    const directories = finding.evidence.flatMap((entry) => ("file" in entry ? nearestMapDirectory(parentOf(entry.file), mapDirectories) : []));
    for (const directory of new Set(directories)) findingCounts.set(directory, (findingCounts.get(directory) ?? 0) + 1);
  }
  return [...findingCounts.keys()].sort((left, right) => findingCounts.get(right)! - findingCounts.get(left)!);
}

/** The leading `views` whose estimated tokens together stay within `maxTokens`. */
function viewsWithinBudget(views: DirectoryMapView[], maxTokens: number): DirectoryMapView[] {
  let tokens = 0;
  const firstOverBudget = views.findIndex((view) => (tokens += estimatedTokens(renderMapViews([view]))) > maxTokens);
  return firstOverBudget === -1 ? views : views.slice(0, firstOverBudget);
}

/** The directory views a goal that names `findings` starts from (the header says which). */
function goalViews(snapshot: RepositorySnapshot, goal: string, findings: readonly Finding[]): DirectoryMapView[] {
  const namedOutsideConstraints = goalDirectories(snapshot, withoutConstraints(goal));
  const evidenced = evidenceDirectories(snapshot, findings);
  if (evidenced.length > 0) {
    const directories = [...new Set([...namedOutsideConstraints, ...evidenced])];
    return viewsWithinBudget(descriptionViewsOf(snapshot, directories), FINDING_VIEWS_MAX_TOKENS);
  }
  const namedOnlyInConstraints = goalDirectories(snapshot, goal).filter((directory) => !namedOutsideConstraints.includes(directory));
  return [...fullViewsOf(snapshot, namedOutsideConstraints), ...descriptionViewsOf(snapshot, namedOnlyInConstraints)];
}

/**
 * The map of a goal: the index of directories and the views the goal starts from (`goalViews`).
 * - `includesInterfaces: false` leaves the interface lists out of the views, for an agent that does not work on the code
 */
export async function goalMap(dir: string, goal: string, commit?: string, { includesInterfaces = true } = {}): Promise<MapContext> {
  try {
    const options = await mapReadOptions(dir, commit);
    const snapshot = await readRepository(dir, options);
    const findings = await namedFindings(goal, options.store);
    const views = goalViews(snapshot, goal, findings);
    return mapContext(repositoryIndexOf(snapshot, { files: false }), includesInterfaces ? views : withoutInterfaceLists(views));
  } catch (error) {
    return unreadableMap(error);
  }
}

/**
 * Whether `goal` names a file or directory of the map, so `goalMap` gives it views to start from; false when the map
 * cannot be read, as `goalMap` then gives none.
 */
export async function goalNamesMapDirectory(dir: string, goal: string, commit?: string): Promise<boolean> {
  try {
    const read = await readDirectories(dir, await mapReadOptions(dir, commit));
    return goalDirectories(read, goal).length > 0;
  } catch {
    return false;
  }
}
