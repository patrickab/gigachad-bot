/**
 * The map parts of a launch context, from the `repo-map` package's index and views, with the directories whose views
 * they deliver for the map-use log (`deliveredUses`, `map-use.ts`; the index counts as no delivery):
 * - `goalMap` (orchestrator, architect, planner): the index of directories only, and the `full` views of the
 *   directories a goal names
 * - `goalNamesMapDirectory`: whether a goal names any, by the same rule; the orchestrator's model tier depends on it
 * - `taskMap` (coder, documenter, reviewer, scout): the index of directories only, the `description` views of the task's
 *   directories, and the repository owner's writer instructions for file notes (only the scout's context takes them);
 *   an overview a scout may write is shown whole, with the version a write names
 * - A map or instructions that cannot be read never fail a launch: the part names the error
 * - `agentMapView` (`map.agentView`): every part a role's launch may hold, rendered as above, with token estimates
 * - Each reads the map once and projects index and views from that read: `readDirectories`, which opens no note log, or
 *   the whole `readRepository` where `full` views are shown
 * - Used by the launches of those roles (`wave/`, `plan/`, `task/`, `workspace/`, scouts) and `actions/actions-map.ts`
 */
import { statSync } from "node:fs";
import { join, posix } from "node:path";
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
import { CHARS_PER_TOKEN } from "./agent-contexts.ts";
import type { AgentRole } from "./agent-roles.ts";
import type { ContextInput } from "./context-launcher.ts";
import { directoryOverviewState, type MapUse, type OverviewState } from "./map-use.ts";
import { errorText } from "../base/util.ts";

export type DeliveredOverview = { directory: string; overview: OverviewState };
/** The map parts of a launch context and the overviews they hold. */
export type MapContext = { inputs: Partial<Record<ContextInput, string>>; delivered: DeliveredOverview[] };

const ROOT_DIRECTORY: DirectoryPath = "";

/** The `delivered` lines of a launch context's map, for `recordMapUse`. */
export function deliveredUses(delivered: readonly DeliveredOverview[], role: AgentRole, session: string): MapUse[] {
  return delivered.map((overview) => ({ kind: "delivered", role, session, ...overview }));
}

type MapReadOptions = StoreOptions & { commit: string };

/** The store of `dir` and the commit its map is read at: `commit`, else HEAD. */
async function mapReadOptions(dir: string, commit: string | undefined): Promise<MapReadOptions> {
  return { store: await repoStoreName(dir), commit: commit ?? (await headCommit(dir)) };
}

const parentOf = (path: string): DirectoryPath => (path.includes("/") ? posix.dirname(path) : ROOT_DIRECTORY);

const directoryPathsOf = (read: Pick<DirectoriesRead, "directories">): DirectoryPath[] => read.directories.map((directory) => directory.path);

/** The `description` views of `directories`, each a directory of `read`. */
function descriptionViewsOf(read: DirectoriesRead, directories: readonly DirectoryPath[]): DirectoryMapView[] {
  return directories.map((directory) => directoryMapViewOf(read, directory, "description") as DirectoryMapView);
}

/** The `full` views of `directories`, each a directory of `snapshot`. */
function fullViewsOf(snapshot: RepositorySnapshot, directories: readonly DirectoryPath[]): DirectoryMapView[] {
  return directories.map((directory) => directoryMapViewOf(snapshot, directory, "full") as DirectoryMapView);
}

/** The index and the views rendered, with the overviews the views deliver. */
function mapContext(index: RepositoryIndex, views: DirectoryMapView[], mapViews = renderMapViews(views)): MapContext {
  const mapIndex = renderRepositoryIndex(index);
  if (views.length === 0) return { inputs: { mapIndex }, delivered: [] };
  const delivered = views.map((view) => ({ directory: view.path, overview: directoryOverviewState(view.state) }));
  return { inputs: { mapIndex, mapViews }, delivered };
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
    const nearestMapDirectory = (path: string): DirectoryPath => {
      const trimmed = path.replace(/^\.\//, "").replace(/\/+$/, "");
      const isDirectory = path.endsWith("/") || statSync(join(dir, trimmed), { throwIfNoEntry: false })?.isDirectory() === true;
      let directory = isDirectory ? trimmed : parentOf(trimmed);
      while (directory !== ROOT_DIRECTORY && !mapDirectories.has(directory)) directory = parentOf(directory);
      return directory;
    };
    const taskDirectories = paths.length === 0 ? [ROOT_DIRECTORY] : [...new Set(paths.map(nearestMapDirectory))];
    const views = descriptionViewsOf(read, taskDirectories);
    return mapContext(repositoryIndexOf(read, { files: false }), views, renderTaskViews(read, views, writableDirectories));
  } catch (error) {
    return unreadableMap(error);
  }
}

function mapViewPart(name: string, path: DirectoryPath, kind: MapPartKind, text: string): MapViewPart {
  return { name, path, kind, chars: text.length, tokens: Math.ceil(text.length / CHARS_PER_TOKEN), text };
}

const tokensOf = (parts: readonly MapViewPart[]): number => parts.reduce((sum, part) => sum + part.tokens, 0);

/**
 * What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of
 * directories) and one part per directory a goal or task may name
 * (`on-demand`: its view at the role's detail), each rendered exactly as `goalMap` and `taskMap` render it.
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
      views = fullViewsOf(snapshot, directoryPathsOf(snapshot));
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

/** The map of a goal: the index of directories and the `full` views of the directories the goal names (`goalDirectories`). */
export async function goalMap(dir: string, goal: string, commit?: string): Promise<MapContext> {
  try {
    const snapshot = await readRepository(dir, await mapReadOptions(dir, commit));
    return mapContext(repositoryIndexOf(snapshot, { files: false }), fullViewsOf(snapshot, goalDirectories(snapshot, goal)));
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
