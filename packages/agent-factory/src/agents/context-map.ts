/**
 * The map parts of a launch context, from the `repo-map` package's index and views, with the views they deliver for the
 * map-use log (`deliveredUses`, `map-use.ts`; the index and the lines for further files count as no delivery):
 * - Every function gives the index of directories; nothing named = the index alone
 * - One way to show what is named (`namedViews`): a directory as its reduced view and one line per own file without a
 *   view of its own beside it, a file as its reduced view; `full: true` of a `reads` entry gives the full view instead
 * - `taskMap` (coder, documenter, reviewer, scout): per path of `files` its directory and, when the map holds it, the
 *   file, then the `reads`; also the repository owner's writer instructions for file notes (only the scout's context takes them)
 * - `goalMap` (orchestrator): the `reads` of the goal, without any the directories its text and findings name
 * - `wholeMap` (architect): the reduced view of every directory, without lines for files
 * - `goalNamesMapDirectory`: whether a goal names any directory, Constraints included; the orchestrator's model tier depends on it
 * - `agentMapView` (`map.agentView`): every part a role's launch may hold, rendered as above, with token estimates
 * - All read the map at `commit`, else at HEAD of the folder. A path of `reads` that commit lacks is named as not existing yet
 * - A map or instructions that cannot be read never fail a launch: the part names the error
 */
import { posix } from "node:path";
import type { Reads } from "agent-definitions/contracts";
import { readFindings, readReportedFindings, type Finding } from "memory-store/exploration";
import {
  headCommit,
  readDirectories,
  readMapViews,
  readWriterInstructions,
  renderMapViews,
  renderRepositoryIndex,
  repositoryIndexOf,
  repoStoreName,
  type DirectoriesRead,
  type DirectoryPath,
  type MapViewEntry,
  type MapViewRequest,
  type StoreOptions,
} from "memory-store/repo-map";
import type { MapAgentView, MapPartKind, MapViewPart, MapViewRole } from "../answers.ts";
import { estimatedTokens } from "./agent-contexts.ts";
import type { ContextInput } from "./context-launcher.ts";
import { shownTargets, type MapUse, type MapUser, type MapUseTarget } from "./map-use.ts";
import { newPathsOf } from "./reads.ts";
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

const directoryPathsOf = (read: DirectoriesRead): DirectoryPath[] => read.directories.map((directory) => directory.path);

const reducedDirectory = (path: DirectoryPath): MapViewRequest => ({ kind: "directory", path, detail: "reduced" });

/** `directory`, else its nearest ancestor that is one of `mapDirectories`. */
function nearestMapDirectory(directory: DirectoryPath, mapDirectories: ReadonlySet<DirectoryPath>): DirectoryPath {
  let candidate = directory;
  while (candidate !== ROOT_DIRECTORY && !mapDirectories.has(candidate)) candidate = parentOf(candidate);
  return candidate;
}

/** `requests` with each path once, where it came first; full when any of them asks for that. */
function eachPathOnce(requests: readonly MapViewRequest[]): MapViewRequest[] {
  const requestOf = new Map<string, MapViewRequest>();
  for (const request of requests) {
    if (request.detail === "full" || !requestOf.has(request.path)) requestOf.set(request.path, request);
  }
  return [...requestOf.values()];
}

/** The views of `requests`, each path once; a reduced directory lists its own files that have no view here. */
async function namedViews(dir: string, requests: readonly MapViewRequest[], options: MapReadOptions): Promise<MapViewEntry[]> {
  const named = eachPathOnce(requests);
  if (named.length === 0) return [];
  const reducedDirectories = named.filter(({ kind, detail }) => kind === "directory" && detail === "reduced");
  const entries = await readMapViews(dir, [...named, ...reducedDirectories.map((request) => ({ ...request, detail: "short" as const }))], options);
  const views = entries.slice(0, named.length);
  const ownFilesOf = new Map(entries.slice(named.length).flatMap((entry) => (entry.kind === "directory" ? [[entry.path, entry.files ?? []] as const] : [])));

  const viewedFiles = new Set(views.filter(({ kind }) => kind === "file").map(({ path }) => path));
  return views.map((view) => {
    const ownFiles = ownFilesOf.get(view.path);
    if (view.kind !== "directory" || ownFiles === undefined) return view;
    return { ...view, files: ownFiles.filter(({ path }) => !viewedFiles.has(path)) };
  });
}

/** What a launch context delivers with `view`; only a full view holds `full`. */
function deliveredTargets(view: MapViewEntry): MapUseTarget[] {
  const isFull = "full" in view && view.full !== undefined;
  return shownTargets(view, isFull ? "full" : "reduced");
}

/** The index and `views` rendered, then a line per path of `newPathLines`, with what the views deliver. */
function mapContext(read: DirectoriesRead, views: MapViewEntry[], newPathLines: readonly string[] = []): MapContext {
  const mapIndex = renderRepositoryIndex(repositoryIndexOf(read, { files: false }));
  const viewTexts = views.length === 0 ? [] : [renderMapViews(views).trimEnd()];
  const newPathsTexts = newPathLines.length === 0 ? [] : [newPathLines.join("\n")];
  const sections = [...viewTexts, ...newPathsTexts];
  if (sections.length === 0) return { inputs: { mapIndex }, delivered: [] };
  return { inputs: { mapIndex, mapViews: `${sections.join("\n\n")}\n` }, delivered: views.flatMap(deliveredTargets) };
}

/** A path as `files` or `reads` name it, in the tree of a commit: `path` as the map writes it, `isNew` when the tree lacks it. */
type NamedPath = { path: string; kind: "directory" | "file"; isNew: boolean };

/** Each of `paths` as a directory when it ends in `/` or the tree of `commit` holds a directory there, else as a file. */
async function namedPathsOf(dir: string, commit: string, paths: readonly string[]): Promise<NamedPath[]> {
  const mapPathOf = (path: string): string => path.replace(/^\.\//, "").replace(/\/+$/, "");
  const lacking = new Set(await newPathsOf(dir, commit, paths.map(mapPathOf).flatMap((path) => [path, `${path}/`])));
  return paths.map((given) => {
    const path = mapPathOf(given);
    const isRoot = path === ROOT_DIRECTORY;
    const isDirectory = isRoot || given.endsWith("/") || !lacking.has(`${path}/`);
    return { path, kind: isDirectory ? "directory" : "file", isNew: !isRoot && lacking.has(path) };
  });
}

/** The views `reads` asks for, and a line for each of its paths that the tree of `commit` lacks. */
async function readsRequests(dir: string, commit: string, reads: Reads): Promise<{ requests: MapViewRequest[]; newPathLines: string[] }> {
  const named = await namedPathsOf(dir, commit, reads.map(({ path }) => path));
  const requests = named.flatMap(({ path, kind, isNew }, index): MapViewRequest[] => (isNew ? [] : [{ kind, path, detail: reads[index]!.full === true ? "full" : "reduced" }]));
  const newPaths = reads.filter((_, index) => named[index]!.isNew).map(({ path }) => path);
  // The commit is named: a scout's folder also holds its caller's uncommitted files
  return { requests, newPathLines: newPaths.map((path) => `- \`${path}\` does not exist yet at commit \`${commit.slice(0, 12)}\``) };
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
 * The map of a task's `files` (repository-relative files or directories) and `reads`, and the writer instructions.
 * - The directory of one of `files`: itself or, for a file, the one that holds it; then its nearest ancestor that is a
 *   directory of the map, so a folder the task creates counts as its existing parent
 */
export async function taskMap(dir: string, files: readonly string[], options: { reads?: Reads; commit?: string } = {}): Promise<MapContext> {
  const writerInstructions = await writerInstructionsInput(dir);
  const map = await taskViewsMap(dir, files, options.reads ?? [], options.commit);
  return { ...map, inputs: { ...map.inputs, writerInstructions } };
}

async function taskViewsMap(dir: string, files: readonly string[], reads: Reads, commit: string | undefined): Promise<MapContext> {
  try {
    const options = await mapReadOptions(dir, commit);
    const read = await readDirectories(dir, options);
    const mapDirectories = new Set(directoryPathsOf(read));
    const fileRequests = (await namedPathsOf(dir, options.commit, files)).flatMap(({ path, kind }): MapViewRequest[] => {
      const directory = nearestMapDirectory(kind === "directory" ? path : parentOf(path), mapDirectories);
      // `headers` holds every file of the map
      const isMapFile = kind === "file" && read.headers.has(path);
      return [reducedDirectory(directory), ...(isMapFile ? [{ kind, path, detail: "reduced" as const }] : [])];
    });
    const { requests, newPathLines } = await readsRequests(dir, options.commit, reads);
    return mapContext(read, await namedViews(dir, [...fileRequests, ...requests], options), newPathLines);
  } catch (error) {
    return unreadableMap(error);
  }
}

/** The map of the whole repository: the index and the reduced view of every directory, without lines for files. */
export async function wholeMap(dir: string, commit?: string): Promise<MapContext> {
  try {
    const options = await mapReadOptions(dir, commit);
    const read = await readDirectories(dir, options);
    return mapContext(read, await readMapViews(dir, directoryPathsOf(read).map(reducedDirectory), options));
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
 * directories) and one part per directory a goal or task may name (`on-demand`), each rendered exactly as `taskMap` and
 * `goalMap` render a directory named alone.
 * - A map that cannot be read answers no parts and a `note` naming the error
 */
export async function agentMapView(dir: string, role: MapViewRole): Promise<MapAgentView> {
  let mapIndex: string;
  let views: MapViewEntry[];
  try {
    const options = await mapReadOptions(dir, undefined);
    const read = await readDirectories(dir, options);
    mapIndex = renderRepositoryIndex(repositoryIndexOf(read, { files: false }));
    views = await namedViews(dir, directoryPathsOf(read).map(reducedDirectory), options);
  } catch (error) {
    const note = `No map: it could not be read (${errorText(error)}).`;
    return { repo: dir, role, parts: [], alwaysTokens: 0, onDemandTokens: 0, totalTokens: 0, note };
  }
  const alwaysParts = [mapViewPart(role === "orchestrator" ? "module map" : "map index", ROOT_DIRECTORY, "always", mapIndex)];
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
function goalDirectories(read: DirectoriesRead, goal: string): DirectoryPath[] {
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
function evidenceDirectories(read: DirectoriesRead, findings: readonly Finding[]): DirectoryPath[] {
  const mapDirectories = new Set(directoryPathsOf(read));
  const findingCounts = new Map<DirectoryPath, number>();
  for (const finding of findings) {
    const directories = finding.evidence.flatMap((entry) => ("file" in entry ? nearestMapDirectory(parentOf(entry.file), mapDirectories) : []));
    for (const directory of new Set(directories)) findingCounts.set(directory, (findingCounts.get(directory) ?? 0) + 1);
  }
  return [...findingCounts.keys()].sort((left, right) => findingCounts.get(right)! - findingCounts.get(left)!);
}

/** The leading `views` whose estimated tokens together stay within `maxTokens`. */
function viewsWithinBudget(views: MapViewEntry[], maxTokens: number): MapViewEntry[] {
  let tokens = 0;
  const firstOverBudget = views.findIndex((view) => (tokens += estimatedTokens(renderMapViews([view]))) > maxTokens);
  return firstOverBudget === -1 ? views : views.slice(0, firstOverBudget);
}

/**
 * The views a goal without `reads` starts from.
 * - Findings named by number with file evidence: the directories named outside the Constraints sections, then those of
 *   the evidence, within a token budget
 * - Else the directories named outside Constraints, then those only named there
 */
async function goalViews(dir: string, goal: string, read: DirectoriesRead, options: MapReadOptions): Promise<MapViewEntry[]> {
  const namedOutsideConstraints = goalDirectories(read, withoutConstraints(goal));
  const evidenced = evidenceDirectories(read, await namedFindings(goal, options.store));
  const isFromFindings = evidenced.length > 0;
  const directories = [...namedOutsideConstraints, ...(isFromFindings ? evidenced : goalDirectories(read, goal))];
  const views = await namedViews(dir, directories.map(reducedDirectory), options);
  return isFromFindings ? viewsWithinBudget(views, FINDING_VIEWS_MAX_TOKENS) : views;
}

/** The map of a goal: the index and the views of its `reads`, without any those `goalViews` chooses by its text. */
export async function goalMap(dir: string, goal: string, { reads = [], commit }: { reads?: Reads; commit?: string } = {}): Promise<MapContext> {
  try {
    const options = await mapReadOptions(dir, commit);
    const read = await readDirectories(dir, options);
    if (reads.length === 0) return mapContext(read, await goalViews(dir, goal, read, options));
    const { requests, newPathLines } = await readsRequests(dir, options.commit, reads);
    return mapContext(read, await namedViews(dir, requests, options), newPathLines);
  } catch (error) {
    return unreadableMap(error);
  }
}

/**
 * Whether `goal` names a file or directory of the map, so its text alone gives `goalMap` views to start from; false when
 * the map cannot be read, as `goalMap` then gives none.
 */
export async function goalNamesMapDirectory(dir: string, goal: string, commit?: string): Promise<boolean> {
  try {
    const read = await readDirectories(dir, await mapReadOptions(dir, commit));
    return goalDirectories(read, goal).length > 0;
  } catch {
    return false;
  }
}
