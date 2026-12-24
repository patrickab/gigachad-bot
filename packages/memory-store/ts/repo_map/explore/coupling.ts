/**
 * Reads the facts about how the folders of a repository are coupled, from which scouts look for potential to decouple:
 * import cycles across folders, imports between folders, imports past a folder's public interface, and files of
 * different folders that change together.
 *
 * - Facts only, no judgement: whether a direction is wrong or a cycle matters is the scout's to say
 * - A file's folder is the directory holding it directly, `.` for the root
 * - Only files of the map count, so tests and deleted files are in no fact
 * - Consumes the repository snapshot (../notes/snapshot.ts) for imports and offered names, ../git.ts for the history
 * - Provides `readCouplingFacts` to the decoupling pass; stores nothing, every call reads anew
 * - A renamed file starts a new history: its changes under the old path do not count
 */
import { posix } from "node:path";
import { changedPathsByCommit } from "../git.ts";
import { readRepository } from "../notes/snapshot.ts";
import type { FileInterface, FileView } from "../notes/types.ts";
import type { StoreOptions } from "../types.ts";

const ROOT_FOLDER = ".";
const ENTRY_FILE_NAME = /^(index\..+|__init__\.py|mod\.rs)$/;

// Chosen against the history of gigachad-bot (2181 commits, 1556 files in the map): these limits leave 60 pairs. A file
// limit of 50 or a minimum of 3 common changes about doubles them, a share of 0.4 adds pairs with files that nearly
// every change touches.
/** A commit changing more files, tests and files outside the map included, says nothing about pairs. */
const MAX_FILES_PER_COMMIT = 30;
const MIN_COMMON_CHANGES = 4;
/** Of the changes of the pair's less often changed file. */
const MIN_COMMON_SHARE = 0.5;

export interface FileImport {
  /** The importing file. */
  from: string;
  to: string;
}

export interface FolderImports {
  from: string;
  to: string;
  imports: FileImport[];
}

export interface InternalImport extends FileImport {
  /** The entry file of the outermost folder the import reaches into past its public interface. */
  entry: string;
}

export interface CoChange {
  files: [string, string];
  /** Commits that changed both files. */
  together: number;
  /** Commits that changed each of `files`; like `together` without those above the file limit. */
  changes: [number, number];
}

export interface CouplingFacts {
  /** Files that import each other in a ring spanning more than one folder: one sorted list per strongly connected set. */
  importCycles: string[][];
  /** Per ordered pair of folders the file imports from one into the other. */
  folderImports: FolderImports[];
  internalImports: InternalImport[];
  /** File pairs of different folders, strongest first. */
  coChanges: CoChange[];
}

/** Read the coupling facts of the working tree's files and of the history of HEAD. */
export async function readCouplingFacts(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<CouplingFacts> {
  const [{ files, interfaces }, changedPaths] = await Promise.all([
    readRepository(repositoryDir, options),
    changedPathsByCommit(repositoryDir),
  ]);
  const imports = files.flatMap((file) => file.imports.map((to) => ({ from: file.path, to })));
  return {
    importCycles: importCyclesOf(files),
    folderImports: folderImportsOf(imports),
    internalImports: internalImportsOf(imports, interfaces),
    coChanges: coChangesOf(changedPaths, new Set(files.map((file) => file.path))),
  };
}

const folderOf = (path: string): string => posix.dirname(path);

/** The strongly connected sets of the import graph that span several folders (Kosaraju's algorithm). */
function importCyclesOf(files: readonly FileView[]): string[][] {
  const fileByPath = new Map(files.map((file) => [file.path, file]));
  const importsOf = (path: string): string[] => fileByPath.get(path)?.imports ?? [];
  const importersOf = (path: string): string[] => fileByPath.get(path)?.importedBy ?? [];

  const visitedForwards = new Set<string>();
  const finishOrder = files.flatMap((file) => unvisitedReachableFrom(file.path, importsOf, visitedForwards));
  const visitedBackwards = new Set<string>();
  const connectedSets = finishOrder.toReversed().map((path) => unvisitedReachableFrom(path, importersOf, visitedBackwards));

  const spansSeveralFolders = (paths: string[]): boolean => new Set(paths.map(folderOf)).size > 1;
  return connectedSets
    .filter(spansSeveralFolders)
    .map((paths) => paths.sort())
    .sort(([first = ""], [second = ""]) => comparePaths(first, second));
}

/** Depth-first from `start` over paths not in `visited`, which it extends; in the order they are finished. Iterative: import chains can be deep. */
function unvisitedReachableFrom(start: string, neighboursOf: (path: string) => string[], visited: Set<string>): string[] {
  if (visited.has(start)) return [];
  visited.add(start);
  const finished: string[] = [];
  const openPaths = [{ path: start, neighbours: neighboursOf(start).values() }];
  for (let current = openPaths.at(-1); current !== undefined; current = openPaths.at(-1)) {
    const next = current.neighbours.next();
    if (next.done) {
      finished.push(current.path);
      openPaths.pop();
    } else if (!visited.has(next.value)) {
      visited.add(next.value);
      openPaths.push({ path: next.value, neighbours: neighboursOf(next.value).values() });
    }
  }
  return finished;
}

function folderImportsOf(imports: readonly FileImport[]): FolderImports[] {
  const importsByFolders = new Map<string, FolderImports>();
  for (const fileImport of imports) {
    const from = folderOf(fileImport.from);
    const to = folderOf(fileImport.to);
    if (from === to) continue;
    const key = pairKey(from, to);
    const folderImports = importsByFolders.get(key) ?? { from, to, imports: [] };
    folderImports.imports.push(fileImport);
    importsByFolders.set(key, folderImports);
  }
  return [...importsByFolders.values()].sort(
    (first, second) => comparePaths(first.from, second.from) || comparePaths(first.to, second.to),
  );
}

function internalImportsOf(imports: readonly FileImport[], interfaces: readonly FileInterface[]): InternalImport[] {
  const filesOfferingNames = [...new Set(interfaces.map((row) => row.path))];
  const entryFiles = filesOfferingNames.filter((path) => ENTRY_FILE_NAME.test(posix.basename(path)));
  const entriesByFolder = Map.groupBy(entryFiles, folderOf);
  return imports.flatMap((fileImport) => {
    const entry = passedEntryOf(fileImport, entriesByFolder);
    return entry === null ? [] : [{ ...fileImport, entry }];
  });
}

/** The entry file of the outermost folder with one that holds the imported file but not the importer; null when there is none or it is imported itself. */
function passedEntryOf({ from, to }: FileImport, entriesByFolder: ReadonlyMap<string, string[]>): string | null {
  const enteredFolders = foldersAround(to).filter((folder) => !from.startsWith(`${folder}/`));
  const entries = enteredFolders.map((folder) => entriesByFolder.get(folder)).find((found) => found !== undefined);
  if (entries === undefined || entries.includes(to)) return null;
  return entries[0] ?? null;
}

/** The folders holding `path`, the outermost first, without the root. */
function foldersAround(path: string): string[] {
  const folders: string[] = [];
  for (let folder = folderOf(path); folder !== ROOT_FOLDER; folder = folderOf(folder)) folders.unshift(folder);
  return folders;
}

function coChangesOf(changedPathsPerCommit: readonly string[][], mapPaths: ReadonlySet<string>): CoChange[] {
  const changeCounts = new Map<string, number>();
  const pairs = new Map<string, { files: [string, string]; together: number }>();
  for (const changedPaths of changedPathsPerCommit) {
    if (changedPaths.length > MAX_FILES_PER_COMMIT) continue;
    const changedFiles = changedPaths.filter((path) => mapPaths.has(path)).sort();
    for (const path of changedFiles) changeCounts.set(path, (changeCounts.get(path) ?? 0) + 1);
    for (const files of pairsAcrossFolders(changedFiles)) {
      const key = pairKey(...files);
      pairs.set(key, { files, together: (pairs.get(key)?.together ?? 0) + 1 });
    }
  }
  const changesOf = (path: string): number => changeCounts.get(path) ?? 0;
  return [...pairs.values()]
    .map(({ files, together }): CoChange => ({ files, together, changes: [changesOf(files[0]), changesOf(files[1])] }))
    .filter((pair) => pair.together >= MIN_COMMON_CHANGES && commonShareOf(pair) >= MIN_COMMON_SHARE)
    .sort(compareStrongestFirst);
}

function pairsAcrossFolders(paths: readonly string[]): [string, string][] {
  return paths.flatMap((first, index) =>
    paths
      .slice(index + 1)
      .filter((second) => folderOf(first) !== folderOf(second))
      .map((second): [string, string] => [first, second]),
  );
}

/** The share of the common changes in all changes of the less often changed file. */
const commonShareOf = ({ together, changes }: CoChange): number => together / Math.min(...changes);

function compareStrongestFirst(first: CoChange, second: CoChange): number {
  return (
    commonShareOf(second) - commonShareOf(first) ||
    second.together - first.together ||
    comparePaths(first.files[0], second.files[0]) ||
    comparePaths(first.files[1], second.files[1])
  );
}

/** One map key for two paths; no path holds a NUL. */
const pairKey = (first: string, second: string): string => `${first}\0${second}`;

/** By code unit, the order in which the map sorts its paths. */
function comparePaths(first: string, second: string): number {
  if (first === second) return 0;
  return first < second ? -1 : 1;
}
