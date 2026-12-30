/**
 * The map gaps of a change: changed code files without a header comment, overviews the change made stale and stale
 * notes, at a commit (a snapshot of the coder's worktree).
 * - A coder's round asks `headerlessFiles` (`pipeline.ts`), which opens no map store
 * - The wave's map update asks `staleMapPages` and `pagesWrittenForOtherCode`; stale overviews and notes return no task
 *   and refuse no task's merge
 * - `confirmCarriedNotes` and `confirmCarriedOverviews` run after each coder turn (`ops.ts`); only an overview that is
 *   not stale is confirmed
 * - A path that is no file of the module tree (deleted, a test file, ignored) is never headerless
 * - A stale overview counts only for reasons on a path of the change or a directory holding one
 * - A directory with no overview or absent at the commit is no gap
 * - Stale notes (`staleNotes`): only files of the module tree that have content count, repo-map's `noteStates` decides
 *   each state
 */
import { existsSync } from "node:fs";
import { join } from "node:path";
import { confirmNotes, confirmOverview, noteStates, readDirectories, readHeaders, type Author, type DirectoryPath, type StaleReason, type StoreOptions } from "memory-store/repo-map";

/** Extensions of the files a header comment is asked for; markup, docs and data files never. */
const CODE_EXTENSIONS = new Set(["ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "sh", "go", "rs", "java", "kt", "c", "h", "cpp", "hpp", "cs", "swift", "rb", "php", "lua", "sql", "css", "scss"]);

export type StaleOverview = { directory: DirectoryPath; reasons: StaleReason[] };
export type StaleMapPages = { staleOverviews: StaleOverview[]; staleNotes: string[] };
export type StalePaths = { notes: Set<string>; overviews: Set<DirectoryPath> };

const isCodeFile = (path: string): boolean => CODE_EXTENSIONS.has(path.split(".").at(-1) ?? "");

const parentOf = (path: string): DirectoryPath => path.split("/").slice(0, -1).join("/");

/** Whether `path` lies inside `directory` (a DirectoryPath, "" the root). */
const isInside = (path: string, directory: DirectoryPath): boolean => directory === "" || path.startsWith(`${directory}/`);

/** The directories holding `paths` and every ancestor of them, the root included. */
function directoriesAbove(paths: readonly string[]): Set<DirectoryPath> {
  const directories = new Set<DirectoryPath>([""]);
  for (const path of paths) {
    for (let directory = parentOf(path); directory !== ""; directory = parentOf(directory)) directories.add(directory);
  }
  return directories;
}

/**
 * The paths among `paths` whose note is stale, sorted; `options.commit` absent: the working tree.
 * Paths that are no file of the module tree (test files, excluded, deleted) are left out by `noteStates`.
 */
export async function staleNotes(repositoryDir: string, paths: readonly string[], options: StoreOptions & { commit?: string }): Promise<string[]> {
  const entries = await noteStates(repositoryDir, paths, options);
  // repo-map marks a noted file without content stale; at a commit a noted file always has content, on the working
  // tree a tracked file removed from disk has none.
  const hasContent = (path: string) => options.commit !== undefined || existsSync(join(repositoryDir, path));
  return entries.filter((entry) => entry.status.state === "stale" && hasContent(entry.path)).map((entry) => entry.path);
}

/** Store under its new path the note each of `paths` carries from a moved file, checked against the working tree; the confirmed paths. */
export async function confirmCarriedNotes(repositoryDir: string, paths: readonly string[], options: StoreOptions & { author: Author }): Promise<string[]> {
  const { author, ...storeOptions } = options;
  const entries = await noteStates(repositoryDir, paths, storeOptions);
  const carried = entries.filter((entry) => entry.carriedFrom !== undefined).map((entry) => entry.path);
  if (carried.length === 0) return [];
  const confirmed = await confirmNotes({ repositoryDir, paths: carried, author, ...storeOptions });
  return confirmed.map((entry) => entry.path);
}

/**
 * Store under its new path the overview each directory holding one of `paths` carries from a renamed one, if it still
 * holds at `options.commit`; the confirmed directories.
 */
export async function confirmCarriedOverviews(repositoryDir: string, paths: readonly string[], options: StoreOptions & { commit: string; author: Author }): Promise<DirectoryPath[]> {
  const { author, ...readOptions } = options;
  const { directories } = await readDirectories(repositoryDir, readOptions);
  const changedDirectories = directoriesAbove(paths);

  const confirmed: DirectoryPath[] = [];
  for (const { path, overview } of directories) {
    const isCurrentCarried = overview?.carriedFrom !== undefined && overview.stale.length === 0;
    if (!changedDirectories.has(path) || !isCurrentCarried) continue;
    const result = await confirmOverview({ repositoryDir, directory: path, base: overview.version, author, ...readOptions });
    if (result.ok) confirmed.push(path);
  }
  return confirmed;
}

/**
 * The pages of `stale` whose text shown at `commit` did not fit the code at `base`: it is not the version shown there, or
 * was stale there. A diff from `base` does not settle whether such a text holds.
 */
export async function pagesWrittenForOtherCode(repositoryDir: string, stale: StaleMapPages, options: StoreOptions & { base: string; commit: string }): Promise<StalePaths> {
  const { base, commit, ...storeOptions } = options;
  const isNothingStale = stale.staleNotes.length === 0 && stale.staleOverviews.length === 0;
  if (isNothingStale) return { notes: new Set(), overviews: new Set() };
  const atBase = { ...storeOptions, commit: base };
  const atCommit = { ...storeOptions, commit };

  const notesAtBase = await noteStates(repositoryDir, stale.staleNotes, atBase);
  const fittingVersions = new Map(notesAtBase.filter((entry) => entry.status.state !== "stale").map((entry) => [entry.path, entry.note?.version]));
  const notesAtCommit = await noteStates(repositoryDir, stale.staleNotes, atCommit);
  const notes = notesAtCommit.filter((entry) => entry.note?.version !== fittingVersions.get(entry.path)).map((entry) => entry.path);

  const { directories: directoriesAtBase } = await readDirectories(repositoryDir, atBase);
  const fittingOverviews = new Map(directoriesAtBase.filter(({ overview }) => overview?.stale.length === 0).map(({ path, overview }) => [path, overview!.version]));
  const staleDirectories = new Set(stale.staleOverviews.map(({ directory }) => directory));
  const { directories } = await readDirectories(repositoryDir, atCommit);
  const overviews = directories
    .filter(({ path, overview }) => staleDirectories.has(path) && overview?.version !== fittingOverviews.get(path))
    .map(({ path }) => path);

  return { notes: new Set(notes), overviews: new Set(overviews) };
}

/** `directories` and those above them that have an overview: what rewriting the overviews of `directories` can make stale. */
export async function overviewsUpFrom(repositoryDir: string, directories: string[], options: StoreOptions & { commit: string }): Promise<DirectoryPath[]> {
  if (directories.length === 0) return [];
  const read = await readDirectories(repositoryDir, options);
  const upFrom = new Set([...directories, ...directoriesAbove(directories)]);
  return read.directories.filter(({ path, overview }) => overview && upFrom.has(path)).map(({ path }) => path);
}

/** The code files among `paths` without a header comment at `options.commit`, sorted. */
export async function headerlessFiles(repositoryDir: string, paths: string[], options: { commit: string }): Promise<string[]> {
  const headers = await readHeaders(repositoryDir, options);
  return [...new Set(paths)].filter((path) => isCodeFile(path) && headers.get(path) === null).sort();
}

/** The overviews and notes the change of `paths` leaves stale in the map of `repositoryDir` at `options.commit`. */
export async function staleMapPages(repositoryDir: string, paths: string[], options: StoreOptions & { commit: string }): Promise<StaleMapPages> {
  const { directories } = await readDirectories(repositoryDir, options);
  const isChangeReason = (reason: StaleReason) => paths.some((path) => path === reason.path || isInside(path, reason.path));

  const changedDirectories = directoriesAbove(paths);
  const staleOverviews = directories.flatMap(({ path, overview }) => {
    if (!changedDirectories.has(path)) return [];
    const reasons = overview?.stale.filter(isChangeReason) ?? [];
    return reasons.length === 0 ? [] : [{ directory: path, reasons }];
  });
  return { staleOverviews, staleNotes: await staleNotes(repositoryDir, paths, options) };
}
