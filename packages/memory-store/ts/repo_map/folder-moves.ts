/** Answers from git's history where the files of directories that no longer exist lie now, and which directory a present one was renamed from. */
import { commitHashOf, removedPathsByCommit, trackedFilesAt, type RemovedPath } from "./git.ts";
import { compareCodeUnits, directoriesAbove, isBelow, parentDirectoryOf, ROOT_DIRECTORY } from "./paths.ts";
import type { DirectoryPath } from "./types.ts";

const MAX_KEPT_FORMER_DIRECTORIES = 32;
/** Repository and commit hash -> what `readFormerDirectories` answers for them, oldest first: a commit's history never changes. */
const keptFormerDirectories = new Map<string, Promise<ReadonlyMap<DirectoryPath, DirectoryPath[]>>>();

/** The root and every other directory `path` lies in. */
export function directoriesHolding(path: string): DirectoryPath[] {
  return [ROOT_DIRECTORY, ...directoriesAbove(path).slice(1)];
}

/**
 * Where the files of each directory that is gone from the tree of `commit` lie now, from the renames git finds in its history.
 *
 * - Counts every file the directory ever held; without a rename that leads into the tree the value is `[]`
 * - A file that kept its place below the moved directory names that directory: `old/sub/a.ts` -> `new/sub/a.ts` counts as `new`
 */
export async function readFolderMoves(repositoryDir: string, commit: string): Promise<ReadonlyMap<DirectoryPath, DirectoryPath[]>> {
  const { presentDirectories, commits } = await readHistory(repositoryDir, commit);
  const targetsByDirectory = new Map<DirectoryPath, Set<DirectoryPath>>();
  // A path as it was before the commits seen so far -> its path now, null when its file is gone; an unlisted path is unchanged
  const pathsNow = new Map<string, string | null>();
  const pathNowOf = (path: string): string | null => {
    const pathNow = pathsNow.get(path);
    return pathNow === undefined ? path : pathNow;
  };

  for (const removedPaths of commits) {
    // All of a commit's renames lead into the same tree, so none may see another's entry
    const removedPathsNow = removedPaths.map(({ path, movedTo }) => ({
      path,
      movedTo,
      pathNow: movedTo === null ? null : pathNowOf(movedTo),
    }));
    for (const { path, movedTo, pathNow } of removedPathsNow) {
      pathsNow.set(path, pathNow);
      for (const directory of goneDirectoriesLeftBy({ path, movedTo }, presentDirectories)) {
        const targets = targetsByDirectory.get(directory) ?? new Set();
        targetsByDirectory.set(directory, targets);
        if (pathNow !== null) targets.add(movedDirectoryOf(directory, path, pathNow));
      }
    }
  }
  return new Map([...targetsByDirectory].map(([directory, targets]) => [directory, [...targets].sort(compareCodeUnits)]));
}

/**
 * The directories each directory of the tree of `commit` was before, newest first: each was renamed to the one before it in the list.
 *
 * - A gone directory was renamed to the one directory the commit it vanished in moved its files to; files that left earlier do not count
 * - Without an entry: a directory never renamed, or one that several directories were renamed to
 * - Reads the history of a commit once per process
 */
export async function readFormerDirectories(repositoryDir: string, commit: string): Promise<ReadonlyMap<DirectoryPath, DirectoryPath[]>> {
  const commitHash = await commitHashOf(repositoryDir, commit);
  const key = `${repositoryDir}\0${commitHash}`;
  const kept = keptFormerDirectories.get(key);
  if (kept !== undefined) return kept;

  const read = formerDirectoriesAt(repositoryDir, commitHash);
  keptFormerDirectories.set(key, read);
  read.catch(() => keptFormerDirectories.delete(key));
  if (keptFormerDirectories.size > MAX_KEPT_FORMER_DIRECTORIES) keptFormerDirectories.delete(keptFormerDirectories.keys().next().value!);
  return read;
}

async function formerDirectoriesAt(repositoryDir: string, commit: string): Promise<ReadonlyMap<DirectoryPath, DirectoryPath[]>> {
  const { presentDirectories, commits } = await readHistory(repositoryDir, commit);
  const renamedTo = renamesOfGoneDirectories(commits, presentDirectories);
  const predecessors = Map.groupBy(renamedTo.keys(), (directory) => renamedTo.get(directory)!);

  const formerDirectories = new Map<DirectoryPath, DirectoryPath[]>();
  for (const directory of presentDirectories) {
    const formers: DirectoryPath[] = [];
    let renamed = predecessors.get(directory);
    while (renamed?.length === 1) {
      formers.push(renamed[0]!);
      renamed = predecessors.get(renamed[0]!);
    }
    if (formers.length > 0) formerDirectories.set(directory, formers);
  }
  return formerDirectories;
}

/** Each gone directory -> the directory it was renamed to as a whole, which may be gone as well. */
function renamesOfGoneDirectories(
  commits: readonly (readonly RemovedPath[])[],
  presentDirectories: ReadonlySet<DirectoryPath>,
): Map<DirectoryPath, DirectoryPath> {
  const renamedTo = new Map<DirectoryPath, DirectoryPath>();
  const vanished = new Set<DirectoryPath>();
  for (const removedPaths of commits) {
    const targetsByDirectory = new Map<DirectoryPath, Set<DirectoryPath>>();
    for (const removedPath of removedPaths) {
      const { path, movedTo } = removedPath;
      for (const directory of goneDirectoriesLeftBy(removedPath, presentDirectories)) {
        // Newest commit first: the first that takes a file out of a gone directory is the one it vanished in
        if (vanished.has(directory)) continue;
        const targets = targetsByDirectory.get(directory) ?? new Set();
        targetsByDirectory.set(directory, targets);
        if (movedTo !== null) targets.add(movedDirectoryOf(directory, path, movedTo));
      }
    }
    for (const [directory, targets] of targetsByDirectory) {
      vanished.add(directory);
      const [target] = targets;
      const isRenamed = targets.size === 1 && !isOnlyEmptiedBySubfolder(directory, target!, removedPaths, targetsByDirectory);
      if (isRenamed) renamedTo.set(directory, target!);
    }
  }
  return renamedTo;
}

/** Whether all a commit moved out of `directory` lay in one subfolder that went to `target`: that subfolder was renamed, not `directory`. */
function isOnlyEmptiedBySubfolder(
  directory: DirectoryPath,
  target: DirectoryPath,
  removedPaths: readonly RemovedPath[],
  targetsByDirectory: ReadonlyMap<DirectoryPath, ReadonlySet<DirectoryPath>>,
): boolean {
  const movedPaths = removedPaths.filter(({ path, movedTo }) => movedTo !== null && isBelow(directory, path));
  // undefined stands for a file of `directory` itself
  const subfolders = new Set(
    movedPaths.map(({ path }) => {
      const holding = directoriesHolding(path);
      return holding[holding.indexOf(directory) + 1];
    }),
  );
  const [subfolder] = subfolders;
  if (subfolders.size !== 1 || subfolder === undefined) return false;
  const subfolderTargets = targetsByDirectory.get(subfolder);
  return subfolderTargets?.size === 1 && subfolderTargets.has(target);
}

async function readHistory(repositoryDir: string, commit: string): Promise<{ presentDirectories: Set<DirectoryPath>; commits: RemovedPath[][] }> {
  const [files, commits] = await Promise.all([trackedFilesAt(repositoryDir, commit), removedPathsByCommit(repositoryDir, commit)]);
  return { presentDirectories: new Set(files.flatMap(directoriesHolding)), commits };
}

/** The directories missing in the tree that a removed file left; a file that moved within a directory leaves it only in a later commit. */
function goneDirectoriesLeftBy({ path, movedTo }: RemovedPath, presentDirectories: ReadonlySet<DirectoryPath>): DirectoryPath[] {
  return directoriesHolding(path).filter((directory) => {
    const isStillInside = movedTo !== null && isBelow(directory, movedTo);
    return !isStillInside && !presentDirectories.has(directory);
  });
}

/** What `directory` became for its file `path`, now at `pathNow`: the directory with the same subfolders below it, else the one the file lies in. */
function movedDirectoryOf(directory: DirectoryPath, path: string, pathNow: string): DirectoryPath {
  const parentNow = parentDirectoryOf(pathNow);
  const subfolders = parentDirectoryOf(path).slice(directory.length);
  if (parentNow === subfolders.slice(1)) return ROOT_DIRECTORY;
  return parentNow.endsWith(subfolders) ? parentNow.slice(0, parentNow.length - subfolders.length) : parentNow;
}
