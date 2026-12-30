/** Answers from git's history where the files of directories that no longer exist lie now. */
import { removedPathsByCommit, trackedFilesAt } from "./git.ts";
import { compareCodeUnits, directoriesAbove, isBelow, parentDirectoryOf, ROOT_DIRECTORY } from "./paths.ts";
import type { DirectoryPath } from "./types.ts";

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
  const [files, commits] = await Promise.all([trackedFilesAt(repositoryDir, commit), removedPathsByCommit(repositoryDir, commit)]);
  const presentDirectories = new Set(files.flatMap(directoriesHolding));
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
      for (const directory of directoriesHolding(path)) {
        // A file that moved within the directory left it in a later commit, which counted it already
        const isStillInside = movedTo !== null && isBelow(directory, movedTo);
        if (isStillInside || presentDirectories.has(directory)) continue;
        const targets = targetsByDirectory.get(directory) ?? new Set();
        targetsByDirectory.set(directory, targets);
        if (pathNow !== null) targets.add(movedDirectoryOf(directory, path, pathNow));
      }
    }
  }
  return new Map([...targetsByDirectory].map(([directory, targets]) => [directory, [...targets].sort(compareCodeUnits)]));
}

/** What `directory` became for its file `path`, now at `pathNow`: the directory with the same subfolders below it, else the one the file lies in. */
function movedDirectoryOf(directory: DirectoryPath, path: string, pathNow: string): DirectoryPath {
  const parentNow = parentDirectoryOf(pathNow);
  const subfolders = parentDirectoryOf(path).slice(directory.length);
  if (parentNow === subfolders.slice(1)) return ROOT_DIRECTORY;
  return parentNow.endsWith(subfolders) ? parentNow.slice(0, parentNow.length - subfolders.length) : parentNow;
}
