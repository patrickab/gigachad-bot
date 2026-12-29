/** Reads a repository's whole map at once, files and directories, or the cheaper part of its directories alone. */
import { readTree, readTreeAt, type ModuleTree } from "../module-map/tree.ts";
import { overviewVersions, type StoredOverview } from "../pages/overviews.ts";
import { directoriesFrom, directoryContentsOf, overviewsForTree, overviewWithReasons } from "../pages/page.ts";
import { ROOT_DIRECTORY } from "../paths.ts";
import { resolveStore } from "../store.ts";
import type { DirectoryPath } from "../types.ts";
import { readFileViewsWithHeaders, readHeaders } from "./read.ts";
import type { DirectoryView, NotesReadOptions, RepositorySnapshot } from "./types.ts";

export interface DirectoriesRead {
  /** Equal to RepositorySnapshot.directories of readRepository at the same tree and store. */
  directories: DirectoryView[];
  /** Every file of the module tree -> its whole header comment, null without one. */
  headers: ReadonlyMap<string, string | null>;
}

/** The whole map of the working tree or of `options.commit`. */
export async function readRepository(repositoryDir: string, options: NotesReadOptions = {}): Promise<RepositorySnapshot> {
  const tree = await readModuleTree(repositoryDir, options.commit);
  const store = await resolveStore(repositoryDir, options);
  const directoryPaths = directoriesFrom(tree, ROOT_DIRECTORY);
  const [{ views, headers, interfaces, diagnostics }, versionsByDirectory] = await Promise.all([
    readFileViewsWithHeaders(repositoryDir, { ...options, tree }),
    overviewVersions(store, directoryPaths),
  ]);
  const directories = directoryViewsOf(tree, directoryPaths, headers, versionsByDirectory);
  return { files: views, directories, interfaces, diagnostics };
}

/** The directories of `readRepository` and every file's header comment; reads no note and analyses no source. */
export async function readDirectories(repositoryDir: string, options: NotesReadOptions = {}): Promise<DirectoriesRead> {
  const tree = await readModuleTree(repositoryDir, options.commit);
  const store = await resolveStore(repositoryDir, options);
  const directoryPaths = directoriesFrom(tree, ROOT_DIRECTORY);
  const [headers, versionsByDirectory] = await Promise.all([
    readHeaders(repositoryDir, { ...options, tree }),
    overviewVersions(store, directoryPaths),
  ]);
  return { directories: directoryViewsOf(tree, directoryPaths, headers, versionsByDirectory), headers };
}

function directoryViewsOf(
  tree: ModuleTree,
  directoryPaths: readonly DirectoryPath[],
  headers: ReadonlyMap<string, string | null>,
  versionsByDirectory: ReadonlyMap<DirectoryPath, readonly StoredOverview[]>,
): DirectoryView[] {
  const overviews = overviewsForTree(tree, headers, versionsByDirectory);
  return directoryPaths.map((path) => ({
    path,
    overview: overviewWithReasons(path, directoryContentsOf(tree, path, headers), overviews),
  }));
}

/** The module tree of the working tree or of `commit`. */
export function readModuleTree(repositoryDir: string, commit: string | undefined): Promise<ModuleTree> {
  return commit === undefined ? readTree(repositoryDir) : readTreeAt(repositoryDir, commit);
}
