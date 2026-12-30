/** Reads a repository's whole map at once, files and directories, or the cheaper part of its directories alone. */
import { folderIdsOf } from "../folder-ids.ts";
import { readTree, readTreeAt, type ModuleTree } from "../module-map/tree.ts";
import { overviewVersionsInTree, type StoredOverview } from "../pages/overviews.ts";
import { directoriesFrom, directoryContentsOf, overviewsForTree, overviewWithReasons } from "../pages/page.ts";
import { ROOT_DIRECTORY } from "../paths.ts";
import { resolveStore } from "../store.ts";
import type { DirectoryPath } from "../types.ts";
import { readFileViewsWithHeaders, readHeaders, type TreeReadOptions } from "./read.ts";
import type { DirectoryView, RepositorySnapshot } from "./types.ts";

export interface DirectoriesRead {
  /** Equal to RepositorySnapshot.directories of readRepository at the same tree and store. */
  directories: DirectoryView[];
  /** Every file of the module tree -> its whole header comment, null without one. */
  headers: ReadonlyMap<string, string | null>;
}

/** The whole map of the working tree or of `options.commit`. */
export async function readRepository(repositoryDir: string, options: TreeReadOptions = {}): Promise<RepositorySnapshot> {
  const tree = options.tree ?? await readModuleTree(repositoryDir, options.commit);
  const store = await resolveStore(repositoryDir, options);
  const directoryPaths = directoriesFrom(tree, ROOT_DIRECTORY);
  const [{ views, headers, interfaces, diagnostics }, versionsByDirectory] = await Promise.all([
    readFileViewsWithHeaders(repositoryDir, { ...options, tree }),
    overviewVersionsInTree(repositoryDir, store, tree, directoryPaths, options.commit),
  ]);
  const directories = directoryViewsOf(tree, directoryPaths, headers, versionsByDirectory);
  return { files: views, directories, interfaces, diagnostics };
}

/** The directories of `readRepository` and every file's header comment; reads no note and analyses no source. */
export async function readDirectories(repositoryDir: string, options: TreeReadOptions = {}): Promise<DirectoriesRead> {
  const tree = options.tree ?? await readModuleTree(repositoryDir, options.commit);
  const store = await resolveStore(repositoryDir, options);
  const directoryPaths = directoriesFrom(tree, ROOT_DIRECTORY);
  const [headers, versionsByDirectory] = await Promise.all([
    readHeaders(repositoryDir, { ...options, tree }),
    overviewVersionsInTree(repositoryDir, store, tree, directoryPaths, options.commit),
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
  const folderIds = folderIdsOfTree(tree);
  return directoryPaths.map((path) => ({
    path,
    id: folderIds.get(path)!,
    overview: overviewWithReasons(path, directoryContentsOf(tree, path, headers), overviews),
  }));
}

/** The ID of every directory of `tree`, those the map leaves out included, so that all reads of a tree agree on them. */
export function folderIdsOfTree({ paths, excluded }: ModuleTree): Map<DirectoryPath, string> {
  const directories = [...paths, ...excluded].filter((path) => path.endsWith("/")).map((path) => path.slice(0, -1));
  return folderIdsOf([ROOT_DIRECTORY, ...directories]);
}

/** The module tree of the working tree or of `commit`. */
export function readModuleTree(repositoryDir: string, commit: string | undefined): Promise<ModuleTree> {
  return commit === undefined ? readTree(repositoryDir) : readTreeAt(repositoryDir, commit);
}
