/**
 * One read of a repository's whole map: every file with its note, state and edges, every directory with its overview;
 * or of its directories alone.
 *
 * - Provides `readRepository` of the contract repo-map-snapshot and `readDirectories` of the contract repo-map-reads;
 *   `commit` of NotesReadOptions is additive (default the working tree)
 * - `readDirectories` opens no note log and analyses no source, so a malformed note log fails `readRepository` only;
 *   a malformed overview log fails both
 * - Files: `readFileViewsWithHeaders` of ts/notes/read.ts over the module tree read once here; the same read gives
 *   the whole header comments the overview baselines need, the interface rows and the diagnostics (files that did not
 *   parse cleanly, whose tree's yield is still used), so every file is read and analysed once per call
 * - Directories: one rule for both reads (`directoryViewsOf`): the root and every folder of the tree (each holds a shown file); stale reasons come from
 *   `directoryContentsOf` and `overviewWithReasons` of ts/pages/page.ts, the rule readPage applies, on the same tree
 * - Reads only, creating nothing but the checkout record of `resolveStore` (ts/store.ts) that resolves the store and
 *   the parse cache of ts/analysis under it; opens the overview logs of the tree's directories only
 */
import { readTree, readTreeAt, type ModuleTree } from "../module-map/tree.ts";
import { latestOverviews, type StoredOverview } from "../pages/overviews.ts";
import { directoryContentsOf, overviewWithReasons } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import type { DirectoryPath } from "../types.ts";
import { readFileViewsWithHeaders, readHeaders } from "./read.ts";
import type { DirectoryView, NotesReadOptions, RepositorySnapshot } from "./types.ts";

const ROOT_DIRECTORY = "";

export interface DirectoriesRead {
  /** Equal to RepositorySnapshot.directories of readRepository at the same tree and store. */
  directories: DirectoryView[];
  /** Every file of the module tree -> its whole header comment, null without one or without content. A path that is no file of the tree has no key. */
  headers: ReadonlyMap<string, string | null>;
}

/** Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map. */
export async function readRepository(repositoryDir: string, options: NotesReadOptions = {}): Promise<RepositorySnapshot> {
  const tree = await readModuleTree(repositoryDir, options.commit);
  const store = await resolveStore(repositoryDir, options);
  const directoryPaths = directoryPathsOf(tree);
  const [{ views, headers, interfaces, diagnostics }, overviews] = await Promise.all([
    readFileViewsWithHeaders(repositoryDir, { ...options, tree }),
    latestOverviews(store, directoryPaths),
  ]);
  const directories = directoryViewsOf(tree, directoryPaths, headers, overviews);
  return { files: views, directories, interfaces, diagnostics };
}

/** The directories of `readRepository` and every file's header comment, without reading notes or analysing source. */
export async function readDirectories(repositoryDir: string, options: NotesReadOptions = {}): Promise<DirectoriesRead> {
  const tree = await readModuleTree(repositoryDir, options.commit);
  const store = await resolveStore(repositoryDir, options);
  const directoryPaths = directoryPathsOf(tree);
  const [headers, overviews] = await Promise.all([
    readHeaders(repositoryDir, { ...options, tree }),
    latestOverviews(store, directoryPaths),
  ]);
  return { directories: directoryViewsOf(tree, directoryPaths, headers, overviews), headers };
}

/** Each of `directoryPaths` with its latest overview and stale reasons. */
function directoryViewsOf(
  tree: ModuleTree,
  directoryPaths: readonly DirectoryPath[],
  headers: ReadonlyMap<string, string | null>,
  overviews: Map<DirectoryPath, StoredOverview>,
): DirectoryView[] {
  return directoryPaths.map((path) => ({
    path,
    overview: overviewWithReasons(path, directoryContentsOf(tree, path, headers), overviews),
  }));
}

function readModuleTree(repositoryDir: string, commit: string | undefined): Promise<ModuleTree> {
  return commit === undefined ? readTree(repositoryDir) : readTreeAt(repositoryDir, commit);
}

/** The root and every folder of `tree`, sorted; the root sorts first. */
function directoryPathsOf(tree: ModuleTree): DirectoryPath[] {
  const folders = tree.paths.filter((path) => path.endsWith("/")).map((path) => path.slice(0, -1));
  return [ROOT_DIRECTORY, ...folders].sort();
}
