/**
 * One read of a repository's whole map: every file with its note, state and edges, every directory with its overview.
 *
 * - Provides `readRepository` of the contract repo-map-snapshot; `commit` of NotesReadOptions is additive (default the working tree)
 * - Files: `readFileViewsWithHeaders` of ts/notes/read.ts over the module tree read once here; the same read gives
 *   the whole header comments the overview baselines need, the interface rows and the diagnostics (files that did not
 *   parse cleanly, whose tree's yield is still used), so every file is read and analysed once per call
 * - Directories: the root and every folder of the tree (each holds a shown file); stale reasons come from
 *   `directoryContentsOf` and `overviewWithReasons` of ts/pages/page.ts, the rule readPage applies, on the same tree
 * - Reads only, creating nothing but the checkout record of `resolveStore` (ts/store.ts) that resolves the store and
 *   the parse cache of ts/analysis under it; opens the overview logs of the tree's directories only
 */
import { readTree, readTreeAt, type ModuleTree } from "../module-map/tree.ts";
import { latestOverviews } from "../pages/overviews.ts";
import { directoryContentsOf, overviewWithReasons } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import type { DirectoryPath } from "../types.ts";
import { readFileViewsWithHeaders } from "./read.ts";
import type { DirectoryView, NotesReadOptions, RepositorySnapshot } from "./types.ts";

const ROOT_DIRECTORY = "";

/** Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map. */
export async function readRepository(repositoryDir: string, options: NotesReadOptions = {}): Promise<RepositorySnapshot> {
  const tree = await readModuleTree(repositoryDir, options.commit);
  const store = await resolveStore(repositoryDir, options);
  const directoryPaths = directoryPathsOf(tree);
  const [{ views, headers, interfaces, diagnostics }, overviews] = await Promise.all([
    readFileViewsWithHeaders(repositoryDir, { ...options, tree }),
    latestOverviews(store, directoryPaths),
  ]);
  const directories: DirectoryView[] = directoryPaths.map((path) => ({
    path,
    overview: overviewWithReasons(path, directoryContentsOf(tree, path, headers), overviews),
  }));
  return { files: views, directories, interfaces, diagnostics };
}

function readModuleTree(repositoryDir: string, commit: string | undefined): Promise<ModuleTree> {
  return commit === undefined ? readTree(repositoryDir) : readTreeAt(repositoryDir, commit);
}

/** The root and every folder of `tree`, sorted; the root sorts first. */
function directoryPathsOf(tree: ModuleTree): DirectoryPath[] {
  const folders = tree.paths.filter((path) => path.endsWith("/")).map((path) => path.slice(0, -1));
  return [ROOT_DIRECTORY, ...folders].sort();
}
