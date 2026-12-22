/**
 * Module map entry: the tree, the entry of each shown file and rendering, composed into one read.
 *
 * - Consumes readTree (ts/module-map/tree.ts) and readEntries (ts/notes/read.ts): summary and state of each file
 *   on the working tree, against the store `resolveStore` answers for the store options
 * - A narrow map reads only the files it shows (and what their state needs), never the whole tree's sources
 */
import { readEntries } from "../notes/read.ts";
import type { DirectoryPath, StoreOptions } from "../types.ts";
import { renderModuleMap, selectDirectoryPaths } from "./render.ts";
import { readTree } from "./tree.ts";

export type ModuleMapOptions = { directories?: DirectoryPath[] } & Partial<StoreOptions>;

/**
 * Render the module map of a repository as markdown text.
 *
 * - `directories` narrows it to those directories (see selectDirectoryPaths)
 */
export async function readModuleMap(repositoryDir: string, options: ModuleMapOptions = {}): Promise<string> {
  const { directories, ...storeOptions } = options;
  const tree = await readTree(repositoryDir);
  const shownPaths = directories === undefined ? tree.paths : selectDirectoryPaths(tree.paths, directories);
  const entries = await readEntries(repositoryDir, shownPaths, { ...storeOptions, tree });
  return renderModuleMap(shownPaths, new Map(entries.map((entry) => [entry.path, entry])));
}
