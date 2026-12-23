/**
 * Renders the module map text and picks the paths of a narrow map; pure, no I/O.
 *
 * - Every line comes from memory-store's renderTree, which owns the indent, bullet and separator
 * - A file line is `- <name> — <marker> <summary>`, the marker of ts/notes/render.ts (none for current);
 *   an unexplored file is `- <name> — ?`; a folder line is its name with '/' only
 * - Shows only the summary an entry carries: no summary is derived here
 */
import { renderTree, type TreeNode } from "../../plugin-kit.ts";
import { directoriesAbove } from "../analysis/languages/unit.ts";
import { stateMarker } from "../notes/render.ts";
import type { FileEntry } from "../notes/types.ts";
import { type DirectoryPath, RepoMapError } from "../types.ts";

/** What a file line shows of a file's entry. */
export type ModuleLineEntry = Pick<FileEntry, "status" | "summary">;

const ROOT_DIRECTORY = "";

/** The text after a file's name: its state marker and summary, whichever are present. */
function fileDescription(entry: ModuleLineEntry): string {
  return [stateMarker(entry.status), entry.summary ?? ""].filter((part) => part !== "").join(" ");
}

/** The tree node of a module path: a folder `a/b/` is the node `a/b` labelled `b/`, a file carries its description. */
function treeNode(modulePath: string, entries: ReadonlyMap<string, ModuleLineEntry>): TreeNode {
  if (modulePath.endsWith("/")) {
    const folderPath = modulePath.slice(0, -1);
    const folderName = folderPath.split("/").at(-1);
    return { path: folderPath, label: `${folderName}/` };
  }
  const entry = entries.get(modulePath);
  if (entry === undefined) throw new Error(`No entry for the module map file "${modulePath}"`);
  return { path: modulePath, descriptor: fileDescription(entry) };
}

/** One line per path, indented by its folders; every file path needs its entry in `entries`. */
export function renderModuleMap(paths: readonly string[], entries: ReadonlyMap<string, ModuleLineEntry>): string {
  return renderTree(paths.map((modulePath) => treeNode(modulePath, entries)));
}

/** The directory a module path sits in: "" for the root. */
function parentDirectory(modulePath: string): DirectoryPath {
  const segments = modulePath.replace(/\/$/, "").split("/");
  return segments.slice(0, -1).join("/");
}

/** The folder paths of `directory` and its ancestors, each with a trailing '/'. */
function folderLinesDownTo(directory: DirectoryPath): string[] {
  if (directory === ROOT_DIRECTORY) return [];
  return directoriesAbove(`${directory}/`)
    .slice(1)
    .map((folder) => `${folder}/`);
}

/**
 * The paths of a narrow module map, in the order of `paths`.
 *
 * - Each listed directory with the folder lines of its ancestors, its own files and its child folders
 * - "" names the root; a directory that is not a folder of `paths` throws `no_such_directory`
 */
export function selectDirectoryPaths(paths: readonly string[], directories: readonly DirectoryPath[]): string[] {
  const knownPaths = new Set(paths);
  for (const directory of directories) {
    const isFolderOfTree = directory === ROOT_DIRECTORY || knownPaths.has(`${directory}/`);
    if (!isFolderOfTree) throw new RepoMapError("no_such_directory", `Not a directory of the module map: "${directory}"`);
  }
  const listedDirectories = new Set(directories);
  const folderLines = new Set(directories.flatMap(folderLinesDownTo));
  return paths.filter((modulePath) => folderLines.has(modulePath) || listedDirectories.has(parentDirectory(modulePath)));
}
