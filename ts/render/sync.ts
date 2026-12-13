/**
 * Make an output directory hold exactly the given rendered pages: the only code of the render that touches it.
 *
 * - Owns `<outDir>/module-map.md` (written when supplied, never removed) and everything under `<outDir>/map/`; nothing else under `outDir` is touched
 * - Writes a page only when its bytes differ, so an unchanged map leaves every file and its mtime alone
 * - Removes every file under `map/` that is no page, then every directory under `map/` (`map/` included) left empty
 * - Nothing is caught: a file-system failure rejects with the error naming its path; a rerun converges
 * - Consumes memory-store's `ifMissing`; its pages come from the render of the map (ts/render/), which answers
 *   this result as `RenderResult` with `outDir` added
 */
import { mkdir, readdir, readFile, rm, rmdir, writeFile } from "node:fs/promises";
import { dirname, join, relative, sep } from "node:path";
import { ifMissing } from "memory-store";

const MODULE_MAP_PAGE = "module-map.md";
const MAP_DIRECTORY = "map";

/** What the output directory holds, wrote and removed; paths relative to it, POSIX, sorted. */
export interface SyncResult {
  files: string[];
  written: string[];
  removed: string[];
}

/**
 * Sync `outDir` (absolute) to `pages`: page path relative to `outDir` (POSIX) -> the file's whole text.
 * Every key is `module-map.md` or lies under `map/`.
 */
export async function syncRenderedFiles(outDir: string, pages: ReadonlyMap<string, string>): Promise<SyncResult> {
  const pagePaths = [...pages.keys()].sort();
  const outsidePaths = pagePaths.filter((path) => !isOwnedPath(path));
  if (outsidePaths.length > 0) {
    throw new Error(`Rendered pages must be ${MODULE_MAP_PAGE} or lie under ${MAP_DIRECTORY}/, got: ${outsidePaths.join(", ")}`);
  }

  const written: string[] = [];
  for (const path of pagePaths) {
    const isWritten = await writeIfChanged(join(outDir, path), pages.get(path) as string);
    if (isWritten) written.push(path);
  }
  const removed = await removeFilesOtherThan(outDir, new Set(pagePaths));
  await removeEmptyDirectories(join(outDir, MAP_DIRECTORY));
  return { files: pagePaths, written, removed };
}

function isOwnedPath(path: string): boolean {
  const isUnderMap = path.startsWith(`${MAP_DIRECTORY}/`) && path.length > MAP_DIRECTORY.length + 1;
  return path === MODULE_MAP_PAGE || isUnderMap;
}

/** Write `text` to `file` unless it already holds exactly these bytes; answers whether it wrote. */
async function writeIfChanged(file: string, text: string): Promise<boolean> {
  const pageBytes = Buffer.from(text, "utf8");
  const currentBytes = await ifMissing(readFile(file), null);
  if (currentBytes !== null && currentBytes.equals(pageBytes)) return false;
  await mkdir(dirname(file), { recursive: true });
  await writeFile(file, pageBytes);
  return true;
}

/** Remove every file under `<outDir>/map/` whose path is not in `keptPaths`; answers the removed paths, sorted. */
async function removeFilesOtherThan(outDir: string, keptPaths: ReadonlySet<string>): Promise<string[]> {
  const entries = await ifMissing(readdir(join(outDir, MAP_DIRECTORY), { recursive: true, withFileTypes: true }), []);
  const filePaths = entries
    .filter((entry) => !entry.isDirectory())
    .map((entry) => relative(outDir, join(entry.parentPath, entry.name)).split(sep).join("/"));
  const removed = filePaths.filter((path) => !keptPaths.has(path)).sort();
  for (const path of removed) await rm(join(outDir, path));
  return removed;
}

/** Remove `directory` and every directory under it that holds nothing, deepest first. */
async function removeEmptyDirectories(directory: string): Promise<void> {
  const entries = await ifMissing(readdir(directory, { recursive: true, withFileTypes: true }), null);
  if (entries === null) return;
  const subdirectories = entries.filter((entry) => entry.isDirectory()).map((entry) => join(entry.parentPath, entry.name));
  const deepestFirst = [...subdirectories.sort().reverse(), directory];
  for (const candidate of deepestFirst) {
    const isEmpty = (await readdir(candidate)).length === 0;
    if (isEmpty) await rmdir(candidate);
  }
}
