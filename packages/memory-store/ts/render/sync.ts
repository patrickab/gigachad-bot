/**
 * Make a folder hold exactly a set of rendered pages (contract markdown-sync): the one page sync of the
 * user_memory plugin's topic pages and repo-map's `module-map.md` plus `map/`.
 *
 * - Owns only the paths of `owned` (default: everything under `dir`); nothing outside them is written or removed
 * - Writes a page only when its bytes differ, through `writeAtomic`, so an unchanged page keeps its file and mtime
 * - Removes every owned file that is no page, then every owned folder left empty, deepest first; never `dir` itself
 * - Checks every page path before touching the disk; nothing else is caught: a rerun converges
 * - Consumes `ifMissing`, `writeAtomic` and `MemoryStoreError` of ts/util.ts
 */
import { readdir, readFile, rm, rmdir } from "node:fs/promises";
import { join, relative, sep } from "node:path";
import { ifMissing, MemoryStoreError, writeAtomic } from "../util.ts";

export interface SyncResult {
  /** Every page path, sorted by code unit. */
  files: string[];
  /** Pages whose bytes differed or were missing, sorted. */
  written: string[];
  /** Owned files that were no page, sorted. */
  removed: string[];
}

export interface SyncOptions {
  /** What the sync owns under `dir`: entries ending in '/' are folders, others exact files (e.g. ["module-map.md", "map/"]). Default: everything under `dir`. */
  owned?: readonly string[];
}

/** Owned paths relative to `dir`, POSIX; the folder "" is `dir` itself. */
interface Ownership {
  files: readonly string[];
  folders: readonly string[];
}

const EVERYTHING: Ownership = { files: [], folders: [""] };

/** `pages`: path relative to `dir` (POSIX) -> the file's whole UTF-8 text. `dir` absolute. */
export async function syncPages(dir: string, pages: ReadonlyMap<string, string>, options: SyncOptions = {}): Promise<SyncResult> {
  const ownership = options.owned === undefined ? EVERYTHING : parseOwned(options.owned);
  const pagePaths = [...pages.keys()].sort();
  const invalidPaths = pagePaths.filter((path) => !isRelativePath(path) || !isOwned(path, ownership));
  if (invalidPaths.length > 0) {
    throw new MemoryStoreError("invalid", `Page paths must be relative, without '..' or empty segments, and owned; got: ${quotedList(invalidPaths)}`);
  }

  const written: string[] = [];
  for (const path of pagePaths) {
    const isWritten = await writeIfChanged(join(dir, path), pages.get(path) as string);
    if (isWritten) written.push(path);
  }
  const removed = await removeFilesOtherThan(dir, ownership, new Set(pagePaths));
  for (const folder of ownership.folders) await removeEmptyFolders(dir, folder);
  return { files: pagePaths, written, removed };
}

/** Split `owned` into exact files and folders; an entry that is no relative path is refused like a page path. */
function parseOwned(owned: readonly string[]): Ownership {
  const invalidEntries = owned.filter((entry) => !isRelativePath(entry.endsWith("/") ? entry.slice(0, -1) : entry));
  if (invalidEntries.length > 0) {
    throw new MemoryStoreError("invalid", `Owned entries must be relative, without '..' or empty segments; got: ${quotedList(invalidEntries)}`);
  }
  return {
    files: owned.filter((entry) => !entry.endsWith("/")),
    folders: owned.filter((entry) => entry.endsWith("/")).map((entry) => entry.slice(0, -1)),
  };
}

/** `paths` quoted, so an empty one shows as "". */
function quotedList(paths: readonly string[]): string {
  return paths.map((path) => JSON.stringify(path)).join(", ");
}

/** Whether `path` is non-empty, not absolute, and has no `..` or empty segment. */
function isRelativePath(path: string): boolean {
  return path.split("/").every((segment) => segment !== "" && segment !== "..");
}

function isOwned(path: string, ownership: Ownership): boolean {
  const isUnderOwnedFolder = ownership.folders.some((folder) => folder === "" || path.startsWith(`${folder}/`));
  return ownership.files.includes(path) || isUnderOwnedFolder;
}

/** Write `text` to `file` unless it already holds exactly these bytes; answers whether it wrote. */
async function writeIfChanged(file: string, text: string): Promise<boolean> {
  const currentBytes = await ifMissing(readFile(file), null);
  if (currentBytes !== null && currentBytes.equals(Buffer.from(text, "utf8"))) return false;
  await writeAtomic(file, text);
  return true;
}

/** Remove every owned file whose path is not in `keptPaths`; answers the removed paths, sorted. */
async function removeFilesOtherThan(dir: string, ownership: Ownership, keptPaths: ReadonlySet<string>): Promise<string[]> {
  const candidates = new Set(ownership.files);
  for (const folder of ownership.folders) {
    for (const file of await filesUnder(dir, folder)) candidates.add(file);
  }
  const removed: string[] = [];
  for (const path of [...candidates].filter((path) => !keptPaths.has(path)).sort()) {
    const isRemoved = await ifMissing(rm(join(dir, path)).then(() => true), false);
    if (isRemoved) removed.push(path);
  }
  return removed;
}

/** Every non-folder entry under `<dir>/<folder>`, relative to `dir`, POSIX; none when the folder is missing. */
async function filesUnder(dir: string, folder: string): Promise<string[]> {
  const entries = await ifMissing(readdir(join(dir, folder), { recursive: true, withFileTypes: true }), []);
  return entries
    .filter((entry) => !entry.isDirectory())
    .map((entry) => relative(dir, join(entry.parentPath, entry.name)).split(sep).join("/"));
}

/** Remove every empty folder under `<dir>/<folder>`, deepest first, then the folder itself unless it is `dir`. */
async function removeEmptyFolders(dir: string, folder: string): Promise<void> {
  const root = join(dir, folder);
  const entries = await ifMissing(readdir(root, { recursive: true, withFileTypes: true }), null);
  if (entries === null) return;
  const subfolders = entries.filter((entry) => entry.isDirectory()).map((entry) => join(entry.parentPath, entry.name));
  const deepestFirst = subfolders.sort().reverse();
  if (folder !== "") deepestFirst.push(root);
  for (const candidate of deepestFirst) {
    const isEmpty = (await readdir(candidate)).length === 0;
    if (isEmpty) await rmdir(candidate);
  }
}
