/**
 * Makes a folder hold exactly a set of rendered pages: writes those that differ and removes the other files it owns
 * there, with the folders they leave empty.
 */
import { readdir, readFile, rm, rmdir } from "node:fs/promises";
import { join, relative, sep } from "node:path";
import { ifMissing, MemoryStoreError, writeAtomic } from "../util.ts";

export interface SyncResult {
  /** Every page path, sorted by code unit. */
  files: string[];
  written: string[];
  /** Owned files that were no page, sorted. */
  removed: string[];
}

export interface SyncOptions {
  /** What may be written and removed under `dir`, default everything: `map/` is a folder, `module-map.md` a file. */
  owned?: readonly string[];
}

/** Owned paths relative to `dir`, POSIX; the folder "" is `dir` itself. */
interface Ownership {
  files: readonly string[];
  folders: readonly string[];
}

const EVERYTHING: Ownership = { files: [], folders: [""] };

/**
 * `pages` maps a path relative to the absolute `dir` (POSIX) to the file's whole text. An invalid path is refused
 * before anything changes; after another failure a rerun completes the sync.
 */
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

function isRelativePath(path: string): boolean {
  return path.split("/").every((segment) => segment !== "" && segment !== "..");
}

function isOwned(path: string, ownership: Ownership): boolean {
  const isUnderOwnedFolder = ownership.folders.some((folder) => folder === "" || path.startsWith(`${folder}/`));
  return ownership.files.includes(path) || isUnderOwnedFolder;
}

async function writeIfChanged(file: string, text: string): Promise<boolean> {
  const currentBytes = await ifMissing(readFile(file), null);
  if (currentBytes !== null && currentBytes.equals(Buffer.from(text, "utf8"))) return false;
  await writeAtomic(file, text);
  return true;
}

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
