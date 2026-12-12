/**
 * Where a repository's repo-map store lives, and the checked read every reader of a store log goes through.
 *
 * - `resolveStore`: the store under the memory-store root (`options.root` or memory-store's default), named
 *   `options.store` or the primary checkout's directory name; no file of the checkout is looked at, so a
 *   `.repo-map/` left by an earlier `repo-map init` is never read as a store
 * - `prepareStoreForAppend`: every writer calls it before its first append; creates the memory-store store
 * - `readStoreLog`: memory-store skips lines that do not parse, so a damaged line (git conflict markers included)
 *   would silently drop versions; this read fails instead (`store_malformed`) and never writes the file
 *   - Every line shape of memory-store's `Action` passes (add, edit, remove, purge, event), any other JSON fails
 *   - An unterminated last line that does not parse is an append in flight or torn by a crash: memory-store
 *     repairs it on its next append, so it is skipped rather than failing every read until then
 * - Consumes memory-store (`Log`, `createMemoryStore`, `defaultRoot`, `ifMissing`) and ts/git.ts (repository name);
 *   used by ts/pages/overviews.ts and the notes logs
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { createMemoryStore, defaultRoot, ifMissing, type Field, type Item, type Log } from "memory-store";
import { repoStoreName } from "./git.ts";
import { RepoMapError, type StoreOptions } from "./types.ts";

/** The ops of memory-store's `Action`; repo-map appends `add` only, memory-store and its CLI write the others. */
const STORE_OPS = new Set<string>(["add", "edit", "remove", "purge", "event"]);

export interface ResolvedStore extends StoreOptions {
  /** Absolute directory holding the store's files: join(root ?? memory-store defaultRoot(), store). */
  directory: string;
}

/** The store of the repository `repositoryDir` is in; reads only, creates nothing. */
export async function resolveStore(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<ResolvedStore> {
  const store = options.store ?? (await repoStoreName(repositoryDir));
  const directory = join(options.root ?? defaultRoot(), store);
  return { store, root: options.root, directory };
}

/** Make `store` ready for its first append. */
export async function prepareStoreForAppend(store: ResolvedStore): Promise<void> {
  await createMemoryStore(store.store, [], { root: store.root });
}

/** The items of a store log after checking every line; a missing file has none. */
export async function readStoreLog<F extends Record<string, Field>>(log: Log<F>): Promise<Item<F>[]> {
  const fileText = await ifMissing(readFile(log.file, "utf8"), "");
  checkStoreLogText(log.file, fileText);
  return log.state();
}

function checkStoreLogText(file: string, fileText: string): void {
  const lines = fileText.split("\n");
  lines.pop(); // the unterminated last line: an append in flight or torn by a crash
  const malformedLineIndex = lines.findIndex((line) => line !== "" && !isStoreAction(line));
  if (malformedLineIndex !== -1) {
    throw new RepoMapError("store_malformed", `store file ${file} has line ${malformedLineIndex + 1} that is no store action; expected one JSON object per line with seq, at, by and op as memory-store writes an action`);
  }
}

/** A JSON object of the shape of memory-store's `Action`: seq, at, by and op always, id, based_on_seq, data and reason optional. */
function isStoreAction(line: string): boolean {
  try {
    const value: unknown = JSON.parse(line);
    if (!isJsonObject(value)) return false;
    const hasRequiredFields = typeof value.seq === "number" && typeof value.at === "string" && typeof value.by === "string" && STORE_OPS.has(value.op as string);
    const hasValidOptionalFields =
      (value.id === undefined || typeof value.id === "string") &&
      (value.based_on_seq === undefined || typeof value.based_on_seq === "number") &&
      (value.data === undefined || isJsonObject(value.data)) &&
      (value.reason === undefined || typeof value.reason === "string");
    return hasRequiredFields && hasValidOptionalFields;
  } catch {
    return false;
  }
}

function isJsonObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
