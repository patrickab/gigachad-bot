/**
 * Where a repository's repo-map store lives, and the checked read every reader of a store log goes through.
 *
 * - `resolveStore`: this wave answers the store under the memory-store root only (`inRepository` false);
 *   the in-repository branch belongs in this same function
 * - `readStoreLog`: memory-store skips lines that do not parse, so a git conflict or a damaged line would
 *   silently drop versions; this read fails instead (`store_conflict`, `store_malformed`) and never writes the file
 *   - An unterminated last line that does not parse is an append in flight or torn by a crash: memory-store
 *     repairs it on its next append, so it is skipped rather than failing every read until then
 * - Consumes memory-store (`Log`, `defaultRoot`, `ifMissing`) and ts/git.ts; used by ts/pages/overviews.ts and the notes logs
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { defaultRoot, ifMissing, type Field, type Item, type Log } from "memory-store";
import { repoStoreName } from "./git.ts";
import { RepoMapError, type StoreOptions } from "./types.ts";

export interface ResolvedStore extends StoreOptions {
  /** Absolute directory holding the store's files: join(root ?? memory-store defaultRoot(), store). */
  directory: string;
  /** true = the store is inside the checkout of `repositoryDir` (after `repo-map init`), false = under ~/.pi/memory_store. */
  inRepository: boolean;
}

const CONFLICT_MARKERS = ["<<<<<<< ", "=======", ">>>>>>> "];

/** The store of the repository `repositoryDir` is in; reads only, creates nothing. */
export async function resolveStore(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<ResolvedStore> {
  const store = options.store ?? (await repoStoreName(repositoryDir));
  const directory = join(options.root ?? defaultRoot(), store);
  return { store, root: options.root, directory, inRepository: false };
}

/** The items of a store log after checking every line; a missing file has none. */
export async function readStoreLog<F extends Record<string, Field>>(log: Log<F>): Promise<Item<F>[]> {
  const fileText = await ifMissing(readFile(log.file, "utf8"), "");
  checkStoreLogText(log.file, fileText);
  return log.state();
}

function checkStoreLogText(file: string, fileText: string): void {
  const lines = fileText.split("\n");
  const unterminatedLastLine = lines.pop() as string;
  if (lines.some(isConflictMarker) || isConflictMarker(unterminatedLastLine)) {
    throw new RepoMapError(
      "store_conflict",
      `store file ${file} holds an unresolved git conflict; resolve it so that no conflict marker line (<<<<<<<, =======, >>>>>>>) remains, then retry`,
    );
  }
  const malformedLineIndex = lines.findIndex((line) => line !== "" && !isJsonObject(line));
  if (malformedLineIndex !== -1) {
    throw new RepoMapError("store_malformed", `store file ${file} has line ${malformedLineIndex + 1} that is no JSON object; expected one JSON object per line`);
  }
}

const isConflictMarker = (line: string): boolean => CONFLICT_MARKERS.some((marker) => line.startsWith(marker));

function isJsonObject(line: string): boolean {
  try {
    const value: unknown = JSON.parse(line);
    return typeof value === "object" && value !== null && !Array.isArray(value);
  } catch {
    return false;
  }
}
