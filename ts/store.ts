/**
 * Where a repository's repo-map store lives, and the checked read every reader of a store log goes through.
 *
 * - `resolveStore`: an initialised checkout (its own worktree top-level holds `.repo-map/.gitignore`; only that file
 *   decides) answers the in-repository store and ignores the options, never asking memory-store's root; any other
 *   checkout answers the store under the memory-store root. A linked worktree decides by its own files
 * - `prepareStoreForAppend`: every writer calls it before its first append. Outside the repository it creates the
 *   memory-store store; inside it creates nothing: memory-store's Log makes the directories of its own file, while
 *   `createMemoryStore` refuses a dot-name and would put a `.memory_store` marker and a `.locks` directory into the checkout
 * - `readStoreLog`: memory-store skips lines that do not parse, so a git conflict or a damaged line would
 *   silently drop versions; this read fails instead (`store_conflict`, `store_malformed`) and never writes the file
 *   - An unterminated last line that does not parse is an append in flight or torn by a crash: memory-store
 *     repairs it on its next append, so it is skipped rather than failing every read until then
 * - Consumes memory-store (`Log`, `createMemoryStore`, `defaultRoot`, `ifMissing`) and ts/git.ts (top-level, store directory name);
 *   used by ts/pages/overviews.ts and the notes logs
 */
import { readFile, stat } from "node:fs/promises";
import { join } from "node:path";
import { createMemoryStore, defaultRoot, ifMissing, type Field, type Item, type Log } from "memory-store";
import { IN_REPOSITORY_STORE_DIRECTORY, repoStoreName, repositoryRoot } from "./git.ts";
import { RepoMapError, type StoreOptions } from "./types.ts";

export interface ResolvedStore extends StoreOptions {
  /** Absolute directory holding the store's files: join(root ?? memory-store defaultRoot(), store). */
  directory: string;
  /** true = the store is inside the checkout of `repositoryDir` (after `repo-map init`), false = under ~/.pi/memory_store. */
  inRepository: boolean;
}

const CONFLICT_MARKERS = ["<<<<<<< ", "=======", ">>>>>>> "];
/** Written by `repo-map init`; its existence alone marks a checkout as initialised. */
const INITIALISED_MARKER_FILE = ".gitignore";

/** The store of the checkout `repositoryDir` is in; reads only, creates nothing. */
export async function resolveStore(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<ResolvedStore> {
  const topLevel = await repositoryRoot(repositoryDir);
  const inRepositoryDirectory = join(topLevel, IN_REPOSITORY_STORE_DIRECTORY);
  if (await isInitialised(inRepositoryDirectory)) {
    return { store: IN_REPOSITORY_STORE_DIRECTORY, root: topLevel, directory: inRepositoryDirectory, inRepository: true };
  }
  const store = options.store ?? (await repoStoreName(repositoryDir));
  const directory = join(options.root ?? defaultRoot(), store);
  return { store, root: options.root, directory, inRepository: false };
}

async function isInitialised(inRepositoryDirectory: string): Promise<boolean> {
  const marker = await ifMissing(stat(join(inRepositoryDirectory, INITIALISED_MARKER_FILE)), null);
  return marker?.isFile() ?? false;
}

/** Make `store` ready for its first append; inside the repository there is nothing to create. */
export async function prepareStoreForAppend(store: ResolvedStore): Promise<void> {
  if (store.inRepository) return;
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
  const unterminatedLastLine = lines.pop() as string;
  if (lines.some(isConflictMarker) || isConflictMarker(unterminatedLastLine)) {
    throw new RepoMapError(
      "store_conflict",
      `store file ${file} holds an unresolved git conflict; never keep the lines of both sides: take one side's file whole ` +
        `(git checkout --ours -- ${file} or git checkout --theirs -- ${file}), then git add ${file}`,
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
