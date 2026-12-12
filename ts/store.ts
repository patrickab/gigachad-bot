/**
 * Where a repository's repo-map store lives, and the checked read every reader of a store log goes through.
 *
 * - `resolveStore`: the store under the memory-store root (`options.root` or memory-store's default), named
 *   `options.store` or the primary checkout's directory name; no file of the checkout is looked at, so a
 *   `.repo-map/` left by an earlier `repo-map init` is never read as a store
 *   - Leaves the checkout record `.repo-map-checkout.json` (primary checkout's path) in the store directory, creating
 *     that directory when missing: the only thing a read creates. Never rewrites an unchanged record; every failure
 *     of recording is ignored, so it never changes the answer
 *   - The dot keeps the record out of memory-store's listings, and it is no memory-store store marker
 * - `listRepositories`: the stores directly under the root holding a parsable record; reads only
 * - `prepareStoreForAppend`: every writer calls it before its first append; creates the memory-store store
 * - `readStoreLog`: memory-store skips lines that do not parse, so a damaged line (git conflict markers included)
 *   would silently drop versions; this read fails instead (`store_malformed`) and never writes the file
 *   - Every line shape of memory-store's `Action` passes (add, edit, remove, purge, event), any other JSON fails
 *   - An unterminated last line that does not parse is an append in flight or torn by a crash: memory-store
 *     repairs it on its next append, so it is skipped rather than failing every read until then
 * - Consumes memory-store (`Log`, `createMemoryStore`, `defaultRoot`, `ifMissing`, `writeAtomic`) and ts/git.ts
 *   (repository name, primary checkout); used by ts/pages/overviews.ts, the notes logs and the viewer
 */
import { mkdir, readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { createMemoryStore, defaultRoot, ifMissing, writeAtomic, type Field, type Item, type Log } from "memory-store";
import { primaryCheckoutDir, repoStoreName } from "./git.ts";
import { RepoMapError, type StoreOptions } from "./types.ts";

/** The ops of memory-store's `Action`; repo-map appends `add` only, memory-store and its CLI write the others. */
const STORE_OPS = new Set<string>(["add", "edit", "remove", "purge", "event"]);

/** The file in a store directory naming its repository's primary checkout. */
const CHECKOUT_RECORD_FILE = ".repo-map-checkout.json";
const STORE_DIRECTORY_MODE = 0o700;
const CHECKOUT_RECORD_MODE = 0o600;

export interface ResolvedStore extends StoreOptions {
  /** Absolute directory holding the store's files: join(root ?? memory-store defaultRoot(), store). */
  directory: string;
}

/** A repository repo-map was used for: a store under the memory-store root that holds a checkout record. */
export interface KnownRepository {
  /** The store's name: the name of the directory directly under the root that holds the record. */
  name: string;
  /** The recorded absolute path of the primary checkout. */
  checkoutDir: string;
  /** Whether `checkoutDir` still is the primary checkout of a git repository. */
  isAvailable: boolean;
}

/** The store of the repository `repositoryDir` is in; creates nothing but the checkout record and its directory. */
export async function resolveStore(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<ResolvedStore> {
  const store = options.store ?? (await repoStoreName(repositoryDir));
  const directory = join(options.root ?? defaultRoot(), store);
  // Expected failures: no git checkout, mkdir/write refused; recording never changes the answer
  await recordCheckout(repositoryDir, directory).catch(() => undefined);
  return { store, root: options.root, directory };
}

/** Leave the primary checkout of `repositoryDir` in the store `directory`, unless already recorded there. */
async function recordCheckout(repositoryDir: string, directory: string): Promise<void> {
  const checkoutDir = await primaryCheckoutDir(repositoryDir);
  const recordFile = join(directory, CHECKOUT_RECORD_FILE);
  const recordedCheckoutDir = await readRecordedCheckoutDir(recordFile).catch(() => null);
  if (recordedCheckoutDir === checkoutDir) return;
  await mkdir(directory, { recursive: true, mode: STORE_DIRECTORY_MODE });
  await writeAtomic(recordFile, `${JSON.stringify({ checkoutDir })}\n`, CHECKOUT_RECORD_MODE);
}

/** The `checkoutDir` of a record file; null when the file is missing or holds no record. */
async function readRecordedCheckoutDir(recordFile: string): Promise<string | null> {
  const recordText = await ifMissing(readFile(recordFile, "utf8"), null);
  if (recordText === null) return null;
  try {
    const value: unknown = JSON.parse(recordText);
    return isJsonObject(value) && typeof value.checkoutDir === "string" ? value.checkoutDir : null;
  } catch {
    return null;
  }
}

/** Every known repository under the root (default memory-store's), sorted by name by code unit. */
export async function listRepositories(options: { root?: string } = {}): Promise<KnownRepository[]> {
  const root = options.root ?? defaultRoot();
  const entries = await ifMissing(readdir(root, { withFileTypes: true }), []);
  const storeNames = entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name);
  const repositories = await Promise.all(storeNames.map((name) => knownRepository(root, name)));
  const knownRepositories = repositories.filter((repository) => repository !== null);
  return knownRepositories.sort((left, right) => (left.name < right.name ? -1 : 1)); // names under one root are unique
}

/** The repository the store `name` records; null without a parsable record. */
async function knownRepository(root: string, name: string): Promise<KnownRepository | null> {
  const checkoutDir = await readRecordedCheckoutDir(join(root, name, CHECKOUT_RECORD_FILE)).catch(() => null);
  if (checkoutDir === null) return null;
  return { name, checkoutDir, isAvailable: await isPrimaryCheckout(checkoutDir) };
}

async function isPrimaryCheckout(checkoutDir: string): Promise<boolean> {
  try {
    return (await primaryCheckoutDir(checkoutDir)) === checkoutDir;
  } catch {
    return false;
  }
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
