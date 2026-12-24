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
 * - `prepareStoreForAppend`: every writer calls it before its first append; creates the memory-store store when it is
 *   missing, and takes the lock all stores of the root share only then
 * - `readStoreLog`: the one read of a store log; memory-store's strict read checks every terminated line and throws
 *   `corrupt` for a damaged one (git conflict markers included), which this read turns into `store_malformed`
 *   naming the file and the line; any other error passes unchanged, and the read never writes the file
 *   - The unterminated last line (an append in flight or torn by a crash) is ignored by memory-store's read
 * - Consumes memory-store (`Log`, `MemoryStoreError`, `createMemoryStore`, `defaultRoot`, `ifMissing`,
 *   `isMemoryStore`, `writeAtomic`) and ts/git.ts
 *   (repository name, primary checkout); used by ts/pages/overviews.ts, the notes logs and the viewer
 */
import { mkdir, readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { createMemoryStore, defaultRoot, ifMissing, isMemoryStore, MemoryStoreError, writeAtomic, type Field, type Item, type Log } from "../plugin-kit.ts";
import { primaryCheckoutDir, repoStoreName } from "./git.ts";
import { RepoMapError, type StoreOptions } from "./types.ts";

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
  if (await isMemoryStore(store.directory)) return;
  await createMemoryStore(store.store, [], { root: store.root });
}

/** The items of a store log after memory-store's check of every line; a missing file has none. */
export async function readStoreLog<F extends Record<string, Field>>(log: Log<F>): Promise<Item<F>[]> {
  try {
    return await log.state();
  } catch (error) {
    const isDamagedLog = error instanceof MemoryStoreError && error.code === "corrupt";
    if (!isDamagedLog) throw error;
    throw new RepoMapError("store_malformed", error.message); // names the file and the line
  }
}

function isJsonObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
