/**
 * Finds the store that keeps a repository's notes and overviews outside its checkout, lists the repositories that have
 * one, and reads and appends to the logs in it.
 */
import { mkdir, readdir, readFile } from "node:fs/promises";
import { join, relative, sep } from "node:path";
import { createMemoryStore, defaultRoot, ifMissing, isMemoryStore, isRecord, MemoryStoreError, writeAtomic, type Action, type Field, type Item, type Log } from "../plugin-kit.ts";
import { recordFileRead } from "./file-reads.ts";
import { GitCommandError, primaryCheckoutDir, repoStoreName } from "./git.ts";
import { RepoMapError, type StoreOptions } from "./types.ts";

// The leading dot keeps the record out of memory-store's listings
const CHECKOUT_RECORD_FILE = ".repo-map-checkout.json";
/** The extension of every log of notes and overviews. */
export const LOG_EXTENSION = ".jsonl";
const STORE_DIRECTORY_MODE = 0o700;
const CHECKOUT_RECORD_MODE = 0o600;

export interface ResolvedStore extends StoreOptions {
  /** Absolute. */
  directory: string;
  /** Why the repository's checkout could not be recorded in the store; absent when it is recorded. */
  recordFailure?: Error;
}

/** A repository whose checkout is recorded in a store. */
export interface KnownRepository {
  /** The store's name. */
  name: string;
  /** Absolute path of the primary checkout, as recorded. */
  checkoutDir: string;
  /** Whether `checkoutDir` still is the primary checkout of a git repository. */
  isAvailable: boolean;
}

/** The store of the repository `repositoryDir` is in, by default named after its primary checkout; records that checkout in it. */
export async function resolveStore(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<ResolvedStore> {
  const store = options.store ?? (await repoStoreName(repositoryDir));
  const directory = join(options.root ?? defaultRoot(), store);
  const recordFailure = await recordCheckout(repositoryDir, directory);
  return { store, root: options.root, directory, recordFailure };
}

/** Record the primary checkout of `repositoryDir` in the store `directory`; answers why when git or the file system refuses. */
async function recordCheckout(repositoryDir: string, directory: string): Promise<Error | undefined> {
  try {
    await writeCheckoutRecord(repositoryDir, directory);
    return undefined;
  } catch (error) {
    if (error instanceof GitCommandError || isFileSystemError(error)) return error;
    throw error;
  }
}

function isFileSystemError(error: unknown): error is NodeJS.ErrnoException {
  return error instanceof Error && typeof (error as NodeJS.ErrnoException).errno === "number";
}

async function writeCheckoutRecord(repositoryDir: string, directory: string): Promise<void> {
  const checkoutDir = await primaryCheckoutDir(repositoryDir);
  const recordFile = join(directory, CHECKOUT_RECORD_FILE);
  const recordedCheckoutDir = await readRecordedCheckoutDir(recordFile);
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
    return isRecord(value) && typeof value.checkoutDir === "string" ? value.checkoutDir : null;
  } catch {
    return null;
  }
}

/** Every known repository under the root (default memory-store's), sorted by name. */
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

/** Create the memory-store store of `store` when it is missing. */
export async function prepareStoreForAppend(store: ResolvedStore): Promise<void> {
  if (await isMemoryStore(store.directory)) return;
  await createMemoryStore(store.store, [], { root: store.root });
}

/** The names of the logs in and below `logsDirectory` of the store: their POSIX paths below it, without the extension. */
export async function storeLogNames(store: ResolvedStore, logsDirectory: string): Promise<string[]> {
  const directory = join(store.directory, logsDirectory);
  recordFileRead(directory);
  const entries = await ifMissing(readdir(directory, { recursive: true, withFileTypes: true }), []);
  const subdirectories = entries.filter((entry) => entry.isDirectory());
  for (const subdirectory of subdirectories) recordFileRead(join(subdirectory.parentPath, subdirectory.name));
  const logEntries = entries.filter((entry) => entry.isFile() && entry.name.endsWith(LOG_EXTENSION));
  return logEntries
    .map((entry) => relative(directory, join(entry.parentPath, entry.name)).split(sep).join("/"))
    .map((logPath) => logPath.slice(0, -LOG_EXTENSION.length));
}

/** The items of a store log, none for a missing file; throws `store_malformed` naming file and line for a damaged one. */
export function readStoreLog<F extends Record<string, Field>>(log: Log<F>): Promise<Item<F>[]> {
  recordFileRead(log.file);
  return refusingDamage(() => log.state());
}

/** `log.appendWith` on a log of `store`; throws `store_malformed` naming file and line for a damaged log and leaves it as it is. */
export async function appendToStoreLog<F extends Record<string, Field>>(
  store: ResolvedStore,
  log: Log<F>,
  decide: Parameters<Log<F>["appendWith"]>[0],
  by: string,
): Promise<Action[] | null> {
  await prepareStoreForAppend(store);
  return refusingDamage(() => log.appendWith(decide, by));
}

async function refusingDamage<T>(accessLog: () => Promise<T>): Promise<T> {
  try {
    return await accessLog();
  } catch (error) {
    const isDamagedLog = error instanceof MemoryStoreError && error.code === "corrupt";
    if (!isDamagedLog) throw error;
    throw new RepoMapError("store_malformed", error.message);
  }
}
