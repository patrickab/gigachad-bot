/**
 * The parse cache: extractions (./extract.ts) kept under `<storeDirectory>/.repo-map-cache/` and keyed by content.
 *
 * - Layout: one file per entry, `extractions-2/<first two hex digits of the key>/<key>.json`; 256 shard directories
 *   - A lookup reads only its own entry, so a read of a few paths costs a few small file reads however full the cache
 *   - The directory name carries the layout's format: a cache of another format (the former single
 *     `extractions.json`, removed at the first write) is never read
 * - Checkpoint: every new extraction is written on the calling thread as soon as it is back, whether parsed there or
 *   on a parse worker (./pool.ts). A kill (SIGKILL, no handler runs) loses at most the extractions in progress: one on
 *   the calling thread, else the files the workers hold, at most `REPO_MAP_PARSE_WORKERS` x `FILES_HELD_PER_WORKER`
 *   (4); it leaves at most one temporary file
 * - Cost of a checkpoint: the key comes from the lookup (`get` answers it, `put` takes it), so content is hashed once;
 *   a put is one write and one rename. A shard is listed once per analysis (created if missing) and counted in memory
 *   from then on; it is listed again only to trim it, when a write takes it above the bound and it holds files this
 *   analysis did not use, so a shard over its bound by the analysis's own entries alone is never listed again. Measured (bun 1.4.5, tmpfs, 3 KB entry):
 *   a lookup's key 0.02 ms, a put 0.01 ms, against 2 to 6 ms to extract the file
 * - Key: sha256 over the content, the unit's id, grammar and version, `CORE_EXTRACTION_VERSION` and the installed
 *   versions of the runtime and grammar packages; an entry of another key is never hit and ages out of the bound
 * - Bound: `MAX_ENTRIES_PER_SHARD` files per shard, `MAX_CACHE_ENTRIES` in all (about 2.4 KB per entry)
 *   - Recency is a file's modification time: a write sets it, a hit touches it
 *   - A write that takes its shard's count above the bound trims the shard to it, the least recently used files
 *     (stray temporary files included) first
 *   - Entries the running analysis used are never trimmed, so a read never drops its own entries; a shard exceeds
 *     its bound by them, and by what other processes wrote to it since this analysis counted it, until a later write
 *     to the shard trims it
 * - Never a source of truth: a missing, damaged or foreign entry is a miss, and a failing read, write, touch or trim is
 *   ignored. Deleting the directory changes no result
 * - Concurrent processes: an entry is written to a temporary file and renamed, so a reader never sees a half-written
 *   one; a write or touch lost to another process's trim is acceptable
 * - `storeDirectory` null: nothing is read or written
 * - An extraction is opaque JSON here; only its outer shape is checked
 */
import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, utimesSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { Extraction } from "./extract.ts";
import { packageVersions } from "./grammars.ts";
import type { LanguageUnit } from "./languages/unit.ts";

/** Bump whenever the generic layer (./extract.ts) changes what an extraction holds. */
export const CORE_EXTRACTION_VERSION = 2;

export const CACHE_DIRECTORY = ".repo-map-cache";
/** Bump the number when the layout of an entry changes; a directory of another format is never read. */
const ENTRIES_DIRECTORY = "extractions-2";
const LEGACY_CACHE_FILE = "extractions.json";

const SHARD_KEY_DIGITS = 2;
const SHARD_COUNT = 16 ** SHARD_KEY_DIGITS;
/**
 * Far above one shard's share of a large read (6,646 entries spread over 256 shards are 26 per shard on average),
 * so a few versions of a large repository, as worktrees and older commits share a store, keep each other's entries.
 */
export const MAX_ENTRIES_PER_SHARD = 64;
export const MAX_CACHE_ENTRIES = SHARD_COUNT * MAX_ENTRIES_PER_SHARD;

const EXTRACTION_OUTCOMES: ReadonlySet<string> = new Set<Extraction["outcome"]>(["ok", "errors", "failed"]);

/** What a lookup found: the entry's key, and its extraction when the cache holds one. */
export interface CacheLookup {
  key: string;
  extraction: Extraction | undefined;
}

export interface ExtractionCache {
  /** Look up the extraction of `content` read by `unit`. */
  get(content: string, unit: LanguageUnit): CacheLookup;
  /** Write `extraction` under `key` (from `get`) at once; answers it. Never throws. */
  put(key: string, extraction: Extraction): Extraction;
}

export function openExtractionCache(storeDirectory: string | null): ExtractionCache {
  if (storeDirectory === null) return { get: () => ({ key: "", extraction: undefined }), put: (_key, extraction) => extraction };
  return new DirectoryExtractionCache(storeDirectory);
}

/** The directory holding every entry of the cache; the name is kept for the tests of other directories that check it. */
export function cacheFilePath(storeDirectory: string): string {
  return join(storeDirectory, CACHE_DIRECTORY, ENTRIES_DIRECTORY);
}

/** The file holding the entry of `content` read by `unit`, whether or not it exists. */
export function cacheEntryPath(storeDirectory: string, content: string, unit: LanguageUnit): string {
  return entryPathOf(storeDirectory, cacheKey(content, unit));
}

function entryPathOf(storeDirectory: string, key: string): string {
  return join(cacheFilePath(storeDirectory), key.slice(0, SHARD_KEY_DIGITS), `${key}.json`);
}

class DirectoryExtractionCache implements ExtractionCache {
  /** Entry files this analysis read or wrote: never trimmed while it runs. */
  private readonly usedFiles = new Set<string>();
  /** Per shard directory this analysis wrote to: its files as last listed plus this analysis's writes since. */
  private readonly shardCounts = new Map<string, ShardCount>();
  private hasRemovedLegacyFile = false;

  constructor(private readonly storeDirectory: string) {}

  get(content: string, unit: LanguageUnit): CacheLookup {
    const key = cacheKey(content, unit);
    const file = entryPathOf(this.storeDirectory, key);
    const extraction = readExtraction(file);
    if (extraction !== undefined) {
      this.usedFiles.add(file);
      markUsed(file);
    }
    return { key, extraction };
  }

  put(key: string, extraction: Extraction): Extraction {
    const file = entryPathOf(this.storeDirectory, key);
    const shardDirectory = dirname(file);
    this.usedFiles.add(file);
    this.removeLegacyFileOnce();
    const countBefore = this.shardCounts.get(shardDirectory) ?? countOrCreateShard(shardDirectory);
    if (!writeAtomically(file, JSON.stringify(extraction))) {
      this.shardCounts.delete(shardDirectory); // a vanished shard is created again at the next write
      return extraction;
    }
    // An overwritten entry counts twice; the counts only decide when to list the shard again
    const count = { ...countBefore, fileCount: countBefore.fileCount + 1 };
    const isOverBound = count.fileCount > MAX_ENTRIES_PER_SHARD;
    // A shard over its bound by this analysis's own entries alone holds nothing to trim: no listing until it may
    const isTrimmable = isOverBound && count.trimmableFileCount > 0;
    this.shardCounts.set(shardDirectory, isTrimmable ? trimShard(shardDirectory, this.usedFiles) : count);
    return extraction;
  }

  private removeLegacyFileOnce(): void {
    if (this.hasRemovedLegacyFile) return;
    this.hasRemovedLegacyFile = true;
    ignoreFailure(() => rmSync(join(this.storeDirectory, CACHE_DIRECTORY, LEGACY_CACHE_FILE), { force: true }));
  }
}

/** The key's part common to every entry; installed package versions do not change while a process runs. */
let versionsKeyPart: string | undefined;

function cacheKey(content: string, unit: LanguageUnit): string {
  if (versionsKeyPart === undefined) {
    const { runtime, grammars } = packageVersions();
    versionsKeyPart = JSON.stringify([CORE_EXTRACTION_VERSION, runtime, grammars]);
  }
  const unitKeyPart = JSON.stringify([unit.id, unit.grammar, unit.version]);
  return createHash("sha256").update(versionsKeyPart).update(unitKeyPart).update("\0").update(content).digest("hex");
}

/** The extraction stored in `file`; none when it is missing, unreadable or damaged. */
function readExtraction(file: string): Extraction | undefined {
  let parsed: unknown;
  try {
    parsed = JSON.parse(readFileSync(file, "utf8"));
  } catch {
    return undefined;
  }
  return isExtraction(parsed) ? parsed : undefined;
}

function isExtraction(value: unknown): value is Extraction {
  if (typeof value !== "object" || value === null) return false;
  const extraction = value as Partial<Record<keyof Extraction, unknown>>;
  const hasKnownOutcome = typeof extraction.outcome === "string" && EXTRACTION_OUTCOMES.has(extraction.outcome);
  return hasKnownOutcome && Array.isArray(extraction.definitions) && Array.isArray(extraction.imports);
}

function markUsed(file: string): void {
  const now = new Date();
  ignoreFailure(() => utimesSync(file, now, now));
}

/** A shard's files, and how many of them the running analysis did not use (only those may be trimmed). */
interface ShardCount {
  fileCount: number;
  trimmableFileCount: number;
}

/** The shard's count, creating it when missing; every file counts as trimmable until a trim tells them apart. */
function countOrCreateShard(shardDirectory: string): ShardCount {
  let fileCount = 0;
  try {
    fileCount = readdirSync(shardDirectory).length;
  } catch {
    ignoreFailure(() => mkdirSync(shardDirectory, { recursive: true }));
  }
  return { fileCount, trimmableFileCount: fileCount };
}

/**
 * Remove the least recently used files of the shard beyond its bound, sparing `usedFiles`.
 *
 * Answers the shard's count after; the bound when the shard cannot be listed, so the next write tries again.
 */
function trimShard(shardDirectory: string, usedFiles: ReadonlySet<string>): ShardCount {
  let files: string[];
  try {
    files = readdirSync(shardDirectory).map((name) => join(shardDirectory, name));
  } catch {
    return { fileCount: MAX_ENTRIES_PER_SHARD, trimmableFileCount: MAX_ENTRIES_PER_SHARD };
  }
  const unusedFiles = files.filter((file) => !usedFiles.has(file));
  const excessCount = files.length - MAX_ENTRIES_PER_SHARD;
  if (excessCount <= 0) return { fileCount: files.length, trimmableFileCount: unusedFiles.length };
  const leastRecentlyUsedFirst = unusedFiles
    .map((file) => ({ file, usedAtMs: statSync(file, { throwIfNoEntry: false })?.mtimeMs ?? 0 }))
    .sort((left, right) => left.usedAtMs - right.usedAtMs);
  const removedFiles = leastRecentlyUsedFirst.slice(0, excessCount);
  for (const { file } of removedFiles) ignoreFailure(() => rmSync(file, { force: true }));
  return { fileCount: files.length - removedFiles.length, trimmableFileCount: unusedFiles.length - removedFiles.length };
}

/** Write via a temporary file and a rename; a failure leaves the cache as it was. Answers whether it was written. */
function writeAtomically(file: string, text: string): boolean {
  const temporaryFile = `${file}.${randomUUID()}.tmp`;
  try {
    writeFileSync(temporaryFile, text);
    renameSync(temporaryFile, file);
    return true;
  } catch {
    ignoreFailure(() => rmSync(temporaryFile, { force: true }));
    return false;
  }
}

/** Run a cache operation whose failure must never fail an analysis: the cache is no source of truth. */
function ignoreFailure(operation: () => void): void {
  try {
    operation();
  } catch {
    // An unwritable or vanished cache directory only costs parsing again
  }
}
