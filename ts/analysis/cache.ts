/**
 * The parse cache: extractions (./extract.ts) kept under `<storeDirectory>/.repo-map-cache/` and keyed by content.
 *
 * - Layout: one file per entry, `extractions-2/<first two hex digits of the key>/<key>.json`; 256 shard directories
 *   - A lookup reads only its own entry, so a read of a few paths costs a few small file reads however full the cache
 *   - The directory name carries the layout's format: a cache of another format (the former single
 *     `extractions.json`, removed at the first write) is never read
 * - Checkpoint: every new extraction is written as soon as it is parsed, before the next file is analysed. A kill
 *   (SIGKILL, no handler runs) loses at most the extraction being parsed and leaves at most one temporary file
 * - Key: sha256 over the content, the unit's id, grammar and version, `CORE_EXTRACTION_VERSION` and the installed
 *   versions of the runtime and grammar packages; an entry of another key is never hit and ages out of the bound
 * - Bound: `MAX_ENTRIES_PER_SHARD` files per shard, `MAX_CACHE_ENTRIES` in all (about 2.4 KB per entry)
 *   - Recency is a file's modification time: a write sets it, a hit touches it
 *   - A write trims its shard to the bound, the least recently used files (stray temporary files included) first
 *   - Entries the running analysis used are never trimmed, so a read never drops its own entries; a shard exceeds
 *     its bound only by them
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

export interface ExtractionCache {
  /** The cached extraction of `content` read by `unit`, if any. */
  get(content: string, unit: LanguageUnit): Extraction | undefined;
  /** Write `extraction` to the cache at once; answers it. Never throws. */
  put(content: string, unit: LanguageUnit, extraction: Extraction): Extraction;
}

export function openExtractionCache(storeDirectory: string | null): ExtractionCache {
  if (storeDirectory === null) return { get: () => undefined, put: (_content, _unit, extraction) => extraction };
  return new DirectoryExtractionCache(storeDirectory);
}

/** The directory holding every entry of the cache; the name is kept for the tests of other directories that check it. */
export function cacheFilePath(storeDirectory: string): string {
  return join(storeDirectory, CACHE_DIRECTORY, ENTRIES_DIRECTORY);
}

/** The file holding the entry of `content` read by `unit`, whether or not it exists. */
export function cacheEntryPath(storeDirectory: string, content: string, unit: LanguageUnit): string {
  const key = cacheKey(content, unit);
  return join(cacheFilePath(storeDirectory), key.slice(0, SHARD_KEY_DIGITS), `${key}.json`);
}

class DirectoryExtractionCache implements ExtractionCache {
  /** Entry files this analysis read or wrote: never trimmed while it runs. */
  private readonly usedFiles = new Set<string>();
  private hasRemovedLegacyFile = false;

  constructor(private readonly storeDirectory: string) {}

  get(content: string, unit: LanguageUnit): Extraction | undefined {
    const file = cacheEntryPath(this.storeDirectory, content, unit);
    const extraction = readExtraction(file);
    if (extraction === undefined) return undefined;
    this.usedFiles.add(file);
    markUsed(file);
    return extraction;
  }

  put(content: string, unit: LanguageUnit, extraction: Extraction): Extraction {
    const file = cacheEntryPath(this.storeDirectory, content, unit);
    this.usedFiles.add(file);
    this.removeLegacyFileOnce();
    writeAtomically(file, JSON.stringify(extraction));
    trimShard(dirname(file), this.usedFiles);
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

/** Remove the least recently used files of the shard beyond its bound, sparing `usedFiles`. */
function trimShard(shardDirectory: string, usedFiles: ReadonlySet<string>): void {
  ignoreFailure(() => {
    const files = readdirSync(shardDirectory).map((name) => join(shardDirectory, name));
    const excessCount = files.length - MAX_ENTRIES_PER_SHARD;
    if (excessCount <= 0) return;
    const leastRecentlyUsedFirst = files
      .filter((file) => !usedFiles.has(file))
      .map((file) => ({ file, usedAtMs: statSync(file, { throwIfNoEntry: false })?.mtimeMs ?? 0 }))
      .sort((left, right) => left.usedAtMs - right.usedAtMs);
    for (const { file } of leastRecentlyUsedFirst.slice(0, excessCount)) rmSync(file, { force: true });
  });
}

/** Write via a temporary file and a rename; a failure leaves the cache as it was. */
function writeAtomically(file: string, text: string): void {
  const temporaryFile = `${file}.${randomUUID()}.tmp`;
  try {
    mkdirSync(dirname(file), { recursive: true });
    writeFileSync(temporaryFile, text);
    renameSync(temporaryFile, file);
  } catch {
    ignoreFailure(() => rmSync(temporaryFile, { force: true }));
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
