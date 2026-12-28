/**
 * Caches extractions on disk under the store directory, keyed by file content, language unit, analysis code and parser versions.
 *
 * - Never a source of truth: a damaged entry is a miss, a failing write is ignored
 * - Bounded: the least recently used entries are dropped, but none the running analysis used
 */
import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, utimesSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import type { Extraction } from "./extract.ts";
import { packageVersions } from "./grammars.ts";
import type { LanguageUnit } from "./languages/unit.ts";

export const CACHE_DIRECTORY = ".repo-map-cache";
const ENTRIES_DIRECTORY = "extractions-2";

const SHARD_KEY_DIGITS = 2;
const SHARD_COUNT = 16 ** SHARD_KEY_DIGITS;
// Generous, so that worktrees and older commits sharing a store keep each other's entries
export const MAX_ENTRIES_PER_SHARD = 64;
export const MAX_CACHE_ENTRIES = SHARD_COUNT * MAX_ENTRIES_PER_SHARD;

const EXTRACTION_OUTCOMES: ReadonlySet<string> = new Set<Extraction["outcome"]>(["ok", "errors", "failed"]);

export interface CacheLookup {
  key: string;
  extraction: Extraction | undefined;
}

export interface ExtractionCache {
  get(content: string, unit: LanguageUnit): CacheLookup;
  /** `key` comes from `get`. Returns `extraction`; never throws. */
  put(key: string, extraction: Extraction): Extraction;
}

/** A hash of the source files under `directory`, tests and fixtures aside. */
export function codeFingerprint(directory: string): string {
  const sourceFiles = readdirSync(directory, { recursive: true, encoding: "utf8" })
    .filter((path) => path.endsWith(".ts") && !path.endsWith(".test.ts") && !path.startsWith("fixtures"))
    .sort();
  const hash = createHash("sha256");
  for (const path of sourceFiles) hash.update(path).update("\0").update(readFileSync(join(directory, path))).update("\0");
  return hash.digest("hex");
}

// Taken as the modules load, so that a later edit of the sources is not credited to the code already running
const ANALYSIS_FINGERPRINT = codeFingerprint(import.meta.dirname);

export function openExtractionCache(storeDirectory: string | null, fingerprint = ANALYSIS_FINGERPRINT): ExtractionCache {
  if (storeDirectory === null) return { get: () => ({ key: "", extraction: undefined }), put: (_key, extraction) => extraction };
  return new DirectoryExtractionCache(storeDirectory, fingerprint);
}

export function cacheEntriesDirectory(storeDirectory: string): string {
  return join(storeDirectory, CACHE_DIRECTORY, ENTRIES_DIRECTORY);
}

export function cacheEntryPath(storeDirectory: string, content: string, unit: LanguageUnit): string {
  return entryPathOf(storeDirectory, cacheKey(content, unit, ANALYSIS_FINGERPRINT));
}

function entryPathOf(storeDirectory: string, key: string): string {
  return join(cacheEntriesDirectory(storeDirectory), key.slice(0, SHARD_KEY_DIGITS), `${key}.json`);
}

class DirectoryExtractionCache implements ExtractionCache {
  /** Never trimmed while this analysis runs. */
  private readonly usedFiles = new Set<string>();
  private readonly shardCounts = new Map<string, ShardCount>();

  constructor(
    private readonly storeDirectory: string,
    private readonly fingerprint: string,
  ) {}

  get(content: string, unit: LanguageUnit): CacheLookup {
    const key = cacheKey(content, unit, this.fingerprint);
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
    const countBefore = this.shardCounts.get(shardDirectory) ?? countOrCreateShard(shardDirectory);
    if (!writeAtomically(file, JSON.stringify(extraction))) {
      this.shardCounts.delete(shardDirectory); // a vanished shard is created again at the next write
      return extraction;
    }
    // An overwritten entry counts twice: the counts only decide when to list the shard again
    const count = { ...countBefore, fileCount: countBefore.fileCount + 1 };
    const isOverBound = count.fileCount > MAX_ENTRIES_PER_SHARD;
    // A shard full of this analysis's own entries has nothing to trim, so it is not listed again
    const isTrimmable = isOverBound && count.trimmableFileCount > 0;
    this.shardCounts.set(shardDirectory, isTrimmable ? trimShard(shardDirectory, this.usedFiles) : count);
    return extraction;
  }
}

let versionsKeyPart: string | undefined;

function cacheKey(content: string, unit: LanguageUnit, fingerprint: string): string {
  if (versionsKeyPart === undefined) {
    const { runtime, grammars } = packageVersions();
    versionsKeyPart = JSON.stringify([runtime, grammars]);
  }
  const unitKeyPart = JSON.stringify([unit.id, unit.grammar, fingerprint]);
  return createHash("sha256").update(versionsKeyPart).update(unitKeyPart).update("\0").update(content).digest("hex");
}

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

/** `trimmableFileCount`: the files the running analysis did not use. */
interface ShardCount {
  fileCount: number;
  trimmableFileCount: number;
}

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
 * Removes the least recently used files beyond the shard's bound, sparing `usedFiles`.
 *
 * Returns the count afterwards; the bound if the shard cannot be listed, so that the next write tries again.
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

/** Returns whether the file was written; a reader never sees it half-written. */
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

function ignoreFailure(operation: () => void): void {
  try {
    operation();
  } catch {
    // An unwritable or vanished cache directory only costs parsing again
  }
}
