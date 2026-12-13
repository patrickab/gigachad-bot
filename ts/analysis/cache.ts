/**
 * The parse cache: extractions (./extract.ts) kept under `<storeDirectory>/.repo-map-cache/` and keyed by content.
 *
 * - One file, `extractions.json`, read once when a cache opens and written at most once when it saves: a warm read of
 *   a whole repository costs one cache file read however many files it analyses
 * - Key: sha256 over the content, the unit's id, grammar and version, `CORE_EXTRACTION_VERSION` and the installed
 *   versions of the runtime and grammar packages; an entry of another key is never hit and ages out of the bound
 * - Bounded by `MAX_CACHE_ENTRIES`; what goes first is the least recently saved: a save puts the entries its analysis
 *   used last, so the entries no recent analysis used are dropped first. A pure hit writes nothing, so its use
 *   counts only at the next save
 * - Never a source of truth: a missing, damaged or foreign file is an empty cache, a damaged entry a miss, and a failing
 *   read or write is ignored. Deleting the directory changes no result
 * - A save writes a temporary file and renames it, so concurrent readers never see a half-written cache; an update
 *   lost between two concurrent saves is acceptable
 * - `storeDirectory` null: nothing is read or written
 * - An extraction is opaque JSON here; only its outer shape is checked
 */
import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { Extraction } from "./extract.ts";
import { packageVersions } from "./grammars.ts";
import type { LanguageUnit } from "./languages/unit.ts";

/** Bump whenever the generic layer (./extract.ts) changes what an extraction holds. */
export const CORE_EXTRACTION_VERSION = 2;

/**
 * Room for a few versions of a repository of some thousand files, since worktrees and older commits share a store;
 * the whole file is read at every analysis, so a larger bound slows every warm read.
 */
export const MAX_CACHE_ENTRIES = 5_000;

export const CACHE_DIRECTORY = ".repo-map-cache";
const CACHE_FILE = "extractions.json";
/** Bump when the layout of the cache file changes; a file of another format is an empty cache. */
const CACHE_FORMAT = 1;

const EXTRACTION_OUTCOMES: ReadonlySet<string> = new Set<Extraction["outcome"]>(["ok", "errors", "failed"]);

type CacheEntry = [key: string, extraction: Extraction];

/** The cache file: entries from least to most recently saved. */
interface CacheFile {
  format: typeof CACHE_FORMAT;
  entries: CacheEntry[];
}

export interface ExtractionCache {
  /** The cached extraction of `content` read by `unit`, if any. */
  get(content: string, unit: LanguageUnit): Extraction | undefined;
  /** Remember `extraction` for the next save; answers it. */
  put(content: string, unit: LanguageUnit, extraction: Extraction): Extraction;
  /** Write the cache when a `put` added an entry; never throws. */
  save(): void;
}

export function cacheFilePath(storeDirectory: string): string {
  return join(storeDirectory, CACHE_DIRECTORY, CACHE_FILE);
}

export function openExtractionCache(storeDirectory: string | null): ExtractionCache {
  if (storeDirectory === null) return { get: () => undefined, put: (_content, _unit, extraction) => extraction, save: () => {} };
  return new FileExtractionCache(cacheFilePath(storeDirectory));
}

class FileExtractionCache implements ExtractionCache {
  private readonly stored: Map<string, Extraction>;
  private readonly used = new Map<string, Extraction>();
  private readonly versionsKeyPart: string;
  private hasNewEntries = false;

  constructor(private readonly file: string) {
    this.stored = new Map(readEntries(file));
    const { runtime, grammars } = packageVersions();
    this.versionsKeyPart = JSON.stringify([CORE_EXTRACTION_VERSION, runtime, grammars]);
  }

  get(content: string, unit: LanguageUnit): Extraction | undefined {
    const key = this.keyOf(content, unit);
    const extraction = this.stored.get(key);
    if (extraction !== undefined) this.used.set(key, extraction);
    return extraction;
  }

  put(content: string, unit: LanguageUnit, extraction: Extraction): Extraction {
    this.used.set(this.keyOf(content, unit), extraction);
    this.hasNewEntries = true;
    return extraction;
  }

  save(): void {
    if (!this.hasNewEntries) return;
    const unusedEntries = [...this.stored].filter(([key]) => !this.used.has(key));
    const entries = [...unusedEntries, ...this.used].slice(-MAX_CACHE_ENTRIES);
    writeAtomically(this.file, JSON.stringify({ format: CACHE_FORMAT, entries } satisfies CacheFile));
  }

  private keyOf(content: string, unit: LanguageUnit): string {
    const unitKeyPart = JSON.stringify([unit.id, unit.grammar, unit.version]);
    return createHash("sha256").update(this.versionsKeyPart).update(unitKeyPart).update("\0").update(content).digest("hex");
  }
}

/** The valid entries of the cache file; none when it is missing, unreadable or of another format. */
function readEntries(file: string): CacheEntry[] {
  let parsed: unknown;
  try {
    parsed = JSON.parse(readFileSync(file, "utf8"));
  } catch {
    return [];
  }
  if (!isCacheFile(parsed)) return [];
  return parsed.entries.filter(isCacheEntry);
}

function isCacheFile(value: unknown): value is { format: number; entries: unknown[] } {
  if (typeof value !== "object" || value === null) return false;
  const file = value as Partial<Record<keyof CacheFile, unknown>>;
  return file.format === CACHE_FORMAT && Array.isArray(file.entries);
}

function isCacheEntry(value: unknown): value is CacheEntry {
  if (!Array.isArray(value) || value.length !== 2 || typeof value[0] !== "string") return false;
  return isExtraction(value[1]);
}

function isExtraction(value: unknown): value is Extraction {
  if (typeof value !== "object" || value === null) return false;
  const extraction = value as Partial<Record<keyof Extraction, unknown>>;
  const hasKnownOutcome = typeof extraction.outcome === "string" && EXTRACTION_OUTCOMES.has(extraction.outcome);
  return hasKnownOutcome && Array.isArray(extraction.definitions) && Array.isArray(extraction.imports);
}

/** Write via a temporary file and a rename; a failure leaves the cache as it was. */
function writeAtomically(file: string, text: string): void {
  const temporaryFile = `${file}.${randomUUID()}.tmp`;
  try {
    mkdirSync(dirname(file), { recursive: true });
    writeFileSync(temporaryFile, text);
    renameSync(temporaryFile, file);
  } catch {
    removeLeftover(temporaryFile);
  }
}

/** Remove what a failed write left; when even that fails, the cache directory is beyond repair by this process. */
function removeLeftover(temporaryFile: string): void {
  try {
    rmSync(temporaryFile, { force: true });
  } catch {
    // A directory that cannot be written must never fail an analysis
  }
}
