// The service's one cache of parsed session files: every read path that needs a stored session's entries reads here.
// - Each read stats the file at its own call, so it answers the file at least as new as the call, also right after a
//   write or an append by another process. An unchanged file (inode, size, mtime, as `catalogue.ts` compares them) is
//   neither read nor parsed; one that grew is read and parsed from the end of its last complete line on; one shrunk,
//   replaced or rewritten is read whole. An append must follow the very bytes that ended the parsed part
//   (`tail`), so a file rewritten in place and grown is not taken for one
// - Entries are kept in file order, never as a branch: a rewind or another branch is an append like any other, and
//   `activeBranch` of the entries answers it
// - A last line without a newline is answered when it is a whole entry, as `parseSessionFile` answers it, but parsed
//   again at the next read: Pi may still be writing it
// - Reads of one file run one after another: concurrent ones share the first one's read, yet each checks the file for
//   itself. Joining a running read instead would answer a caller that just wrote the file its content before the write
// - What it answers is shared and deeply frozen: changing it throws. A later read never changes an earlier answer
// - Memory: bounded by `MAX_CACHED_FILE_BYTES`; a file no read asked for in `UNUSED_FILE_RELEASE_MS` is released
// Held by `sessions.ts` (`sessionFiles`), used by its operation groups and `liveSession.ts`. `search.ts` reads
// and parses files itself, never through here, so a search over every file does not fill the cache. The catalogue keeps
// its own index: it covers every file, persists, and keeps facts instead of entries; both share the change checks of
// `../files.ts`.
import { fileStats, hasGrown, isUnchanged, NEWLINE, readBytes, type FileStats } from "../files";
import { parseEntries, parseSessionFile, type PiEntry, type PiSessionHeader } from "../sessionFile";

/**
 * The sizes of the cached files summed, least recently used out first; a larger file is parsed at every read.
 * - Room for the few largest sessions in use at once (40 to 90 MB each) beside many usual ones
 * - Costs up to about 600 MB of memory: a parsed 105 MB file took 1.3 to 2.4 times its size (process RSS), the most
 *   with text beyond Latin-1, which takes two bytes per character
 */
export const MAX_CACHED_FILE_BYTES = 256 * 1024 * 1024;
/** How long a file stays cached after its last read; reading one anew costs little (285 ms for 100 MB). */
export const UNUSED_FILE_RELEASE_MS = 5 * 60_000;
/** Bytes before an append that must be unchanged: more than a line's end, so another content does not match by chance. */
const TAIL_BYTES = 1024;

/** A session file as read; shared between callers and frozen. */
export type StoredSession = {
  readonly header: Readonly<PiSessionHeader>;
  /** In file order. */
  readonly entries: readonly PiEntry[];
  /** The file's bytes up to the end of its last complete line. */
  readonly wholeLineBytes: number;
};

type CachedFile = StoredSession &
  FileStats & {
    /** The entries on complete lines; one more entry is the unterminated last line's. */
    readonly wholeLineEntryCount: number;
    /** The last bytes before `wholeLineBytes`. */
    readonly tail: Buffer;
  };

export class SessionFileCache {
  /** Whole-file reads, and the bytes of all reads, since the cache was made. */
  readonly reads = { wholeFiles: 0, bytes: 0 };
  /** Least recently used first. */
  private readonly cachedFiles = new Map<string, CachedFile>();
  private readonly releaseTimers = new Map<string, ReturnType<typeof setTimeout>>();
  private readonly pendingReads = new Map<string, Promise<CachedFile>>();

  constructor(private readonly maxCachedFileBytes = MAX_CACHED_FILE_BYTES) {}

  /** The session file as it reads now; rejects `ENOENT` for a missing one, `invalid_input` for no session file. */
  read(file: string): Promise<StoredSession> {
    const earlierRead = this.pendingReads.get(file)?.catch(() => undefined) ?? Promise.resolve(undefined);
    const read = earlierRead.then((earlier) => this.readCurrent(file, earlier ?? this.cachedFiles.get(file)));
    this.pendingReads.set(file, read);
    const settled = () => {
      if (this.pendingReads.get(file) === read) this.pendingReads.delete(file);
    };
    read.then(settled, settled);
    return read;
  }

  /** Frees what is kept of `file`. */
  forget(file: string): void {
    clearTimeout(this.releaseTimers.get(file));
    this.releaseTimers.delete(file);
    this.cachedFiles.delete(file);
  }

  private async readCurrent(file: string, known: CachedFile | undefined): Promise<CachedFile> {
    const stats = await fileStats(file);
    if (known !== undefined && stats !== null && isUnchanged(known, stats)) {
      this.keep(file, known);
      return known;
    }
    this.forget(file);
    if (stats === null) throw missingFileError(file);
    const appended = known !== undefined && hasGrown(known, stats) ? await this.readAppended(file, known, stats) : null;
    const current = appended ?? (await this.readWhole(file, stats));
    this.keep(file, current);
    return current;
  }

  /** `known` with the lines appended since; `null` when the bytes before them are not those `known` ended with. */
  private async readAppended(file: string, known: CachedFile, stats: FileStats): Promise<CachedFile | null> {
    const { tail } = known;
    const bytes = await readBytes(file, known.wholeLineBytes - tail.length, stats.size);
    this.reads.bytes += bytes.length;
    const isAppendedToKnown = tail.length > 0 && tail.equals(bytes.subarray(0, tail.length));
    if (!isAppendedToKnown) return null;

    const appendedEntries = parseEntries(bytes.subarray(tail.length));
    const entries = [...known.entries.slice(0, known.wholeLineEntryCount), ...deeplyFrozen(appendedEntries)];
    return cachedFile(stats, known.header, entries, bytes, known.wholeLineBytes - tail.length);
  }

  private async readWhole(file: string, stats: FileStats): Promise<CachedFile> {
    const bytes = await readBytes(file, 0, stats.size);
    this.reads.wholeFiles += 1;
    this.reads.bytes += bytes.length;
    const { header, entries } = deeplyFrozen(parseSessionFile(bytes));
    return cachedFile(stats, header, entries, bytes, 0);
  }

  /** Keeps `cached` as the most recently used file and drops the least recently used ones beyond the bound. */
  private keep(file: string, cached: CachedFile): void {
    this.forget(file);
    this.cachedFiles.set(file, cached);
    const releaseTimer = setTimeout(() => this.forget(file), UNUSED_FILE_RELEASE_MS);
    releaseTimer.unref();
    this.releaseTimers.set(file, releaseTimer);
    let cachedBytes = [...this.cachedFiles.values()].reduce((sum, { size }) => sum + size, 0);
    for (const [leastRecentlyUsed, { size }] of this.cachedFiles) {
      if (cachedBytes <= this.maxCachedFileBytes) return;
      this.forget(leastRecentlyUsed);
      cachedBytes -= size;
    }
  }
}

/** The file of `entries` whose bytes from `bytesStart` (a line start or within the known part) on are `bytes`. */
function cachedFile(
  stats: FileStats,
  header: PiSessionHeader,
  entries: readonly PiEntry[],
  bytes: Buffer,
  bytesStart: number,
): CachedFile {
  const wholeLineEnd = bytes.lastIndexOf(NEWLINE) + 1;
  const unterminatedEntryCount = parseEntries(bytes.subarray(wholeLineEnd)).length;
  return Object.freeze({
    ...stats,
    header,
    entries: Object.freeze(entries),
    wholeLineBytes: bytesStart + wholeLineEnd,
    wholeLineEntryCount: entries.length - unterminatedEntryCount,
    // A copy: a view would keep the whole file's bytes in memory.
    tail: Buffer.from(bytes.subarray(Math.max(0, wholeLineEnd - TAIL_BYTES), wholeLineEnd)),
  });
}

function deeplyFrozen<Value>(value: Value): Value {
  if (typeof value !== "object" || value === null) return value;
  for (const child of Object.values(value)) deeplyFrozen(child);
  return Object.freeze(value);
}

function missingFileError(file: string): Error {
  return Object.assign(new Error(`ENOENT: no such file or directory, open '${file}'`), { code: "ENOENT" });
}
