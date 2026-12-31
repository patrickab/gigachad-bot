// Cache of parsed session files for the service: a read answers the file as it is at the call and parses only what
// changed since the last one.
import { fileStats, hasGrown, isUnchanged, NEWLINE, readBytes, type FileStats } from "../../files";
import { parseEntries, parseSessionFileInSlices, type PiEntry, type PiSessionHeader } from "../sessionFile";

/** Counted in file size; parsed, a file takes up to 2.4 times its size in memory. */
const MAX_CACHED_FILE_BYTES = 256 * 1024 * 1024;
export const UNUSED_FILE_RELEASE_MS = 5 * 60_000;
/** Bytes compared before an append: enough that a file rewritten in place does not match by chance. */
const TAIL_BYTES = 1024;

/** A session file as read; shared between callers and deeply frozen. */
export type StoredSession = {
  readonly header: Readonly<PiSessionHeader>;
  /** In file order. */
  readonly entries: readonly PiEntry[];
  /** The size of the file up to the end of its last complete line. */
  readonly wholeLineBytes: number;
};

type CachedFile = StoredSession &
  FileStats & {
    /** The entries on complete lines; `entries` may hold one more, from a last line Pi may still be writing. */
    readonly wholeLineEntryCount: number;
    /** The last bytes before `wholeLineBytes`. */
    readonly tail: Buffer;
  };

export class SessionFileCache {
  readonly reads = { wholeFiles: 0, bytes: 0 };
  /** Least recently used first. */
  private readonly cachedFiles = new Map<string, CachedFile>();
  private readonly releaseTimers = new Map<string, ReturnType<typeof setTimeout>>();
  private readonly pendingReads = new Map<string, Promise<CachedFile>>();

  constructor(private readonly maxCachedFileBytes = MAX_CACHED_FILE_BYTES) {}

  /** The session file as it reads now; rejects `ENOENT` for a missing one, `invalid_input` for no session file. */
  read(file: string): Promise<StoredSession> {
    // Checks the file again after a running read: that one may have read it before the caller's own write.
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

  /** `known` with the lines appended since; `null` when the file was rewritten instead. */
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
    const { header, entries } = await parseSessionFileInSlices(bytes, deeplyFrozen);
    return cachedFile(stats, header, entries, bytes, 0);
  }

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

/** `bytes`: the file's content from `bytesStart` on, from before its last line break. */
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
