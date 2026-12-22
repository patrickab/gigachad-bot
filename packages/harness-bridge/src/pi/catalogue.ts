// Session catalogue: the one place that maps a Pi `SessionId` to its session file and answers what each session file
// below `<agentDir>/sessions` alone tells (contracts `pi-engine-seams` "Catalogue", `pi-engine-internals`).
// - Every `*.jsonl` file whose first line is a Pi session header is a session, also one a terminal Pi started; any
//   other file is skipped (and not read again while unchanged). A header-only file is a session
// - Incremental: each look stats every file and reads only what changed. Pi only appends, so a file that grew (same
//   inode, not smaller) is read from the end of its last complete line; a file shrunk, replaced or rewritten in place
//   (same size, new mtime) is read whole, and so is a grown file whose appended entries do not chain onto the leaf
//   scanned so far (the leaf moved: a rewind, Pi's tree navigation). Only lines ending in a newline are scanned: a
//   line Pi is still writing is read once it is complete
// - The index (per file: inode, size, mtime, scanned bytes and the scan's facts) is kept in memory and persisted to
//   `<stateDir>/catalogue-index.json`, so a new process reads only files changed since. An index of another version or
//   another sessions directory is discarded and rebuilt
// - Facts are read along the active branch (the path from the root to the leaf, the file's last entry line, linked
//   by `parentId`), so entries of an abandoned branch never show. A file whose entries name no parent at all is read
//   in file order instead: Pi's `getBranch` follows `parentId` only (it chains such a file just when migrating a
//   version 1 file), so this is the catalogue's own fallback, to still show facts for a hand-made unlinked file.
//   Title = latest `session_info` name, a blank one (Pi's way to clear a name) counting as none, else the first
//   line of the first user message; model / thinking = latest change entries; updatedAt = the timestamp of the last
//   entry that is conversation activity. Upkeep entries (`usage`: Pi's cache warmer appends them for up to 30
//   minutes after a run) never move it, also when they are all a grown file appended
// - Last turn: a user message or a turn marker (`harness-bridge.turn`) starts one; the last assistant message after it
//   ends it (`error` -> failed, `toolUse` -> still without an end, any other stop reason -> ended); a turn-handled
//   record (`harness-bridge.turn-handled`, a turn whose message Pi handled without a run) ends it too
// - Speed: lines are classified by their first bytes, since Pi writes `type` (and for messages the role) first; only
//   small lines and the last assistant message are parsed. A line of an unexpected shape is parsed whole
// - Never writes below the sessions directory; knows no process and no socket (`status` and marks are the service's,
//   marks read through `marks.ts`)
// - Trap: two files with one header id are one session: the file first in path order wins
import { open, readdir, readFile, stat } from "node:fs/promises";
import { join, resolve } from "node:path";

import { EngineError, type ModelId, type SessionId, type ThinkingLevel } from "../contract";
import { NEWLINE, writeFileByRename } from "./files";
import { splitOutputRequest } from "./structuredOutput";
import { TURN_HANDLED_TYPE, TURN_MARKER_TYPE } from "./transcriptItems";
import { isInside } from "./service/paths";

export type LastTurnState = "ended" | "failed" | "unended";

/** What one session file alone tells. */
export type CatalogueEntry = {
  id: SessionId;
  /** Absolute path of the session file. */
  file: string;
  /** The header's `cwd`. */
  workspace: string;
  /** ISO 8601 UTC: the header's timestamp, and the last activity entry's (else the header's). */
  createdAt: string;
  updatedAt: string;
  /** Latest `session_info` name unless blank, else the first line of the first user message, else empty. */
  title: string;
  /** `<provider>/<modelId>` of the latest `model_change`; `null` without one. */
  model: ModelId | null;
  thinking: ThinkingLevel | null;
  /** The header's `parentSession`, when that file is a session the catalogue knows. */
  parent?: SessionId;
  /** How the file's last turn stands; `null` when it has none. */
  lastTurn: LastTurnState | null;
};

/** Reads of session files since the catalogue opened: a file counts once per read, its bytes as read. */
export type CatalogueReadCounts = { files: number; bytes: number };

type SessionHeader = { id: string; cwd: string; timestamp: string; parentSession?: string };

/** What the lines of a file scanned so far tell; carried in the index so a grown file is read on from there. */
type ScanState = {
  header: SessionHeader;
  sessionName: string | null;
  /** `null` until a user message is seen. */
  firstUserTitle: string | null;
  model: string | null;
  thinking: ThinkingLevel | null;
  lastEntryAt: string | null;
  lastTurn: LastTurnState | null;
  /** The id of the file's last entry, the leaf; `null` before the first entry. */
  leafId: string | null;
  /** Whether any entry names a parent; a file whose entries name none is read in file order. */
  isLinked: boolean;
};

type FileRecord = {
  path: string;
  inode: string;
  size: number;
  modifiedNanoseconds: string;
  /** Bytes up to the end of the last complete line scanned. */
  scannedBytes: number;
  /** `null`: no Pi session (yet). */
  scan: ScanState | null;
};

type PersistedIndex = { version: number; sessionsDirectory: string; records: FileRecord[] };

type FileStats = { inode: string; size: number; modifiedNanoseconds: string };

const INDEX_VERSION = 5;
const INDEX_FILE_NAME = "catalogue-index.json";
const SESSION_FILE_EXTENSION = ".jsonl";
const TITLE_MAX_LENGTH = 100;
/** Enough of a line to hold an entry's type, id, parent id, timestamp and a message's role. */
const LINE_PREFIX_BYTES = 256;
/** Lines of this size or less are cheap to parse whole; every turn marker is one. */
const SMALL_LINE_BYTES = 2048;
const STAT_BATCH_SIZE = 64;
const READ_CONCURRENCY = 8;
const THINKING_LEVELS: ReadonlySet<string> = new Set(["off", "minimal", "low", "medium", "high", "xhigh", "max"]);
/** Entry types whose payload the catalogue reads; all are small. */
const FACT_ENTRY_TYPES: ReadonlySet<string> = new Set(["session_info", "model_change", "thinking_level_change"]);
/** Entry types Pi writes without anything happening in the conversation; they do not count for `updatedAt`. */
const UPKEEP_ENTRY_TYPES: ReadonlySet<unknown> = new Set(["usage"]);

const ENTRY_TYPE_PATTERN = /^\{"type":"([a-z_]+)"/;
const MESSAGE_ROLE_PATTERN = /^\{"type":"message","id":"[^"]*","parentId":(?:"[^"]*"|null),"timestamp":"[^"]*","message":\{"role":"([A-Za-z]+)"/;
const ENTRY_LINK_PATTERN = /^\{"type":"[a-z_]+","id":"([^"]*)","parentId":(?:"([^"]*)"|null)/;
const ENTRY_TIMESTAMP_PATTERN = /^\{"type":"[a-z_]+","id":"[^"]*","parentId":(?:"[^"]*"|null),"timestamp":"([^"]+)"/;

const decoder = new TextDecoder();

type JsonObject = { [key: string]: unknown };

function isObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseObject(text: string): JsonObject | null {
  try {
    const value: unknown = JSON.parse(text);
    return isObject(value) ? value : null;
  } catch {
    return null;
  }
}

/** `value` as `Date.prototype.toISOString` writes it, or `null` when it is no time. */
function isoTime(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const time = new Date(value);
  return Number.isNaN(time.getTime()) ? null : time.toISOString();
}

function sessionHeaderOf(line: string): SessionHeader | null {
  const header = parseObject(line);
  if (header === null || header.type !== "session") return null;
  const { id, cwd, timestamp, parentSession } = header;
  const createdAt = isoTime(timestamp);
  if (typeof id !== "string" || id === "" || typeof cwd !== "string" || createdAt === null) return null;
  return { id, cwd, timestamp: createdAt, ...(typeof parentSession === "string" ? { parentSession } : {}) };
}

/** The text of a user message's content: a string, or its text blocks joined. */
function textOf(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.map((part) => (isObject(part) && part.type === "text" && typeof part.text === "string" ? part.text : "")).join("");
}

function titleOf(userText: string): string {
  const firstLine = userText.trim().split("\n")[0] ?? "";
  return firstLine.slice(0, TITLE_MAX_LENGTH).trim();
}

function lastTurnAfter(stopReason: unknown): LastTurnState {
  if (stopReason === "error") return "failed";
  if (stopReason === "toolUse") return "unended";
  return "ended";
}

/** One line of a buffer: bytes `[start, end)`, the newline excluded. */
type Line = { start: number; end: number };

type ScanResult = { state: ScanState | null; scannedBytes: number };

/**
 * Scan a whole file's content along its active branch. Answers the state (`null` when the file is no Pi session, or
 * its header is not complete yet) and the bytes up to the last newline.
 */
function scanWholeFile(bytes: Uint8Array): ScanResult {
  const lines = completeLines(bytes);
  const header = lines.length === 0 ? null : sessionHeaderOf(lineText(bytes, lines[0]));
  if (header === null) return { state: null, scannedBytes: 0 };
  const initial: ScanState = {
    header,
    sessionName: null,
    firstUserTitle: null,
    model: null,
    thinking: null,
    lastEntryAt: null,
    lastTurn: null,
    leafId: null,
    isLinked: false,
  };
  const bodyLines = lines.slice(1);
  const entryLines = entryLinesOf(bytes, bodyLines);
  const isLinked = entryLines.some(hasParent);
  const state = new LineScanner(bytes, initial).scan(isLinked ? activeBranchOf(entryLines) : bodyLines);
  return { state: { ...state, leafId: entryLines.at(-1)?.id ?? null, isLinked }, scannedBytes: scannedBytesOf(lines) };
}

/**
 * Scan the complete lines of `bytes`, appended to a file scanned up to `previous` (from a line start on), onto it.
 * Answers `null` when they do not chain onto the scanned leaf: the active branch changed, the file is read whole.
 */
function scanAppendedLines(bytes: Uint8Array, previous: ScanState): ScanResult | null {
  const lines = completeLines(bytes);
  const entryLines = entryLinesOf(bytes, lines);
  const isStillUnlinked = !previous.isLinked && !entryLines.some(hasParent);
  if (!isStillUnlinked && !isChainedOnto(previous.leafId, entryLines)) return null;
  const state = new LineScanner(bytes, previous).scan(isStillUnlinked ? lines : entryLines);
  const leafId = entryLines.at(-1)?.id ?? previous.leafId;
  return { state: { ...state, leafId, isLinked: !isStillUnlinked }, scannedBytes: scannedBytesOf(lines) };
}

function scannedBytesOf(lines: Line[]): number {
  return lines.length === 0 ? 0 : lines[lines.length - 1].end + 1;
}

/** A line holding a session entry, with the entry's link into the session tree. */
type EntryLine = Line & { id: string; parentId: string | null };

/** The lines of `lines` that hold an entry; any other line (torn, blank, no entry) is no part of the tree. */
function entryLinesOf(bytes: Uint8Array, lines: Line[]): EntryLine[] {
  return lines.flatMap((line) => {
    const link = ENTRY_LINK_PATTERN.exec(linePrefix(bytes, line));
    if (link !== null) return [{ ...line, id: link[1], parentId: link[2] ?? null }];
    const entry = parseObject(lineText(bytes, line));
    if (typeof entry?.id !== "string") return [];
    return [{ ...line, id: entry.id, parentId: typeof entry.parentId === "string" ? entry.parentId : null }];
  });
}

/** The path from the root to the leaf, the last entry line, as Pi loads a session file. */
function activeBranchOf(entryLines: EntryLine[]): EntryLine[] {
  const entryLineById = new Map(entryLines.map((entryLine) => [entryLine.id, entryLine]));
  const branch: EntryLine[] = [];
  // Bounded by the entry count: a malformed file whose parent links form a cycle ends the walk.
  for (let entryLine = entryLines.at(-1); entryLine !== undefined && branch.length < entryLines.length; ) {
    branch.push(entryLine);
    entryLine = entryLine.parentId === null ? undefined : entryLineById.get(entryLine.parentId);
  }
  return branch.reverse();
}

function hasParent(entryLine: EntryLine): boolean {
  return entryLine.parentId !== null;
}

/** Whether each of `entryLines` is the child of the one before, the first the child of `leafId`. */
function isChainedOnto(leafId: string | null, entryLines: EntryLine[]): boolean {
  let leaf = leafId;
  for (const entryLine of entryLines) {
    if (entryLine.parentId !== leaf) return false;
    leaf = entryLine.id;
  }
  return true;
}

function lineText(bytes: Uint8Array, line: Line): string {
  return decoder.decode(bytes.subarray(line.start, line.end));
}

function linePrefix(bytes: Uint8Array, line: Line): string {
  return decoder.decode(bytes.subarray(line.start, Math.min(line.end, line.start + LINE_PREFIX_BYTES)));
}

/** Applies lines of one buffer to a scan state, in the order given (active branch order, or file order). */
class LineScanner {
  /** The last assistant message since the last turn start; parsed once, after the buffer is scanned. */
  private lastAssistantLine: Line | null = null;

  constructor(
    private readonly bytes: Uint8Array,
    private readonly state: ScanState,
  ) {}

  scan(lines: Line[]): ScanState {
    for (const line of lines) this.scanLine(line);
    if (this.lastAssistantLine !== null) {
      const assistant = messageOf(parseObject(lineText(this.bytes, this.lastAssistantLine)));
      if (assistant !== null) this.state.lastTurn = lastTurnAfter(assistant.stopReason);
    }
    this.state.lastEntryAt = this.lastEntryTimestamp(lines) ?? this.state.lastEntryAt;
    return this.state;
  }

  private scanLine(line: Line): void {
    const prefix = linePrefix(this.bytes, line);
    const type = ENTRY_TYPE_PATTERN.exec(prefix)?.[1];
    const role = type === "message" ? MESSAGE_ROLE_PATTERN.exec(prefix)?.[1] : undefined;
    if (role !== undefined) return this.applyMessage(role, line, null);

    const isSmallCustomEntry = type === "custom" && line.end - line.start <= SMALL_LINE_BYTES;
    const isOfKnownIrrelevantShape =
      type !== undefined && type !== "message" && !FACT_ENTRY_TYPES.has(type) && !isSmallCustomEntry;
    if (isOfKnownIrrelevantShape) return;

    const entry = parseObject(lineText(this.bytes, line));
    if (entry === null) return;
    const message = entry.type === "message" ? messageOf(entry) : null;
    if (message !== null && typeof message.role === "string") this.applyMessage(message.role, line, message);
    else this.applyEntry(entry);
  }

  private applyEntry(entry: JsonObject): void {
    if (entry.type === "session_info" && typeof entry.name === "string") {
      this.state.sessionName = entry.name.trim() || null;
    }
    if (entry.type === "model_change" && typeof entry.provider === "string" && typeof entry.modelId === "string") {
      this.state.model = `${entry.provider}/${entry.modelId}`;
    }
    if (entry.type === "thinking_level_change" && typeof entry.thinkingLevel === "string") {
      const isKnownLevel = THINKING_LEVELS.has(entry.thinkingLevel);
      this.state.thinking = isKnownLevel ? (entry.thinkingLevel as ThinkingLevel) : null;
    }
    if (entry.type === "custom" && entry.customType === TURN_MARKER_TYPE) this.startTurn();
    if (entry.type === "custom" && entry.customType === TURN_HANDLED_TYPE) this.endTurnWithoutRun();
  }

  /** `message`: the parsed message when the line was parsed already. */
  private applyMessage(role: string, line: Line, message: JsonObject | null): void {
    if (role === "assistant") {
      this.lastAssistantLine = line;
      return;
    }
    if (role !== "user") return;
    this.startTurn();
    if (this.state.firstUserTitle !== null) return;
    const userMessage = message ?? messageOf(parseObject(lineText(this.bytes, line)));
    if (userMessage !== null) this.state.firstUserTitle = titleOf(splitOutputRequest(textOf(userMessage.content)).text);
  }

  private startTurn(): void {
    this.state.lastTurn = "unended";
    this.lastAssistantLine = null;
  }

  private endTurnWithoutRun(): void {
    this.state.lastTurn = "ended";
    this.lastAssistantLine = null;
  }

  /** The activity timestamp of the last of `lines` that carries one. */
  private lastEntryTimestamp(lines: Line[]): string | null {
    for (let index = lines.length - 1; index >= 0; index--) {
      const timestamp = this.activityTimestampOf(lines[index]);
      if (timestamp !== null) return timestamp;
    }
    return null;
  }

  /** The timestamp of the entry on `line`; `null` for an upkeep entry or a line without one. */
  private activityTimestampOf(line: Line): string | null {
    const prefix = linePrefix(this.bytes, line);
    const prefixType = ENTRY_TYPE_PATTERN.exec(prefix)?.[1];
    if (UPKEEP_ENTRY_TYPES.has(prefixType)) return null;
    const prefixTimestamp = ENTRY_TIMESTAMP_PATTERN.exec(prefix)?.[1];
    if (prefixTimestamp !== undefined) return isoTime(prefixTimestamp);
    const entry = parseObject(lineText(this.bytes, line));
    if (entry === null || UPKEEP_ENTRY_TYPES.has(entry.type)) return null;
    return isoTime(entry.timestamp);
  }
}

function messageOf(entry: JsonObject | null): JsonObject | null {
  return entry !== null && isObject(entry.message) ? entry.message : null;
}

function completeLines(bytes: Uint8Array): Line[] {
  const lines: Line[] = [];
  let start = 0;
  for (let end = bytes.indexOf(NEWLINE); end !== -1; end = bytes.indexOf(NEWLINE, start)) {
    if (end > start) lines.push({ start, end });
    start = end + 1;
  }
  return lines;
}

function entryOf(record: FileRecord, scan: ScanState, parent: SessionId | undefined): CatalogueEntry {
  return {
    id: scan.header.id as SessionId,
    file: record.path,
    workspace: scan.header.cwd,
    createdAt: scan.header.timestamp,
    updatedAt: scan.lastEntryAt ?? scan.header.timestamp,
    title: scan.sessionName ?? scan.firstUserTitle ?? "",
    model: scan.model as ModelId | null,
    thinking: scan.thinking,
    ...(parent === undefined ? {} : { parent }),
    lastTurn: scan.lastTurn,
  };
}

function isUnchanged(record: FileRecord, stats: FileStats): boolean {
  return (
    record.inode === stats.inode && record.size === stats.size && record.modifiedNanoseconds === stats.modifiedNanoseconds
  );
}

/** Whether `stats` show `record`'s session file with lines appended since. */
function isAppendedTo(record: FileRecord, stats: FileStats): record is FileRecord & { scan: ScanState } {
  return record.scan !== null && record.inode === stats.inode && stats.size > record.size;
}

async function fileStats(path: string): Promise<FileStats | null> {
  try {
    const stats = await stat(path, { bigint: true });
    if (!stats.isFile()) return null;
    return { inode: stats.ino.toString(), size: Number(stats.size), modifiedNanoseconds: stats.mtimeNs.toString() };
  } catch (error) {
    if (isMissingFileError(error)) return null;
    throw error;
  }
}

function isMissingFileError(error: unknown): boolean {
  return isObject(error) && (error.code === "ENOENT" || error.code === "ENOTDIR");
}

async function sessionFilePaths(sessionsDirectory: string): Promise<string[]> {
  try {
    const dirents = await readdir(sessionsDirectory, { recursive: true, withFileTypes: true });
    return dirents
      .filter((dirent) => dirent.isFile() && dirent.name.endsWith(SESSION_FILE_EXTENSION))
      .map((dirent) => join(dirent.parentPath, dirent.name));
  } catch (error) {
    if (isMissingFileError(error)) return [];
    throw error;
  }
}

async function inBatches<T, R>(items: T[], batchSize: number, work: (item: T) => Promise<R>): Promise<R[]> {
  const results: R[] = [];
  for (let index = 0; index < items.length; index += batchSize) {
    results.push(...(await Promise.all(items.slice(index, index + batchSize).map(work))));
  }
  return results;
}

async function loadIndex(indexPath: string, sessionsDirectory: string): Promise<Map<string, FileRecord>> {
  let text: string;
  try {
    text = await readFile(indexPath, "utf8");
  } catch (error) {
    if (isMissingFileError(error)) return new Map();
    throw error;
  }
  const index = parseObject(text) as Partial<PersistedIndex> | null;
  const isCurrentIndex =
    index?.version === INDEX_VERSION && index.sessionsDirectory === sessionsDirectory && Array.isArray(index.records);
  if (!isCurrentIndex) return new Map();
  return new Map(index.records!.map((record) => [record.path, record]));
}

export class SessionCatalogue {
  readonly reads: CatalogueReadCounts = { files: 0, bytes: 0 };
  private pendingWork: Promise<unknown> = Promise.resolve();

  private constructor(
    readonly sessionsDirectory: string,
    private readonly indexPath: string,
    private readonly records: Map<string, FileRecord>,
  ) {}

  /** Open the catalogue of `<agentDir>/sessions` with its index in `stateDir`; `invalid_input` for a `stateDir` inside it. */
  static async open(options: { agentDir: string; stateDir: string }): Promise<SessionCatalogue> {
    const sessionsDirectory = resolve(options.agentDir, "sessions");
    const stateDir = resolve(options.stateDir);
    if (isInside(stateDir, sessionsDirectory)) {
      throw new EngineError("invalid_input", `stateDir ${stateDir} lies inside the sessions directory ${sessionsDirectory}`);
    }
    const indexPath = join(stateDir, INDEX_FILE_NAME);
    return new SessionCatalogue(sessionsDirectory, indexPath, await loadIndex(indexPath, sessionsDirectory));
  }

  /** Every session below the sessions directory, in file path order, after a look for changed files. */
  list(): Promise<CatalogueEntry[]> {
    return this.serialized(async () => {
      await this.refreshAll();
      return this.entries();
    });
  }

  /** The session `id`, its file looked at anew; `not_found` when no session file has that id. */
  get(id: SessionId): Promise<CatalogueEntry> {
    return this.serialized(async () => {
      const known = this.entries().find((entry) => entry.id === id);
      if (known !== undefined) {
        const isChanged = await this.refreshFile(known.file);
        if (isChanged) await this.persist();
      }
      let entry = this.entries().find((candidate) => candidate.id === id);
      if (entry === undefined) {
        await this.refreshAll();
        entry = this.entries().find((candidate) => candidate.id === id);
      }
      if (entry === undefined) throw new EngineError("not_found", `No Pi session file has the id ${id}`);
      return entry;
    });
  }

  /** Take in a session file the engine wrote; answers its entry, `null` when it is no Pi session. */
  fileAdded(path: string): Promise<CatalogueEntry | null> {
    return this.serialized(async () => {
      const filePath = this.sessionFilePath(path);
      if (await this.refreshFile(filePath)) await this.persist();
      return this.entries().find((entry) => entry.file === filePath) ?? null;
    });
  }

  /** Forget a session file the engine removed. */
  fileRemoved(path: string): Promise<void> {
    return this.serialized(async () => {
      if (this.records.delete(this.sessionFilePath(path))) await this.persist();
    });
  }

  private sessionFilePath(path: string): string {
    const filePath = resolve(path);
    if (!isInside(filePath, this.sessionsDirectory)) {
      throw new EngineError("invalid_input", `${filePath} lies outside the sessions directory ${this.sessionsDirectory}`);
    }
    if (!filePath.endsWith(SESSION_FILE_EXTENSION)) {
      throw new EngineError("invalid_input", `${filePath} is no session file: it does not end in ${SESSION_FILE_EXTENSION}`);
    }
    return filePath;
  }

  /** Run `work` after every earlier call's work, so that looks never interleave. */
  private serialized<T>(work: () => Promise<T>): Promise<T> {
    const result = this.pendingWork.then(work);
    this.pendingWork = result.catch(() => undefined);
    return result;
  }

  private entries(): CatalogueEntry[] {
    const sessionRecords = [...this.records.values()]
      .filter((record): record is FileRecord & { scan: ScanState } => record.scan !== null)
      .sort((left, right) => (left.path < right.path ? -1 : left.path > right.path ? 1 : 0));
    const idByPath = new Map<string, SessionId>();
    const seenIds = new Set<string>();
    const uniqueRecords = sessionRecords.filter((record) => {
      if (seenIds.has(record.scan.header.id)) return false;
      seenIds.add(record.scan.header.id);
      idByPath.set(record.path, record.scan.header.id as SessionId);
      return true;
    });
    return uniqueRecords.map((record) => {
      const parentSession = record.scan.header.parentSession;
      const parent = parentSession === undefined ? undefined : idByPath.get(resolve(parentSession));
      return entryOf(record, record.scan, parent);
    });
  }

  private async refreshAll(): Promise<void> {
    const paths = await sessionFilePaths(this.sessionsDirectory);
    const statsOfPaths = await inBatches(paths, STAT_BATCH_SIZE, fileStats);
    const presentPaths = new Set(paths.filter((_, index) => statsOfPaths[index] !== null));
    const vanishedPaths = [...this.records.keys()].filter((path) => !presentPaths.has(path));
    for (const path of vanishedPaths) this.records.delete(path);

    const changedFiles = paths.flatMap((path, index) => {
      const stats = statsOfPaths[index];
      const previous = this.records.get(path);
      const isChanged = stats !== null && (previous === undefined || !isUnchanged(previous, stats));
      return isChanged ? [{ path, stats }] : [];
    });
    await inBatches(changedFiles, READ_CONCURRENCY, ({ path, stats }) => this.readChanged(path, stats));
    if (vanishedPaths.length > 0 || changedFiles.length > 0) await this.persist();
  }

  /** Look at one file anew, reading what changed since; answers whether its record changed. */
  private async refreshFile(path: string): Promise<boolean> {
    const stats = await fileStats(path);
    const previous = this.records.get(path);
    if (stats === null) return this.records.delete(path);
    if (previous !== undefined && isUnchanged(previous, stats)) return false;
    await this.readChanged(path, stats);
    return true;
  }

  /** Read what changed in `path` since its record: the appended lines, else the whole file. */
  private async readChanged(path: string, stats: FileStats): Promise<void> {
    const previous = this.records.get(path);
    const record =
      previous !== undefined && isAppendedTo(previous, stats)
        ? await this.readAppended(previous, stats)
        : null;
    this.records.set(path, record ?? (await this.readWhole(path, stats)));
  }

  /**
   * `previous` with the lines appended since; `null` when the byte before them is no line end (the file was
   * rewritten) or they leave the active branch scanned so far.
   */
  private async readAppended(previous: FileRecord & { scan: ScanState }, stats: FileStats): Promise<FileRecord | null> {
    const bytes = await this.readBytes(previous.path, previous.scannedBytes - 1, stats.size);
    if (bytes[0] !== NEWLINE) return null;
    const scanned = scanAppendedLines(bytes.subarray(1), structuredClone(previous.scan));
    if (scanned === null) return null;
    return { ...previous, ...stats, scannedBytes: previous.scannedBytes + scanned.scannedBytes, scan: scanned.state };
  }

  private async readWhole(path: string, stats: FileStats): Promise<FileRecord> {
    const bytes = await this.readBytes(path, 0, stats.size);
    const { state, scannedBytes } = scanWholeFile(bytes);
    return { path, ...stats, scannedBytes, scan: state };
  }

  /** Bytes `[start, end)` of `path`; fewer when the file is shorter by now. */
  private async readBytes(path: string, start: number, end: number): Promise<Uint8Array> {
    const handle = await open(path, "r");
    try {
      const buffer = new Uint8Array(end - start);
      const { bytesRead } = await handle.read(buffer, 0, buffer.length, start);
      this.reads.files += 1;
      this.reads.bytes += bytesRead;
      return buffer.subarray(0, bytesRead);
    } finally {
      await handle.close();
    }
  }

  private async persist(): Promise<void> {
    const index: PersistedIndex = {
      version: INDEX_VERSION,
      sessionsDirectory: this.sessionsDirectory,
      records: [...this.records.values()],
    };
    await writeFileByRename(this.indexPath, JSON.stringify(index));
  }
}
