// The Pi service's durable log of engine events, per session and for all sessions: replayed from a cursor, then
// followed live. Events are delivered at once and stored in the background; live events are never stored. Session logs
// idle for a week are removed, which expires their cursors.
import { randomUUID } from "node:crypto";
import {
  closeSync,
  existsSync,
  fstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { appendFile, rm } from "node:fs/promises";
import { join } from "node:path";

import {
  EngineError,
  type Cursor,
  type EngineEvent,
  type LiveEvent,
  type SessionId,
  type TranscriptItem,
} from "harness-bridge";

import {
  fileStats,
  NEWLINE,
  readBytes,
  readFileUnlessMissingSync,
  writeFileByRename,
  writeFileByRenameSync,
} from "../../files";
import type { EventScope } from "../wire/protocol";

type WithoutCursor<Event> = Event extends unknown ? Omit<Event, "cursor"> : never;
type StampedEvent = WithoutCursor<EngineEvent>;
export type LoggedEvent = Exclude<StampedEvent, LiveEvent>;
type PublishedEvent = Extract<StampedEvent, LiveEvent>;

type DialogRequestedEvent = Extract<LoggedEvent, { type: "dialog.requested" }>;
type ItemUpdatedEvent = Extract<LoggedEvent, { type: "item.added" | "item.updated" }>;

type EventRecord = { sequence: number; event: StampedEvent };
type DecodedCursor =
  | { scope: "session"; log: string; session: SessionId; sequence: number }
  | { scope: "all"; log: string; sequence: number };
type Subscriber = { scope: EventScope; deliver(event: EngineEvent): void };
/** `isStored` resolves once the write is over: `false` when it failed. */
type Batch = { lines: { sequence: number; line: string }[]; isStored: ReturnType<typeof Promise.withResolvers<boolean>> };

// Half a block has to last while the disk does not answer the write that reserves the next one
const SEQUENCE_BLOCK_SIZE = 1_000_000;
export const FIRST_TAIL_BLOCK_BYTES = 64 * 1024;
const IDLE_LOG_LIFETIME_MS = 7 * 24 * 60 * 60 * 1000;
// JSON holds no raw newline, so this matches only where a record's line starts, a torn one included
const RECORD_SEQUENCE = /^\{"sequence":(\d+),/gm;
const ALL_SCOPE_EVENT_TYPES: ReadonlySet<EngineEvent["type"]> = new Set([
  "session.updated",
  "session.deleted",
  "dialog.requested",
  "dialog.ended",
]);

export class EventLog {
  private readonly subscribers = new Set<Subscriber>();
  /** By path, those written to or replayed since the start. */
  private readonly files = new Map<string, LogFile>();
  /** By session, each under its `liveKeyOf`. */
  private readonly standingLiveEvents = new Map<SessionId, Map<string, PublishedEvent>>();
  /** Of each message still being written, as last announced. */
  private readonly unfinishedItems = new Map<SessionId, readonly TranscriptItem[]>();
  /** By `requestId`, oldest first. */
  private readonly openDialogRequests = new Map<string, DialogRequestedEvent>();
  private lastSequence: number;
  /** On disk before a number up to it is used: a crash leaves a gap, never a number used twice. */
  private reservedSequence: number;
  private reservation: Promise<void> | null = null;
  private removedSequence: number;

  private constructor(
    private readonly directory: string,
    private readonly logId: string,
    private readonly sequenceAtOpen: number,
    private readonly sequenceBlockSize: number,
  ) {
    this.lastSequence = sequenceAtOpen;
    this.reservedSequence = sequenceAtOpen + sequenceBlockSize;
    writeFileByRenameSync(this.sequenceFile(), String(this.reservedSequence));
    this.removedSequence = readSequence(join(directory, "removed-up-to"));
  }

  static open(directory: string, sequenceBlockSize = SEQUENCE_BLOCK_SIZE): EventLog {
    mkdirSync(join(directory, "sessions"), { recursive: true });
    const logIdFile = join(directory, "log-id");
    if (!existsSync(logIdFile)) writeFileSync(logIdFile, randomUUID(), { flag: "wx" });
    const logId = readFileSync(logIdFile, "utf8").trim();
    return new EventLog(directory, logId, readSequence(join(directory, "sequence")), sequenceBlockSize);
  }

  removeIdleSessionLogs(): void {
    const sessions = join(this.directory, "sessions");
    const idleFiles = readdirSync(sessions)
      .map((name) => join(sessions, name))
      .filter(isIdle);
    if (idleFiles.length === 0) return;

    this.removedSequence = Math.max(this.removedSequence, ...idleFiles.map(lastSequenceOf));
    // Written first: a crash in between must not leave a removed record resumable
    writeFileByRenameSync(join(this.directory, "removed-up-to"), String(this.removedSequence));
    for (const file of idleFiles) rmSync(file, { force: true });
  }

  /**
   * Delivers `event` at once and stores it in the background; `session.deleted` also removes the session's log.
   * Answers whether the session's log holds it, once that write is over: a failed one is logged, and its events are
   * missing from later replays.
   */
  append(event: LoggedEvent): Promise<boolean> {
    const record: EventRecord = { sequence: this.nextSequence(), event };
    const line = `${JSON.stringify(record)}\n`;
    const sessionFile = this.fileOf({ session: event.session });
    const isStored = event.type === "session.deleted" ? sessionFile.remove() : sessionFile.append(record.sequence, line);
    if (isAllScopeEvent(event)) this.fileOf({ all: true }).append(record.sequence, line);
    if (event.type === "dialog.requested") this.openDialogRequests.set(event.request.requestId, event);
    if (event.type === "dialog.ended") this.openDialogRequests.delete(event.requestId);
    for (const subscriber of this.subscribers) {
      if (isInScope(event, subscriber.scope)) subscriber.deliver(this.withCursor(record, subscriber.scope));
    }
    return isStored;
  }

  /** Resolves once the writes of everything appended so far are over. */
  async allWritesDone(): Promise<void> {
    await Promise.all([this.reservation, ...[...this.files.values()].map((file) => file.allWritesDone())]);
  }

  /** Delivers without storing; later subscribers get the latest value of each kind until it is `null`. */
  publish(session: SessionId, event: LiveEvent): void {
    const stamped: PublishedEvent = { ...event, session, at: new Date().toISOString() };
    const standing = this.standingLiveEvents.get(session) ?? new Map<string, PublishedEvent>();
    const key = liveKeyOf(event);
    if (liveValueOf(event) === null) {
      if (!standing.delete(key)) return;
    } else standing.set(key, stamped);
    if (standing.size === 0) this.standingLiveEvents.delete(session);
    else this.standingLiveEvents.set(session, standing);
    for (const { scope, deliver } of this.subscribers) {
      if (isInScope(stamped, scope)) deliver(this.withCursor({ sequence: this.lastSequence, event: stamped }, scope));
    }
  }

  clearLive(session: SessionId): void {
    for (const event of [...(this.standingLiveEvents.get(session)?.values() ?? [])]) this.publish(session, endOf(event));
  }

  /**
   * Replaces what later subscribers without a cursor get of the message still being written; `[]` once it ended. Call it
   * in the same step as the appends that announce `items`, else such a subscriber misses or repeats one.
   */
  setUnfinishedItems(session: SessionId, items: readonly TranscriptItem[]): void {
    if (items.length === 0) this.unfinishedItems.delete(session);
    else this.unfinishedItems.set(session, items);
  }

  /** Resuming from it delivers exactly the scope's events appended after this call. */
  currentCursor(scope: EventScope): Cursor {
    return this.cursorAt(this.lastSequence, scope);
  }

  /**
   * Delivers the scope's events after `from`, then every new one, until the returned function is called. Without `from`
   * nothing is replayed, but unfinished items and open dialogs are delivered. Throws `invalid_input` or
   * `cursor_expired` for a bad cursor.
   */
  subscribe(scope: EventScope, from: Cursor | undefined, deliver: (event: EngineEvent) => void): () => void {
    // Synchronous from the replay to subscribing, so that no event is lost or delivered twice
    if (from !== undefined) {
      const after = this.sequenceToResume(scope, from);
      // A cursor of now is common, and reading a long session's file blocks the service
      const records = after === this.lastSequence ? [] : this.fileOf(scope).recordsAfter(after);
      for (const record of records) deliver(this.withCursor(record, scope));
    }
    if ("session" in scope) {
      const live = this.standingLiveEvents.get(scope.session)?.values() ?? [];
      const items = from === undefined ? this.unfinishedItemsOf(scope.session) : [];
      const dialogs = from === undefined ? this.openDialogRequestsOf(scope.session) : [];
      for (const event of [...items, ...live, ...dialogs]) {
        deliver(this.withCursor({ sequence: this.lastSequence, event }, scope));
      }
    }
    const subscriber: Subscriber = { scope, deliver };
    this.subscribers.add(subscriber);
    return () => this.subscribers.delete(subscriber);
  }

  private unfinishedItemsOf(session: SessionId): ItemUpdatedEvent[] {
    const at = new Date().toISOString();
    const items = this.unfinishedItems.get(session) ?? [];
    return items.map((item) => ({ type: "item.updated", session, at, item }));
  }

  private openDialogRequestsOf(session: SessionId): DialogRequestedEvent[] {
    return [...this.openDialogRequests.values()].filter((event) => event.session === session);
  }

  private nextSequence(): number {
    if (this.lastSequence === this.reservedSequence) {
      throw new Error(`The event log has no number left: ${this.sequenceFile()} could not be written for long`);
    }
    this.lastSequence += 1;
    const isBlockHalfUsed = this.reservedSequence - this.lastSequence < this.sequenceBlockSize / 2;
    if (isBlockHalfUsed) this.reservation ??= this.reserveNextBlock();
    return this.lastSequence;
  }

  private async reserveNextBlock(): Promise<void> {
    const reservedSequence = this.reservedSequence + this.sequenceBlockSize;
    try {
      await writeFileByRename(this.sequenceFile(), String(reservedSequence));
      this.reservedSequence = reservedSequence;
    } catch (error) {
      console.error("The event log could not reserve its next numbers:", error);
    } finally {
      this.reservation = null;
    }
  }

  private sequenceToResume(scope: EventScope, from: Cursor): number {
    const cursor = decodeCursor(from);
    if (cursor === null) throw new EngineError("invalid_input", `${from} is no event cursor of the Pi engine`);
    if (cursor.scope !== scopeKind(scope)) {
      throw new EngineError("invalid_input", `Cursor ${from} resumes the ${cursor.scope} scope, not this one`);
    }
    if (cursor.scope === "session" && "session" in scope && cursor.session !== scope.session) {
      throw new EngineError("invalid_input", `Cursor ${from} resumes the events of session ${cursor.session}`);
    }
    const isFromThisLog = cursor.log === this.logId && cursor.sequence <= this.lastSequence;
    // A cursor of now misses nothing, also when the newest record is a removed one
    const isBeforeRemoval =
      cursor.scope === "session" &&
      this.removedSequence > 0 &&
      cursor.sequence <= this.removedSequence &&
      cursor.sequence < this.lastSequence;
    if (!isFromThisLog || isBeforeRemoval) {
      throw new EngineError("cursor_expired", `Cursor ${from} is no longer in the event log`);
    }
    return cursor.sequence;
  }

  private withCursor(record: EventRecord, scope: EventScope): EngineEvent {
    return { ...record.event, cursor: this.cursorAt(record.sequence, scope) } as EngineEvent;
  }

  private cursorAt(sequence: number, scope: EventScope): Cursor {
    const cursor: DecodedCursor =
      "session" in scope
        ? { scope: "session", log: this.logId, session: scope.session, sequence }
        : { scope: "all", log: this.logId, sequence };
    return JSON.stringify(cursor) as Cursor;
  }

  private fileOf(scope: EventScope): LogFile {
    const name = "session" in scope ? join("sessions", `${encodeURIComponent(scope.session)}.jsonl`) : "all.jsonl";
    const path = join(this.directory, name);
    const known = this.files.get(path);
    if (known !== undefined) return known;
    const file = new LogFile(path, this.sequenceAtOpen);
    this.files.set(path, file);
    return file;
  }

  private sequenceFile(): string {
    return join(this.directory, "sequence");
  }
}

/** One file of the log: takes lines at once and writes them in the background, one batch after the other. */
class LogFile {
  /** Set exactly while `write` runs. */
  private storing: Batch | null = null;
  private waiting: Batch | null = null;
  private isRemovalDue = false;
  private hasCheckedEnding = false;

  constructor(
    private readonly path: string,
    /** The file holds no record above it, except of the batch being stored. */
    private storedUpTo: number,
  ) {}

  /** Answers whether the line is in the file, once its write is over. */
  append(sequence: number, line: string): Promise<boolean> {
    const batch = (this.waiting ??= newBatch());
    batch.lines.push({ sequence, line });
    if (this.storing === null) void this.write();
    return batch.isStored.promise;
  }

  /** Removes the file and drops the lines still waiting; answers whether it is gone, once that is over. */
  remove(): Promise<boolean> {
    if (this.storing !== null) this.storing.lines = [];
    // A batch of its own, as the one being stored may be over before the removal
    const batch = (this.waiting ??= newBatch());
    batch.lines = [];
    this.isRemovalDue = true;
    if (this.storing === null) void this.write();
    return batch.isStored.promise;
  }

  /** Resolves once the writes and removals asked for so far are over. */
  async allWritesDone(): Promise<void> {
    await (this.waiting ?? this.storing)?.isStored.promise;
  }

  /** Oldest first, those not stored yet included. */
  recordsAfter(sequence: number): EventRecord[] {
    const unstoredLines = [...(this.storing?.lines ?? []), ...(this.waiting?.lines ?? [])];
    const firstUnstored = unstoredLines[0]?.sequence ?? Infinity;
    const mayFileHoldLater = !this.isRemovalDue && sequence < this.storedUpTo;
    const recordsInFile = mayFileHoldLater ? readRecordsAfter(this.path, sequence) : [];
    return [
      // The file may hold a part of the batch being stored
      ...recordsInFile.filter((record) => record.sequence < firstUnstored),
      ...unstoredLines.filter((line) => line.sequence > sequence).map(({ line }) => JSON.parse(line) as EventRecord),
    ];
  }

  private async write(): Promise<void> {
    while (this.waiting !== null) {
      const batch: Batch = this.waiting;
      this.storing = batch;
      this.waiting = null;
      const isStored = await this.store(batch).then(
        () => true,
        (error: unknown) => {
          console.error(`The event log could not write ${this.path}:`, error);
          // The failed write may have left a torn line
          this.hasCheckedEnding = false;
          return false;
        },
      );
      this.storedUpTo = batch.lines.at(-1)?.sequence ?? this.storedUpTo;
      this.storing = null;
      batch.isStored.resolve(isStored);
    }
  }

  private async store(batch: Batch): Promise<void> {
    if (this.isRemovalDue) {
      await rm(this.path, { force: true }).finally(() => (this.isRemovalDue = false));
    }
    if (batch.lines.length === 0) return;
    const lineEnd = !this.hasCheckedEnding && (await endsInTornLine(this.path)) ? "\n" : "";
    this.hasCheckedEnding = true;
    await appendFile(this.path, lineEnd + batch.lines.map(({ line }) => line).join(""));
  }
}

function newBatch(): Batch {
  return { lines: [], isStored: Promise.withResolvers<boolean>() };
}

function liveKeyOf(event: LiveEvent): string {
  return event.type === "tool.output" ? `${event.type}:${event.callId}` : event.type;
}

function liveValueOf(event: LiveEvent): unknown {
  return event.type === "tool.output" ? event.output : event.activity;
}

function endOf(event: LiveEvent): LiveEvent {
  return event.type === "tool.output"
    ? { type: "tool.output", callId: event.callId, output: null }
    : { type: "activity", activity: null };
}

function isAllScopeEvent(event: StampedEvent): boolean {
  return ALL_SCOPE_EVENT_TYPES.has(event.type);
}

function isInScope(event: StampedEvent, scope: EventScope): boolean {
  return "session" in scope ? event.session === scope.session : isAllScopeEvent(event);
}

function scopeKind(scope: EventScope): DecodedCursor["scope"] {
  return "session" in scope ? "session" : "all";
}

function decodeCursor(cursor: Cursor): DecodedCursor | null {
  try {
    const decoded = JSON.parse(cursor) as Partial<DecodedCursor> | null;
    const hasCommonFields = typeof decoded?.log === "string" && Number.isInteger(decoded.sequence);
    if (!hasCommonFields) return null;
    if (decoded?.scope === "all") return decoded as DecodedCursor;
    if (decoded?.scope === "session" && typeof decoded.session === "string") return decoded as DecodedCursor;
    return null;
  } catch {
    return null;
  }
}

/** `null` for an empty line or one a crash tore. */
function parseRecord(line: string): EventRecord | null {
  if (line === "") return null;
  try {
    return JSON.parse(line) as EventRecord;
  } catch {
    return null;
  }
}

/** Reads from the end of `file`, as far back as needed. */
function readRecordsAfter(file: string, after: number): EventRecord[] {
  if (!existsSync(file)) return [];
  const descriptor = openSync(file, "r");
  try {
    const size = fstatSync(descriptor).size;
    for (let length = FIRST_TAIL_BLOCK_BYTES; ; length *= 2) {
      const start = Math.max(0, size - length);
      const block = Buffer.alloc(size - start);
      readSync(descriptor, block, 0, block.length, start);
      const lines = block.toString("utf8").split("\n");
      // A block that starts inside the file may start inside a line
      if (start > 0) lines.shift();
      if (start === 0 || reachesBackTo(lines, after)) return recordsAfter(lines, after);
    }
  } finally {
    closeSync(descriptor);
  }
}

// Relies on the records of a file being in sequence order
function reachesBackTo(lines: string[], sequence: number): boolean {
  for (const line of lines) {
    const record = parseRecord(line);
    if (record !== null) return record.sequence <= sequence;
  }
  return false;
}

function recordsAfter(lines: string[], sequence: number): EventRecord[] {
  return lines.flatMap((line) => {
    const record = parseRecord(line);
    return record !== null && record.sequence > sequence ? [record] : [];
  });
}

async function endsInTornLine(file: string): Promise<boolean> {
  const size = (await fileStats(file))?.size ?? 0;
  if (size === 0) return false;
  const [lastByte] = await readBytes(file, size - 1, size);
  return lastByte !== NEWLINE;
}

function isIdle(file: string): boolean {
  return Date.now() - statSync(file).mtimeMs > IDLE_LOG_LIFETIME_MS;
}

function sequencesIn(text: string): number[] {
  return Array.from(text.matchAll(RECORD_SEQUENCE), (match) => Number(match[1]));
}

/** 0 when `file` holds no record, as after a crash tore its first one. */
function lastSequenceOf(file: string): number {
  return sequencesIn(readFileSync(file, "utf8")).at(-1) ?? 0;
}

/** 0 when `file` is missing. */
function readSequence(file: string): number {
  const content = readFileUnlessMissingSync(file);
  if (content === undefined) return 0;
  const sequence = Number(content);
  if (!Number.isInteger(sequence) || sequence < 0) {
    throw new Error(`The event log's file ${file} holds no sequence number`);
  }
  return sequence;
}
