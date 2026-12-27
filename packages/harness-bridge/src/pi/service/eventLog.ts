// The Pi service's durable event log: every `EngineEvent` the service's session code appends, readable by scope from a
// cursor or from now. Lives in `<stateDir>/events/`:
// - `log-id`: a random id made with the log; a cursor of another log (or of a log since deleted) is `cursor_expired`
// - `sequence`: the highest sequence number reserved so far. Numbers are reserved in blocks before they are handed
//   out, so a crash leaves a gap, never a reused number; a cursor past the reserved range is `cursor_expired`
// - `sessions/<session id>.jsonl`: every event of that session; `all.jsonl`: the all-scope events
//   (`isAllScopeEvent`: summaries, deletions, dialogs) of every session. One `{ sequence, event }` record per line, appended in sequence order
// - `session.deleted` is the last event of its session: it is stored in `all.jsonl` only and removes the session's
//   file, so nothing in the log is named after a deleted session; the session code appends nothing for it afterwards
// - `removeIdleSessionLogs` (at the service's start) removes a session's file not written to for 7 days, but only one
//   begun after `removable-after`, the sequence reserved when removal first ran: older files stay, as does `all.jsonl`.
//   `removed-up-to` holds the highest sequence removed; a session cursor at or below it is `cursor_expired`
// A resume reads its file from the end, in doubling blocks, until it holds a record at or before the cursor: it relies
// on the records of a file being in sequence order.
// Traps: a record torn by a crash is skipped on read, and the next append to its file starts on a fresh line. Replay
// and the switch to live delivery happen in one synchronous step, so no event falls between them or comes twice.
// Cursors are opaque JSON naming their scope kind (and session), so the other kind is refused `invalid_input`.
// Items that grow are replayed step by step, not merged.
// Live events (`LiveEvent`, contract) are delivered and never stored (`publish`): the log keeps in memory the value
// standing of each, by session and kind, and a session subscription gets them right after its replay.
// A session subscription without a cursor replays nothing, so after its live values it gets the dialogs still open: the
// log keeps each `dialog.requested` in memory until its `dialog.ended` (a service restart forgets them, as
// `dialogs.ts` does).
import { randomUUID } from "node:crypto";
import {
  appendFileSync,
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
import { join } from "node:path";

import { EngineError, type Cursor, type EngineEvent, type LiveEvent, type SessionId } from "harness-bridge";

import { NEWLINE, readFileUnlessMissingSync, writeFileByRenameSync } from "../files";
import type { EventScope } from "../wire/protocol";

type WithoutCursor<Event> = Event extends unknown ? Omit<Event, "cursor"> : never;
type StampedEvent = WithoutCursor<EngineEvent>;
/** An event as session code appends it: the log gives it its cursor. */
export type LoggedEvent = Exclude<StampedEvent, LiveEvent>;
type PublishedEvent = Extract<StampedEvent, LiveEvent>;

type DialogRequestedEvent = Extract<LoggedEvent, { type: "dialog.requested" }>;

type EventRecord = { sequence: number; event: StampedEvent };
type DecodedCursor =
  | { scope: "session"; log: string; session: SessionId; sequence: number }
  | { scope: "all"; log: string; sequence: number };
type Subscriber = { scope: EventScope; deliver(event: EngineEvent): void };

const SEQUENCE_BLOCK_SIZE = 1000;
/** What a resume reads of a file's end first. */
export const FIRST_TAIL_BLOCK_BYTES = 64 * 1024;
const IDLE_LOG_LIFETIME_MS = 7 * 24 * 60 * 60 * 1000;
/** Holds the start of a record's line up to the end of its sequence number. */
const RECORD_HEAD_BYTES = 32;
/** JSON holds no raw newline, so this matches only where a record's line starts, a torn one included. */
const RECORD_SEQUENCE = /^\{"sequence":(\d+),/gm;
/** The kinds the engine contract names for `events({ all: true })`. */
const ALL_SCOPE_EVENT_TYPES: ReadonlySet<EngineEvent["type"]> = new Set([
  "session.updated",
  "session.deleted",
  "dialog.requested",
  "dialog.ended",
]);

export class EventLog {
  private readonly subscribers = new Set<Subscriber>();
  private readonly filesWithCheckedEnding = new Set<string>();
  /** The live values standing now, by session, each under its `liveKeyOf`. */
  private readonly liveEvents = new Map<SessionId, Map<string, PublishedEvent>>();
  /** The `dialog.requested` of every dialog not ended yet, by `requestId`, oldest first. */
  private readonly openDialogs = new Map<string, DialogRequestedEvent>();
  private lastSequence: number;
  private reservedSequence: number;
  private removedSequence: number;

  private constructor(
    private readonly directory: string,
    private readonly logId: string,
    reservedSequence: number,
  ) {
    this.lastSequence = reservedSequence;
    this.reservedSequence = reservedSequence;
    this.removedSequence = readSequence(join(directory, "removed-up-to"));
  }

  /** Opens the log in `directory`, creating it when absent. */
  static open(directory: string): EventLog {
    mkdirSync(join(directory, "sessions"), { recursive: true });
    const logIdFile = join(directory, "log-id");
    if (!existsSync(logIdFile)) writeFileSync(logIdFile, randomUUID(), { flag: "wx" });
    const logId = readFileSync(logIdFile, "utf8").trim();
    return new EventLog(directory, logId, readSequence(join(directory, "sequence")));
  }

  /** Removes the session files that are idle and were begun after removal first ran. */
  removeIdleSessionLogs(): void {
    const removableAfterFile = join(this.directory, "removable-after");
    if (!existsSync(removableAfterFile)) writeSequence(removableAfterFile, this.reservedSequence);
    const removableAfter = readSequence(removableAfterFile);
    const sessions = join(this.directory, "sessions");
    const idleFiles = readdirSync(sessions)
      .map((name) => join(sessions, name))
      .filter((file) => isIdle(file) && (firstSequenceOf(file) ?? 0) > removableAfter);
    if (idleFiles.length === 0) return;

    this.removedSequence = Math.max(this.removedSequence, ...idleFiles.map(lastSequenceOf));
    // Written first: a crash in between must not leave a removed record resumable
    writeSequence(join(this.directory, "removed-up-to"), this.removedSequence);
    for (const file of idleFiles) this.removeFile(file);
  }

  /** Stores `event` and hands it to every subscriber of a scope it belongs to. */
  append(event: LoggedEvent): void {
    const record: EventRecord = { sequence: this.nextSequence(), event };
    const line = `${JSON.stringify(record)}\n`;
    if (event.type === "session.deleted") this.removeFile(this.sessionFile(event.session));
    else this.appendLine(this.sessionFile(event.session), line);
    if (isAllScopeEvent(event)) this.appendLine(this.allFile(), line);
    if (event.type === "dialog.requested") this.openDialogs.set(event.request.requestId, event);
    if (event.type === "dialog.ended") this.openDialogs.delete(event.requestId);
    for (const subscriber of this.subscribers) {
      if (isInScope(event, subscriber.scope)) subscriber.deliver(this.withCursor(record, subscriber.scope));
    }
  }

  /** Hands `event` to the session's subscribers and keeps it, in place of its kind's earlier value, for later ones. */
  publish(session: SessionId, event: LiveEvent): void {
    const stamped: PublishedEvent = { ...event, session, at: new Date().toISOString() };
    const standing = this.liveEvents.get(session) ?? new Map<string, PublishedEvent>();
    const key = liveKeyOf(event);
    if (liveValueOf(event) === null) {
      if (!standing.delete(key)) return;
    } else standing.set(key, stamped);
    if (standing.size === 0) this.liveEvents.delete(session);
    else this.liveEvents.set(session, standing);
    for (const { scope, deliver } of this.subscribers) {
      if (isInScope(stamped, scope)) deliver(this.withCursor({ sequence: this.lastSequence, event: stamped }, scope));
    }
  }

  /** Ends every live value of `session`: its subscribers hear `null` for each. */
  clearLive(session: SessionId): void {
    for (const event of [...(this.liveEvents.get(session)?.values() ?? [])]) this.publish(session, endOf(event));
  }

  /** The cursor of now: resuming from it delivers exactly the scope's events appended after this call. */
  currentCursor(scope: EventScope): Cursor {
    return this.cursorAt(this.lastSequence, scope);
  }

  /**
   * Delivers the scope's events after `from` (none without it), a session's live values and, without `from`, its open
   * dialogs, then every new event as it is appended, until the returned function ends the subscription. Throws `invalid_input` / `cursor_expired` for a cursor it cannot resume.
   */
  subscribe(scope: EventScope, from: Cursor | undefined, deliver: (event: EngineEvent) => void): () => void {
    if (from !== undefined) {
      const after = this.sequenceToResume(scope, from);
      // A cursor of now is common, and reading a long session's file blocks the service
      const records = after === this.lastSequence ? [] : this.readRecordsAfter(scope, after);
      for (const record of records) deliver(this.withCursor(record, scope));
    }
    if ("session" in scope) {
      const live = this.liveEvents.get(scope.session)?.values() ?? [];
      const dialogs = from === undefined ? this.openDialogsOf(scope.session) : [];
      for (const event of [...live, ...dialogs]) deliver(this.withCursor({ sequence: this.lastSequence, event }, scope));
    }
    const subscriber: Subscriber = { scope, deliver };
    this.subscribers.add(subscriber);
    return () => this.subscribers.delete(subscriber);
  }

  private openDialogsOf(session: SessionId): DialogRequestedEvent[] {
    return [...this.openDialogs.values()].filter((event) => event.session === session);
  }

  private nextSequence(): number {
    this.lastSequence += 1;
    if (this.lastSequence > this.reservedSequence) {
      this.reservedSequence += SEQUENCE_BLOCK_SIZE;
      writeSequence(join(this.directory, "sequence"), this.reservedSequence);
    }
    return this.lastSequence;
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

  private readRecordsAfter(scope: EventScope, after: number): EventRecord[] {
    const file = "session" in scope ? this.sessionFile(scope.session) : this.allFile();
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
        if (start === 0 || holdsRecordUpTo(lines, after)) return recordsAfter(lines, after);
      }
    } finally {
      closeSync(descriptor);
    }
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

  private appendLine(file: string, line: string): void {
    if (!this.filesWithCheckedEnding.has(file)) {
      if (endsInTornLine(file)) appendFileSync(file, "\n");
      this.filesWithCheckedEnding.add(file);
    }
    appendFileSync(file, line);
  }

  private removeFile(file: string): void {
    rmSync(file, { force: true });
    this.filesWithCheckedEnding.delete(file);
  }

  private sessionFile(session: SessionId): string {
    return join(this.directory, "sessions", `${encodeURIComponent(session)}.jsonl`);
  }

  private allFile(): string {
    return join(this.directory, "all.jsonl");
  }
}

/** What names a live value within its session: a new event under the same key replaces it. */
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

/** A record, or `null` for an empty line or one a crash tore. */
function parseRecord(line: string): EventRecord | null {
  if (line === "") return null;
  try {
    return JSON.parse(line) as EventRecord;
  } catch {
    return null;
  }
}

/** Whether the first whole record of `lines` is at or before `sequence`, so no later record is missing from them. */
function holdsRecordUpTo(lines: string[], sequence: number): boolean {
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

function endsInTornLine(file: string): boolean {
  if (!existsSync(file)) return false;
  const descriptor = openSync(file, "r");
  try {
    const size = fstatSync(descriptor).size;
    if (size === 0) return false;
    const lastByte = Buffer.alloc(1);
    readSync(descriptor, lastByte, 0, 1, size - 1);
    return lastByte[0] !== NEWLINE;
  } finally {
    closeSync(descriptor);
  }
}

function isIdle(file: string): boolean {
  return Date.now() - statSync(file).mtimeMs > IDLE_LOG_LIFETIME_MS;
}

function sequencesIn(text: string): number[] {
  return Array.from(text.matchAll(RECORD_SEQUENCE), (match) => Number(match[1]));
}

/** `undefined` when the file starts with no record. */
function firstSequenceOf(file: string): number | undefined {
  const descriptor = openSync(file, "r");
  try {
    const head = Buffer.alloc(RECORD_HEAD_BYTES);
    const length = readSync(descriptor, head, 0, head.length, 0);
    return sequencesIn(head.toString("utf8", 0, length))[0];
  } finally {
    closeSync(descriptor);
  }
}

function lastSequenceOf(file: string): number {
  return sequencesIn(readFileSync(file, "utf8")).at(-1)!;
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

/** Written by rename, so a crash never leaves a half-written number. */
function writeSequence(file: string, sequence: number): void {
  writeFileByRenameSync(file, String(sequence));
}
