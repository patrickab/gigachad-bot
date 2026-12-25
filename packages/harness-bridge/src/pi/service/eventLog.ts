// The Pi service's durable event log: every `EngineEvent` the service's session code appends, readable by scope from a
// cursor or from now. Lives in `<stateDir>/events/`:
// - `log-id`: a random id made with the log; a cursor of another log (or of a log since deleted) is `cursor_expired`
// - `sequence`: the highest sequence number reserved so far. Numbers are reserved in blocks before they are handed
//   out, so a crash leaves a gap, never a reused number; a cursor past the reserved range is `cursor_expired`
// - `sessions/<session id>.jsonl`: every event of that session; `all.jsonl`: the all-scope events
//   (`isAllScopeEvent`: summaries, deletions, dialogs) of every session. One `{ sequence, event }` record per line, appended in sequence order
// - `session.deleted` is the last event of its session: it is stored in `all.jsonl` only and removes the session's
//   file, so nothing in the log is named after a deleted session; the session code appends nothing for it afterwards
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
  readFileSync,
  readSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";

import { EngineError, type Cursor, type EngineEvent, type LiveEvent, type SessionId } from "harness-bridge";

import { NEWLINE, readFileUnlessMissingSync, writeFileByRenameSync } from "../files";

export type EventScope = { session: SessionId } | { all: true };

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

  private constructor(
    private readonly directory: string,
    private readonly logId: string,
    reservedSequence: number,
  ) {
    this.lastSequence = reservedSequence;
    this.reservedSequence = reservedSequence;
  }

  /** Opens the log in `directory`, creating it when absent. */
  static open(directory: string): EventLog {
    mkdirSync(join(directory, "sessions"), { recursive: true });
    const logIdFile = join(directory, "log-id");
    if (!existsSync(logIdFile)) writeFileSync(logIdFile, randomUUID(), { flag: "wx" });
    const logId = readFileSync(logIdFile, "utf8").trim();
    return new EventLog(directory, logId, readReservedSequence(join(directory, "sequence")));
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
      const records = after === this.lastSequence ? [] : this.readRecords(scope);
      for (const record of records) {
        if (record.sequence > after) deliver(this.withCursor(record, scope));
      }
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
      writeReservedSequence(join(this.directory, "sequence"), this.reservedSequence);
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
    if (!isFromThisLog) throw new EngineError("cursor_expired", `Cursor ${from} is no longer in the event log`);
    return cursor.sequence;
  }

  private readRecords(scope: EventScope): EventRecord[] {
    const file = "session" in scope ? this.sessionFile(scope.session) : this.allFile();
    const content = readFileUnlessMissingSync(file);
    if (content === undefined) return [];
    const lines = content.split("\n");
    return lines.flatMap((line) => {
      const record = parseRecord(line);
      return record === null ? [] : [record];
    });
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

function readReservedSequence(file: string): number {
  const content = readFileUnlessMissingSync(file);
  if (content === undefined) return 0;
  const reserved = Number(content);
  if (!Number.isInteger(reserved) || reserved < 0) {
    throw new Error(`The event log's sequence file ${file} holds no sequence number`);
  }
  return reserved;
}

/** Written by rename, so a crash never leaves a half-written number. */
function writeReservedSequence(file: string, reserved: number): void {
  writeFileByRenameSync(file, String(reserved));
}
