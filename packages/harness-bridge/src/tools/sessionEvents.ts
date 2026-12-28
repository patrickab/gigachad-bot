// Server-sent events for sessions the engine does not wake: wake lines, status lines and notices, which a client can
// resume from a cursor while they are kept, and offered pool messages, which are not kept.
import { randomBytes } from "node:crypto";
import type { Json } from "../contract";
import type { OfferedMessage } from "../messagePools/sessionDelivery";

const KEPT_ENTRIES_PER_SESSION = 1000;

export type SessionEvent =
  | { event: "wake"; data: { line: string } }
  | { event: "thread-item"; data: Json };

type Entry = SessionEvent & { cursor: string };
type SessionStream = { entries: Entry[]; readers: Set<ReadableStreamDefaultController<Uint8Array>> };

const encoder = new TextEncoder();

export class SessionEvents {
  private readonly runId = randomBytes(8).toString("hex");
  private sequence = 0;
  private readonly sessions = new Map<string, SessionStream>();

  append(session: string, event: SessionEvent): void {
    const stream = this.sessionStream(session);
    this.sequence += 1;
    const entry = { ...event, cursor: `${this.runId}-${this.sequence}` };
    stream.entries.push(entry);
    if (stream.entries.length > KEPT_ENTRIES_PER_SESSION) stream.entries.shift();
    const encoded = encodeEntry(entry);
    for (const reader of stream.readers) reader.enqueue(encoded);
  }

  /** Sends `message` to the streams of `session` that are open now, without a cursor. */
  offer(session: string, message: OfferedMessage): void {
    const encoded = encodeEvent("message", message);
    for (const reader of this.sessions.get(session)?.readers ?? []) reader.enqueue(encoded);
  }

  /**
   * An event stream of `session`'s entries from now on, first replaying the kept entries after `lastEventId`.
   * `undefined` when `lastEventId` is a cursor these streams cannot resume from.
   */
  open(session: string, lastEventId: string | null): ReadableStream<Uint8Array> | undefined {
    const stream = this.sessionStream(session);
    const replay = lastEventId === null ? [] : entriesAfter(stream.entries, lastEventId);
    if (replay === undefined) return undefined;
    let reader: ReadableStreamDefaultController<Uint8Array>;
    return new ReadableStream<Uint8Array>({
      start(controller) {
        reader = controller;
        // A comment first, so the response headers reach the client before the first entry.
        controller.enqueue(encoder.encode(": connected\n\n"));
        for (const entry of replay) controller.enqueue(encodeEntry(entry));
        stream.readers.add(controller);
      },
      cancel() {
        stream.readers.delete(reader);
      },
    });
  }

  /** Ends every open stream. */
  close(): void {
    for (const stream of this.sessions.values()) {
      for (const reader of stream.readers) reader.close();
      stream.readers.clear();
    }
  }

  private sessionStream(session: string): SessionStream {
    let stream = this.sessions.get(session);
    if (stream === undefined) {
      stream = { entries: [], readers: new Set() };
      this.sessions.set(session, stream);
    }
    return stream;
  }
}

function entriesAfter(entries: Entry[], cursor: string): Entry[] | undefined {
  const index = entries.findIndex((entry) => entry.cursor === cursor);
  return index === -1 ? undefined : entries.slice(index + 1);
}

function encodeEntry({ cursor, event, data }: Entry): Uint8Array {
  return encodeEvent(event, data, cursor);
}

function encodeEvent(event: string, data: Json, cursor?: string): Uint8Array {
  const idLine = cursor === undefined ? "" : `id: ${cursor}\n`;
  return encoder.encode(`${idLine}event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}
