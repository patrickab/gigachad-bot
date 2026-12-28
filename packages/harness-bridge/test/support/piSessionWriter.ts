// Writes a session file in Pi's format for tests: the header, then entries with counted ids, each the child of the one
// before unless the test branches off an earlier entry.
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Json, SessionId } from "harness-bridge";

const DEFAULT_STARTED_AT = new Date("2026-01-01T00:00:00.000Z");
const ENTRY_SPACING_MS = 1_000;

export type Fields = { [key: string]: Json };

type SessionHeader = { id?: string; workspace?: string; startedAt?: Date; parentSession?: string };
/** Where an entry differs from the next counted one, a second after the last. */
type EntryOverrides = { id?: string; timestampMs?: number };

export class PiSessionWriter {
  readonly sessionId: SessionId;
  #records: Fields[];
  #leafId: string | null = null;
  #entryCount = 0;
  #clockMs: number;

  constructor({ id = crypto.randomUUID(), workspace = "/work", startedAt = DEFAULT_STARTED_AT, parentSession }: SessionHeader = {}) {
    this.sessionId = id as SessionId;
    this.#clockMs = startedAt.getTime();
    const parent: Fields = parentSession === undefined ? {} : { parentSession };
    this.#records = [{ type: "session", version: 3, id, timestamp: startedAt.toISOString(), cwd: workspace, ...parent }];
  }

  /** A writer of further entries only, chained to the last entry of the session file `content`. */
  static continuing(content: string): PiSessionWriter {
    const records = content.split("\n").filter((line) => line !== "").map((line) => JSON.parse(line) as Fields);
    const entries = records.filter((record) => record.type !== "session");
    const writer = new PiSessionWriter();
    writer.#records = [];
    writer.#entryCount = entries.length;
    writer.#leafId = (entries.at(-1)?.id as string | undefined) ?? null;
    return writer;
  }

  append(type: string, fields: Fields, { id = this.#nextId(), timestampMs = this.#tick() }: EntryOverrides = {}): string {
    const place = { id, parentId: this.#leafId, timestamp: new Date(timestampMs).toISOString() };
    // Pi writes a custom entry's type and data before its place in the tree.
    this.#records.push(type === "custom" ? { type, ...fields, ...place } : { type, ...place, ...fields });
    this.#leafId = id;
    return id;
  }

  /** A message entry, its message stamped with the entry's time. */
  message(message: Fields, { id, timestampMs = this.#tick() }: EntryOverrides = {}): string {
    return this.append("message", { message: { ...message, timestamp: timestampMs } }, { id, timestampMs });
  }

  user(content: Json, overrides?: EntryOverrides): string {
    return this.message({ role: "user", content }, overrides);
  }

  assistant(content: Json, stopReason = "stop", usage: Fields = usageOf(10, 5, 0.01), errorMessage?: string): string {
    const fields: Fields = { role: "assistant", content, stopReason, usage, provider: "fake", model: "fake-model" };
    return this.message(errorMessage === undefined ? fields : { ...fields, errorMessage });
  }

  branchFrom(entryId: string | null): void {
    this.#leafId = entryId;
  }

  messageTimestampOf(entryId: string): number {
    const entry = this.#records.find((record) => record.id === entryId) as { message: { timestamp: number } };
    return entry.message.timestamp;
  }

  content(): string {
    return this.#records.map((record) => `${JSON.stringify(record)}\n`).join("");
  }

  /** Writes `<directory>/<session id>.jsonl` and answers its path. */
  async write(directory: string): Promise<string> {
    await mkdir(directory, { recursive: true });
    const path = join(directory, `${this.sessionId}.jsonl`);
    await writeFile(path, this.content());
    return path;
  }

  #nextId(): string {
    return (++this.#entryCount).toString(16).padStart(8, "0");
  }

  #tick(): number {
    this.#clockMs += ENTRY_SPACING_MS;
    return this.#clockMs;
  }
}

export function usageOf(input: number, output: number, cost: number): Fields {
  return { input, output, cacheRead: 0, cacheWrite: 0, totalTokens: input + output, cost: { total: cost } };
}

export function textPart(value: string): Fields {
  return { type: "text", text: value };
}
