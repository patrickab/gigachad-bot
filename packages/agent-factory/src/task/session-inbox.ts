/**
 * What is read of a task's Pi session from outside it: its factory states, the task it records
 * and its inbox, the file of messages a runner (`runner.ts`) sends to the task's agent.
 * - An inbox line is `{"text": ...}\n`; `<inbox>.read` holds how many bytes were sent, written atomically before the
 *   send, so no line goes out twice (after it for a line taken over into the message pools, `tool-outbox.ts`)
 * - A withdrawn line is blanked in place: the offsets of the lines around it hold
 */
import { open, readFile } from "node:fs/promises";
import { lastSessionEntry, sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { rebuild, type Task } from "./state.ts";
import type { StateData } from "../answers.ts";
import { ifMissing, isRecord, writeAtomic } from "../base/util.ts";

/** The `factory-state` entries of the session file so far: how many, and the data of the last one. */
export async function readFactoryStates(sessionDir: string, sessionId: string): Promise<{ count: number; last: StateData | undefined }> {
  const states = await sessionEntries(await sessionFile({ dir: sessionDir, id: sessionId }), "factory-state");
  return { count: states.length, last: states.at(-1)?.data as StateData | undefined };
}

/** The task as its session records it, `undefined` before its `factory-task` entry is written. */
export async function recordedTask(sessionDir: string, sessionId: string): Promise<Task | undefined> {
  return rebuild(await sessionEntries(await sessionFile({ dir: sessionDir, id: sessionId }), "factory-task"))?.task;
}

/** The branch the task merges into (`Task.mainBranch`), `undefined` before its `factory-task` entry is written. */
export async function taskMainBranch(sessionDir: string, sessionId: string): Promise<string | undefined> {
  return (await recordedTask(sessionDir, sessionId))?.mainBranch;
}

/** The data of the last `factory-state` entry of the session file, `undefined` before the first. */
export async function lastFactoryState(sessionDir: string, sessionId: string): Promise<StateData | undefined> {
  const last = await lastSessionEntry(await sessionFile({ dir: sessionDir, id: sessionId }), "factory-state");
  return last?.data as StateData | undefined;
}

/** The sidecar of an inbox that holds how many of its bytes have been sent to Pi (`<inbox>.read`). */
export function inboxReadPath(inboxPath: string): string {
  return `${inboxPath}.read`;
}

export async function readInboxOffset(inboxPath: string): Promise<number> {
  const text = await readFile(inboxReadPath(inboxPath), "utf8").catch(() => "0");
  const offset = Number(text.trim());
  return Number.isSafeInteger(offset) && offset >= 0 ? offset : 0;
}

/** Atomic: a reader never sees a torn offset. */
export async function writeInboxOffset(inboxPath: string, offset: number): Promise<void> {
  await writeAtomic(inboxReadPath(inboxPath), `${offset}\n`);
}

/** A complete line of a file read by offsets: `start` its first byte, `end` the byte after its newline. */
export interface FileLine {
  line: string;
  start: number;
  end: number;
}

/** The complete lines of the file at `path` after `offset`; a line still being written stays. */
export async function completeLines(path: string, offset: number): Promise<FileLine[]> {
  const bytes = await ifMissing(readFile(path), null);
  if (bytes === null) return [];
  const lines: FileLine[] = [];
  let start = offset;
  for (let newline = bytes.indexOf(0x0a, start); newline !== -1; newline = bytes.indexOf(0x0a, start)) {
    lines.push({ line: bytes.subarray(start, newline).toString("utf8"), start, end: newline + 1 });
    start = newline + 1;
  }
  return lines;
}

/** The message of an inbox line; a line that is no `{"text": ...}` is reported and has none. */
export function inboxLineText(line: string): string | undefined {
  if (line.trim() === "") return undefined;
  try {
    const entry: unknown = JSON.parse(line);
    if (isRecord(entry) && typeof entry.text === "string") return entry.text;
  } catch {
    // reported below
  }
  console.error(`runner: an inbox line that is no {"text": ...}: ${line.slice(0, 200)}`);
  return undefined;
}

/**
 * The first unsent message of the inbox, marked sent (`<inbox>.read` moved past it), for the next runner's prompt;
 * undefined when every line was sent. A broken line before it is passed over.
 */
export async function takeInboxLine(inboxPath: string): Promise<string | undefined> {
  const bytes = await ifMissing(readFile(inboxPath), null);
  if (bytes === null) return undefined;
  for (let start = await readInboxOffset(inboxPath); ; ) {
    const end = bytes.indexOf(0x0a, start) + 1;
    if (end === 0) return undefined;
    const text = inboxLineText(bytes.subarray(start, end).toString("utf8"));
    start = end;
    if (text === undefined) continue;
    await writeInboxOffset(inboxPath, end);
    return text;
  }
}

/**
 * Takes back the caller's own `line` (as appended, newline included) while it is unsent: blanked in place, so the
 * offsets of the lines around it hold and every reader passes over it. An earlier sender's unsent line stays.
 */
export async function withdrawInboxLine(inboxPath: string, line: string): Promise<void> {
  const bytes = await ifMissing(readFile(inboxPath), null);
  const at = bytes?.lastIndexOf(line) ?? -1;
  if (at < (await readInboxOffset(inboxPath))) return;
  const handle = await open(inboxPath, "r+");
  try {
    await handle.write(" ".repeat(Buffer.byteLength(line) - 1), at);
  } finally {
    await handle.close();
  }
}
