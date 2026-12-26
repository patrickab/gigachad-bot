/**
 * A thread coder's tool outbox: what its tools (`actions/agent-tools.ts`, in the tool server's process) hand to the task
 * runner, which alone writes the task log. The runner drains it at each run end and records every line.
 * - File `<dir>/<id>.outbox.jsonl` beside the task log, one append per line, so writers never tear a line
 * - A drain answers the complete lines after `<outbox>.read` (bytes drained, the inbox's sidecar of
 *   `session-inbox.ts`) and moves it past them: each line is answered once; a line still being written waits
 * - `decideNote` and `decideAsk` are the one check of a coder's `factory_note` and `factory_ask_supervisor` call, for
 *   both hosts (Pi's `pi/task-session.ts`, the thread's `actions/agent-tools.ts`): they hold every shared refusal text in
 *   the Pi tool's order; each host keeps where its inputs come from and how it records the outcome (the tools' declarations
 *   and answer texts: `coder-tools.ts`)
 * - An accepted ask ends the coder's turn. `askTurnRefusal` is why it could not: the Pi tool checks it itself, a
 *   thread's before the call runs (`thread-task.ts`), which ends the turn at the step that left an ask here
 */
import { appendFile, mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { DecisionAsk, NoteData } from "../answers.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { decisionAsk, renderDecisionAsk, type AskParams } from "../base/decision-ask.ts";
import { readInboxOffset, writeInboxOffset } from "./session-inbox.ts";
import type { Snapshot } from "./state.ts";
import type { TaskRecord } from "./tasks.ts";
import { errorText, ifMissing, jsonLines } from "../base/util.ts";

/** `question`: the rendered text, as Pi's `factory_ask_supervisor` records it; `ask`: the structured ask, if any. */
export type OutboxLine = { kind: "ask"; question: string; ask: DecisionAsk | null } | { kind: "note"; note: NoteData };

/** What a `factory_note` call amounts to: its refusal, the note to record, or the handover to make. */
export type NoteOutcome = { refusal: string } | { note: NoteData } | { handover: { wave: string; from: string; receiver: string; text: string } };

/** What a `factory_ask_supervisor` call amounts to: its refusal, or the question text to ask with its structured ask. */
export type AskOutcome = { refusal: string } | { question: string; ask: DecisionAsk | null };

const isBlank = (value: string) => value.trim() === "";

/** Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only). */
export function decideNote({ kind, text, task: receiver, point }: NoteData, snapshot: Snapshot | undefined, task: Pick<TaskRecord, "id" | "wave"> | undefined): NoteOutcome {
  if (snapshot === undefined) return { refusal: "only the coder of a task may note" };
  if (isBlank(text)) return { refusal: "text must not be empty" };
  if (point !== undefined && kind !== "left") return { refusal: "point names a listed point of a left note only: leave it out" };
  if (kind === "handover") {
    if (receiver === undefined || isBlank(receiver)) return { refusal: "a handover needs task: the key of the wave's task it goes to" };
    if (task?.wave == null) return { refusal: "this task belongs to no wave: name the point in your last message" };
    return { handover: { wave: task.wave, from: task.id, receiver: receiver.trim(), text } };
  }
  if (receiver !== undefined) return { refusal: "task names the receiver of a handover only: leave it out" };
  if (kind !== "left") return { note: { kind, text } };
  if (point === undefined || isBlank(point)) return { refusal: "a left note needs point: the id of the listed point you leave" };
  if (!snapshot.task.request.includes(`[${point}]`)) return { refusal: `your request lists no point [${point}]` };
  return { note: { kind, text, point } };
}

/** Checks a coder's ask against its task's state: only a running task's coder asks, a structured ask must be valid. */
export function decideAsk(params: AskParams, snapshot: Snapshot | undefined): AskOutcome {
  if (snapshot?.state !== "running") return { refusal: "only the coder of a running task may ask" };
  let ask: DecisionAsk | null;
  try {
    ask = decisionAsk(params);
  } catch (error) {
    return { refusal: errorText(error) };
  }
  return { question: ask ? renderDecisionAsk(ask) : params.question, ask };
}

/** Why an ask that is otherwise fine could not end the turn; null when it can. `callCount`: the calls of its message. */
export function askTurnRefusal(callCount: number, hasPendingMessages: boolean): string | null {
  if (callCount > 1) return "call it alone, with no other tool call in the same message: the turn could not end with it";
  if (hasPendingMessages) return "a message is queued for you: read it first, then ask if the question still stands";
  return null;
}

const outboxPath = (session: AgentSession): string => join(session.dir, `${session.id}.outbox.jsonl`);

export async function appendOutbox(session: AgentSession, line: OutboxLine): Promise<void> {
  await mkdir(session.dir, { recursive: true });
  await appendFile(outboxPath(session), `${JSON.stringify(line)}\n`);
}

/** The complete lines not yet drained, and where they end; null when there is none. */
async function undrained(path: string): Promise<{ lines: OutboxLine[]; end: number } | null> {
  const bytes = await ifMissing(readFile(path), null);
  if (bytes === null) return null;
  const drained = await readInboxOffset(path);
  const end = bytes.lastIndexOf(0x0a) + 1;
  if (end <= drained) return null;
  return { lines: jsonLines<OutboxLine>(bytes.subarray(drained, end).toString("utf8")), end };
}

/** Whether an ask waits for the next drain; drains nothing. */
export async function hasUndrainedAsk(session: AgentSession): Promise<boolean> {
  const waiting = await undrained(outboxPath(session));
  return waiting?.lines.some((line) => line.kind === "ask") ?? false;
}

/** The lines appended since the last drain, oldest first; each line is answered once. */
export async function drainOutbox(session: AgentSession): Promise<OutboxLine[]> {
  const path = outboxPath(session);
  const waiting = await undrained(path);
  if (waiting === null) return [];
  await writeInboxOffset(path, waiting.end);
  return waiting.lines;
}
