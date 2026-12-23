/**
 * A thread coder's tool outbox: what its tools (`pi/agent-tools.ts`, in the tool server's process) hand to the task
 * runner, which alone writes the task log. The runner drains it at each run end and records every line.
 * - File `<dir>/<id>.outbox.jsonl` beside the task log, one append per line, so writers never tear a line
 * - A drain answers the complete lines after `<outbox>.read` (bytes drained, the inbox's sidecar of
 *   `session-inbox.ts`) and moves it past them: each line is answered once; a line still being written waits
 * - `decideNote` and `decideAsk` are the one check of a coder's `factory_note` and `factory_ask_supervisor` call, for
 *   both hosts (Pi's `pi/task-session.ts`, the thread's `pi/agent-tools.ts`): they hold every shared refusal text in
 *   the Pi tool's order; each host keeps where its inputs come from, how it records the outcome and its answer texts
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

const outboxPath = (session: AgentSession): string => join(session.dir, `${session.id}.outbox.jsonl`);

export async function appendOutbox(session: AgentSession, line: OutboxLine): Promise<void> {
  await mkdir(session.dir, { recursive: true });
  await appendFile(outboxPath(session), `${JSON.stringify(line)}\n`);
}

/** The lines appended since the last drain, oldest first; each line is answered once. */
export async function drainOutbox(session: AgentSession): Promise<OutboxLine[]> {
  const path = outboxPath(session);
  const bytes = await ifMissing(readFile(path), null);
  if (bytes === null) return [];
  const drained = await readInboxOffset(path);
  const completeEnd = bytes.lastIndexOf(0x0a) + 1;
  if (completeEnd <= drained) return [];
  await writeInboxOffset(path, completeEnd);
  return jsonLines<OutboxLine>(bytes.subarray(drained, completeEnd).toString("utf8"));
}
