/**
 * A thread coder's tool outbox: what the tools of threads from before the message pools (`actions/agent-tools.ts`, in the
 * tool server's process) hand to the task runner, which alone writes the task log. The runner drains it at each run end.
 * - File `<dir>/<id>.outbox.jsonl` beside the task log, one append per line, so writers never tear a line
 * - A drain answers the complete lines after `<outbox>.read` (bytes drained, the inbox's sidecar of
 *   `session-inbox.ts`) and moves it past them: each line is answered once; a line still being written waits
 * - `takeOverOutbox` and `takeOverMessage` post what older releases wrote (outbox lines, runner inbox lines with a sender
 *   line) into the coder's pool under ids derived from the line, so a repeated takeover stores nothing twice.
 *   Delete `takeOverMessage` with `olderMessage` once no process of a release without `src/task/coder-messages.ts` lives on
 *   any machine; the outbox with `takeOverOutbox` once no unfinished task has a thread granted `factory_ask_supervisor`
 * - A handover never comes here: the task's runner may be of a release whose reader knows none, so the tool posts it
 *   itself (`postNote`)
 * - `decideNote` and `decideAsk` are the check of a coder's `factory_note` and `factory_ask_supervisor` call, which
 *   `actions/agent-tools.ts` runs (the tools' declarations and answer texts: `coder-tools.ts`)
 * - An accepted ask ends the coder's turn. `askTurnRefusal` is why it could not: `thread-task.ts` checks it before the
 *   call runs, and ends the turn at the step that left an ask here
 */
import { appendFile, mkdir } from "node:fs/promises";
import { join } from "node:path";
import type { MessageId, PostAddress } from "harness-bridge/message-pools";
import type { DecisionAsk, NoteData } from "../answers.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { postMessage, say } from "../agents/message-client.ts";
import { derivedMessageId } from "../agents/messages.ts";
import { decisionAsk, renderDecisionAsk, type AskParams } from "../base/decision-ask.ts";
import { completeLines, readInboxOffset, writeInboxOffset } from "./session-inbox.ts";
import type { Snapshot } from "./state.ts";
import type { TaskRecord } from "./tasks.ts";
import { errorText, FactoryError, jsonLines } from "../base/util.ts";

/** `question`: the rendered text; `ask`: the structured ask, if any. */
export type OutboxLine = { kind: "ask"; question: string; ask: DecisionAsk | null } | { kind: "note"; note: NoteData };

/** What a `factory_note` call amounts to: its refusal or the note. */
export type NoteOutcome = { refusal: string } | { note: NoteData };

/** What a `factory_ask_supervisor` call amounts to: its refusal, or the question text to ask with its structured ask. */
export type AskOutcome = { refusal: string } | { question: string; ask: DecisionAsk | null };

const isBlank = (value: string) => value.trim() === "";

/** Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only). */
export function decideNote({ kind, text, task: receiver, point }: NoteData, snapshot: Snapshot | undefined, task: Pick<TaskRecord, "wave"> | undefined): NoteOutcome {
  if (snapshot === undefined) return { refusal: "only the coder of a task may note" };
  if (isBlank(text)) return { refusal: "text must not be empty" };
  if (point !== undefined && kind !== "left") return { refusal: "point names a listed point of a left note only: leave it out" };
  if (kind === "handover") {
    if (receiver === undefined || isBlank(receiver)) return { refusal: "a handover needs task: the key of the wave's task it goes to" };
    if (task?.wave == null) return { refusal: "this task belongs to no wave: name the point in your last message" };
    return { note: { kind, text, task: receiver.trim() } };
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

const undrained = async (path: string) => completeLines(path, await readInboxOffset(path));

/** Whether an ask waits for the next drain; drains nothing. */
export async function hasUndrainedAsk(session: AgentSession): Promise<boolean> {
  const waiting = await undrained(outboxPath(session));
  return waiting.flatMap(({ line }) => jsonLines<OutboxLine>(line)).some((line) => line.kind === "ask");
}

/**
 * The lines appended since the last drain, oldest first; each line is answered once. `take` gets each with its offset
 * before the drain moves past it: a line it fails on comes again.
 */
export async function drainOutbox(session: AgentSession, take: (line: OutboxLine, offset: number) => Promise<void> = async () => {}): Promise<OutboxLine[]> {
  const path = outboxPath(session);
  const drained: OutboxLine[] = [];
  for (const { line, start, end } of await undrained(path)) {
    for (const entry of jsonLines<OutboxLine>(line)) {
      await take(entry, start);
      drained.push(entry);
    }
    await writeInboxOffset(path, end);
  }
  return drained;
}

/** Where a coder writes: what `coderSeat` of the wave area, which lies above this one, answers its host. */
export interface CoderAddresses {
  pool: string;
  post: PostAddress;
  partner: PostAddress;
}

const NOTE_HEADINGS: Record<Exclude<NoteData["kind"], "left">, string> = {
  handover: "Handover",
  contract_change: "Contract change requested",
  risk: "Open risk",
};

/** Posts the old tools' ask and notes to the coder's partner; a `left` note goes to `recordLeft`, which may get it twice. */
export async function takeOverOutbox(session: AgentSession, taskId: string, seat: CoderAddresses, recordLeft: (note: NoteData) => void): Promise<void> {
  await drainOutbox(session, async (line, offset) => {
    if (line.kind === "note" && line.note.kind === "left") return recordLeft(line.note);
    const address = { id: derivedMessageId("coder-outbox", taskId, String(offset)), pool: seat.pool, from: seat.post, to: seat.partner };
    if (line.kind === "ask") {
      const data = line.ask === null ? {} : { data: { ask: line.ask } };
      await postMessage({ ...address, kind: "question", text: line.question, default: null, ...data });
      return;
    }
    await postNote(line.note, seat, address.id);
  });
}

/** Posts a note of the old tool to the coder's partner; a `left` note is the task's own. */
export async function postNote({ kind, text, task: receiver }: NoteData, { pool, post, partner }: CoderAddresses, id?: MessageId): Promise<void> {
  if (kind === "left") throw new Error("a left note goes to the task's log, not to its partner");
  const heading = receiver === undefined ? NOTE_HEADINGS[kind] : `${NOTE_HEADINGS[kind]} for task ${receiver}`;
  await postMessage({ kind: "message", pool, from: post, to: partner, text: `${heading}: ${text}`, ...(id && { id }) });
}

/** The lines by which older releases name a message's sender, above its text. */
export const SENDER_LINES = { supervisor: "From the supervisor:", orchestrator: "From your orchestrator:" };

/** A message to a coder in the form of older releases. */
export interface OlderMessage {
  text: string;
  author?: "supervisor";
  /** Where its line starts in the runner's inbox; absent for a runner's argument. */
  offset?: number;
}

/** The message in `text` when it opens with a sender line, else null: the factory's own words. */
export function olderMessage(text: string): Omit<OlderMessage, "offset"> | null {
  const [firstLine = "", ...rest] = text.trimStart().split("\n");
  const senderLine = firstLine.trimEnd();
  if (senderLine === SENDER_LINES.supervisor) return { author: "supervisor", text: rest.join("\n") };
  return senderLine === SENDER_LINES.orchestrator ? { text: rest.join("\n") } : null;
}

/** Says `message` in the coder's pool; it answers the question the task waits on. */
export async function takeOverMessage(message: OlderMessage, taskId: string, seat: CoderAddresses, snapshot: Pick<Snapshot, "state" | "questionMessage"> | undefined): Promise<void> {
  const { text, author, offset } = message;
  const id = offset === undefined ? {} : { id: derivedMessageId("coder-inbox", taskId, String(offset)) };
  const said = { pool: seat.pool, from: seat.partner, to: seat.post, text, ...(author && { author }), ...id };
  if (snapshot?.state !== "waiting_answer") {
    await say(said);
    return;
  }
  // A question from before the pools is in none: the message must not answer another one.
  const question = (snapshot.questionMessage as MessageId | undefined) ?? null;
  try {
    await say({ ...said, question });
  } catch (error) {
    const isAnsweredMeanwhile = question !== null && error instanceof FactoryError && error.code === "refused";
    if (!isAnsweredMeanwhile) throw error;
    await say({ ...said, question: null });
  }
}
