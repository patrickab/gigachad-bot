/**
 * What a pool message does to the task of its coder (contracts coder-pools and coder-build), pure and without I/O.
 * - Never move or rename this file: a factory root without it is of a release whose runners fetch no pool message, and
 *   its path is how a newer release tells
 * Works with `agents/messages.ts` (who wrote a message) and `launch.ts`, whose `refusesDone` is the same rule for actions.
 */
import type { PoolMessage } from "harness-bridge/message-pools";
import type { State } from "../answers.ts";
import { messageData, parsePool } from "../agents/messages.ts";

/**
 * Whether `message` waiting for the coder of a task AT REST starts a run now.
 * - `state` null: the task has not started, the message waits for its start. `running`: its runner died
 * - `stateAt`: when the task got its state (`Snapshot.at`). A message from before a cancel does not undo it; it is given
 *   with the next run
 * - `questionMessage` absent while `waiting_answer`: the question was asked before the pools, any message answers it
 * - A message of the wave's pool, from another coder or a reviewer, starts nothing: only the coder's partner does
 * - Whether the task's wave still takes work is the caller's to check
 */
export function takesUp(task: { state: State | null; stateAt: string | null; questionMessage?: string; isWaveTask: boolean }, message: PoolMessage): boolean {
  const { state, stateAt, questionMessage, isWaveTask } = task;
  if (state === null || state === "merging") return false;
  if (parsePool(message.pool)?.kind === "wave") return false;
  if (state === "waiting_answer") return questionMessage === undefined || endsPause(questionMessage, message);
  const isDoneInWave = state === "done" && isWaveTask;
  const isFromBeforeCancel = state === "cancelled" && stateAt !== null && message.at <= stateAt;
  return !isDoneInWave && !isFromBeforeCancel && message.kind !== "returned";
}

/** The answer or the return of the open question, or a word of the owner or the supervisor that answers no other one. */
function endsPause(question: string, message: PoolMessage): boolean {
  if (message.kind === "answer") return message.question === question;
  if (message.kind === "returned" && message.original === question) return true;
  return messageData(message).author !== undefined;
}
