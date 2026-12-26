/**
 * The switch to the message pools for coders whose runner is of a release that fetches no pool message (contract
 * coder-build, "The switch"): what waits in the pool is handed to it as that release reads it, a text that opens with
 * its sender's line, through its inbox or as the argument of a new runner (`launch.ts`' `messageTask`).
 * - One caller at a time hands over (`handoverLockPath`), so callers that see the same message send it once. A crash
 *   between the sending and its confirmation repeats that one message
 * - Also reads such a text back (`parseSenderLine`), for messages an older release queued on a pending task
 * - `coder-delivery.ts` calls it and decides which message starts a run
 *
 * Delete it, with `isOlderTaskRunner` (`base/release-roots.ts`), the take-over of queued messages in
 * `wave-task-start.ts` and their uses, once no task or wave runner started from a release without
 * `src/task/coder-messages.ts` lives on any machine and no wave has a pending task with queued messages.
 */
import { join } from "node:path";
import type { PostAddress } from "harness-bridge/message-pools";
import { confirmMessages, pendingMessages } from "../agents/message-client.ts";
import type { PendingMessage } from "../agents/message-host.ts";
import { messageData, parsePost } from "../agents/messages.ts";
import { withLock } from "../base/lock.ts";
import { isOlderTaskRunner } from "../base/release-roots.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { short } from "../base/util.ts";
import { liveRunners, messageTask } from "../task/launch.ts";
import { lastFactoryState } from "../task/session-inbox.ts";
import { tasksDir, type TaskRecord } from "../task/tasks.ts";

type LineSender = "supervisor" | "orchestrator";

const SENDER_LINES: Record<LineSender, string> = { supervisor: "From the supervisor:", orchestrator: "From your orchestrator:" };

/** `text` without its sender line, and who that names; null: it has none. */
export function parseSenderLine(text: string): { sender: LineSender | null; text: string } {
  for (const sender of ["supervisor", "orchestrator"] as const) {
    const opening = `${SENDER_LINES[sender]}\n`;
    if (text.startsWith(opening)) return { sender, text: text.slice(opening.length) };
  }
  return { sender: null, text };
}

const handoverLockPath = (task: string): string => join(tasksDir(), `${task}.handover.lock`);

/** Whether the task's live runner, or without one the next to start, is of a release that fetches no pool message. */
export async function hasOlderRunner(record: TaskRecord): Promise<boolean> {
  const [runner = null] = await liveRunners(record);
  return isOlderTaskRunner(runner, record.wave);
}

/**
 * Hands what waits at `post` to the task's older runner. A live one gets every message, but none while the task merges.
 * A task at rest gets them only when one takes it up (`findStarting`), which then goes first: that runner takes its
 * argument as the answer the task waits for.
 */
export async function handOverToOlderCoder(
  record: TaskRecord,
  post: PostAddress,
  findStarting: (waiting: readonly PendingMessage[]) => Promise<PendingMessage | undefined>,
  env: RunnerEnv | undefined,
): Promise<void> {
  await withLock(handoverLockPath(record.id), `the messages of task ${short(record.id)} are being handed over`, Infinity, async () => {
    const waiting = await pendingMessages(post);
    for (const pending of await messagesToHandOver(record, waiting, findStarting)) {
      await messageTask(record, textForOlderCoder(pending), env);
      await confirmMessages(post, [pending.message.id]);
    }
  });
}

async function messagesToHandOver(
  record: TaskRecord,
  waiting: readonly PendingMessage[],
  findStarting: (waiting: readonly PendingMessage[]) => Promise<PendingMessage | undefined>,
): Promise<readonly PendingMessage[]> {
  if (waiting.length === 0) return [];
  const state = (await lastFactoryState(record.sessionDir, record.sessionId))?.state;
  if (state === "merging") return [];
  const isRunnerLive = (await liveRunners(record)).length > 0;
  if (isRunnerLive) return waiting;
  const starting = await findStarting(waiting);
  if (starting === undefined) return [];
  return [starting, ...waiting.filter((pending) => pending !== starting)];
}

/** Only a message of another kind than a plain word or an answer needs the pools' whole text, which tells its kind. */
function textForOlderCoder({ message, text }: PendingMessage): string {
  const isOrchestrators = messageData(message).author === undefined && parsePost(message.from)?.role === "orchestrator";
  const senderLine = SENDER_LINES[isOrchestrators ? "orchestrator" : "supervisor"];
  const isPlainWord = message.kind === "message" || message.kind === "answer";
  return `${senderLine}\n${isPlainWord ? message.text : text}`;
}
