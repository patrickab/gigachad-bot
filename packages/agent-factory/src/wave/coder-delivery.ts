/**
 * How what is said to a coder gets into its pool, and what a waiting message sets off (contract coder-build,
 * "Delivery").
 * - The task's runner fetches the messages itself: here a live one is only signalled, and a task at rest that one of
 *   them takes up (`takesUp`) gets a runner with `MESSAGES_COMMAND`, under the task lock, so several callers start one
 * - The tool server usually sees a message before `tasks.message` goes on, and holds the lock then. Whoever said it waits
 *   for the outcome (`sayToTask`) and starts the runner itself when none came up, so it learns why none starts
 * - A user's Pi that works the task holds its lock and fetches as a runner does: it is signalled, and none is started
 * - A task whose wave has left building is started for nothing but the answer to its question, as `tasks.message` is
 *   refused (`refusal`)
 * - A runner of an older release fetches none: it is handed them (`older-coders.ts`), which takes until it has read
 *   them. The tool server does not wait for that: its look would serve no other post meanwhile
 * - Whatever is missed here, a message stored as the runner left included, the tool server's repeated look finds
 *   (`actions/thread-supervisors.ts`), which calls the same function
 * Works with `coder-seat.ts` (pool and addresses) and `agents/message-client.ts`; never call it from a kind of pool.
 */
import type { MessageId, PostAddress } from "harness-bridge/message-pools";
import { sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { openQuestions, pendingMessages, pendingPosts, postMessage, say, standingChanged } from "../agents/message-client.ts";
import type { PendingMessage } from "../agents/message-host.ts";
import { parsePost, poolName, postAddress, type PostRef } from "../agents/messages.ts";
import { unlockFile } from "../base/lock.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { errorText, FactoryError, isBusy, short } from "../base/util.ts";
import { takesUp } from "../task/coder-messages.ts";
import { liveRunners, RUNNER_START_WAIT_MS, sendCommand } from "../task/launch.ts";
import { rebuild, type Snapshot } from "../task/state.ts";
import { isHeldByPi, lockTask, readStoredTask, signalTaskChanged, taskLockPath, type TaskRecord } from "../task/tasks.ts";
import { coderSeat, type CoderSeat } from "./coder-seat.ts";
import { handOverToOlderCoder, hasOlderRunner } from "./older-coders.ts";
import { readWave } from "./wave-store.ts";
import { taskView } from "./wave-views.ts";

const LOCK_POLL_MS = 50;

/** Who says something to a coder through a factory action. */
export type Speaker = "owner" | "supervisor" | "orchestrator";

type CoderPost = Extract<PostRef, { role: "coder" }>;

/**
 * Says `text` to the coder of a started task, the answer to the question it waits with if any, and has the task take it.
 * Throws when the runner it needs does not start; the message stays in the pool then. A lock held without a runner for
 * longer than `RUNNER_START_WAIT_MS` leaves the message to the tool server's look.
 */
export async function sayToTask(record: TaskRecord, text: string, speaker: Speaker, env: RunnerEnv | undefined): Promise<void> {
  const { post } = await sayToStartedCoder(record, text, speaker);
  if (await hasOlderRunner(record)) return handOver(record, post, env);
  const deadline = Date.now() + RUNNER_START_WAIT_MS;
  while (!(await wakeCoder(record, post, env)) && Date.now() < deadline) await Bun.sleep(LOCK_POLL_MS);
}

/** Says `text` to the coder of a started task, the answer to the question it waits with if any; its pool has it then. */
export async function sayToStartedCoder(record: TaskRecord, text: string, speaker: Speaker): Promise<CoderSeat> {
  const seat = await coderSeat(record);
  if (seat === null) throw new FactoryError("refused", `the wave of task ${short(record.id)} was removed: its coder takes no more messages`);
  await sayToCoder(seat, text, speaker, await questionToAnswer(record, seat));
  return seat;
}

/**
 * Stores `text` in the coder's pool from its partner's address and tells an orchestrator that did not write it itself.
 * `question`: as `say` takes it.
 */
export async function sayToCoder(seat: CoderSeat, text: string, speaker: Speaker, question?: MessageId | null): Promise<void> {
  const { pool, partner, post } = seat;
  const author = speaker === "orchestrator" ? undefined : speaker;
  await say({ pool, from: partner, to: post, text, author, question });
  if (author !== undefined) await tellOrchestrator(seat, author, text);
}

/** A plain message without `author`: the orchestrator reads it in its running or next turn and is not woken. */
async function tellOrchestrator(seat: CoderSeat, author: "owner" | "supervisor", text: string): Promise<void> {
  const partner = parsePost(seat.partner);
  const coder = parsePost(seat.post);
  if (partner?.role !== "orchestrator" || coder?.role !== "coder" || !("key" in coder)) return;
  const pool = poolName({ kind: "orchestrator", wave: partner.wave });
  const from = postAddress({ role: "supervisor", pool });
  await postMessage({ kind: "message", pool, from, to: seat.partner, text: `The ${author} said this to the coder of task ${coder.key}, which gets it without you:\n${text}` });
}

/** The open question the task waits with; null: it was closed already; undefined: the task waits with none the pools know. */
async function questionToAnswer(record: TaskRecord, seat: CoderSeat): Promise<MessageId | null | undefined> {
  const asked = (await readSnapshot(record))?.questionMessage;
  if (asked === undefined) return undefined;
  return (await openQuestions(seat.partner)).find(({ id }) => id === asked)?.id ?? null;
}

const readSnapshot = async ({ sessionDir, sessionId }: TaskRecord): Promise<Snapshot | undefined> => rebuild(await sessionEntries(await sessionFile({ dir: sessionDir, id: sessionId })));

/** The tasks this process hands messages to beside `deliverToCoderPost`: a runner that reads nothing collects no second one. */
const handoversUnderWay = new Set<string>();

/**
 * Has the task of the coder at `address` take what waits there. A task without a record gets it at its start. A handover
 * to a runner of an older release goes on after the call, its failure told to `onHandoverError`.
 */
export async function deliverToCoderPost(address: PostAddress, post: CoderPost, onHandoverError: (error: unknown) => void): Promise<void> {
  const record = await taskOfPost(post);
  if (record === null) {
    // The pools send back what waits for a dropped or deleted task only once somebody asks for it.
    await pendingMessages(address);
    return;
  }
  if (!(await hasOlderRunner(record))) return void (await wakeCoder(record, address, undefined));

  if (handoversUnderWay.has(record.id)) return;
  handoversUnderWay.add(record.id);
  void handOver(record, address, undefined)
    .catch(onHandoverError)
    .finally(() => handoversUnderWay.delete(record.id));
}

/** null: the task has not started, or it or its wave was removed. */
async function taskOfPost(post: CoderPost): Promise<TaskRecord | null> {
  if ("task" in post) return readStoredTask(post.task);
  try {
    const { fold } = await readWave(post.wave);
    const task = fold.tasks.find(({ key }) => key === post.key);
    return task === undefined ? null : await readStoredTask(task.id);
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return null;
    throw error;
  }
}

const handOver = (record: TaskRecord, post: PostAddress, env: RunnerEnv | undefined): Promise<void> =>
  handOverToOlderCoder(record, post, (waiting) => startingMessage(record, waiting), env);

/**
 * Has the task take what waits at `post`: its live runner, or the Pi that works it, is signalled, a task at rest is
 * started if a message takes it up. False: another process holds the task lock, so whether a runner starts is open.
 */
async function wakeCoder(record: TaskRecord, post: PostAddress, env: RunnerEnv | undefined): Promise<boolean> {
  if ((await liveRunners(record)).length > 0) {
    signalTaskChanged(record.id);
    return true;
  }
  try {
    await lockTask(record.id);
  } catch (error) {
    if (!isBusy(error)) throw error;
    const isWorkedInPi = await isHeldByPi(record.id);
    if (isWorkedInPi) signalTaskChanged(record.id);
    return isWorkedInPi;
  }
  try {
    const starting = await startingMessage(record, await pendingMessages(post));
    if (starting !== undefined) {
      // Loaded here: the module that runs a coder's thread is large, and every read of the tasks reaches this file.
      const { MESSAGES_COMMAND } = await import("../task/thread-task.ts");
      await sendCommand(record, MESSAGES_COMMAND, env);
    }
    return true;
  } finally {
    // A lock handed to the runner stays with it.
    await unlockFile(taskLockPath(record.id));
  }
}

/**
 * The oldest of `waiting` that takes up the task at rest; undefined when none does or the task takes no more work. One
 * in `handledMessages` started its run already: it waits for the next run, and only the runner confirms it, once the
 * coder has it.
 */
async function startingMessage(record: TaskRecord, waiting: readonly PendingMessage[]): Promise<PendingMessage | undefined> {
  if (waiting.length === 0) return undefined;
  const snapshot = await readSnapshot(record);
  const task = { state: snapshot?.state ?? null, stateAt: snapshot?.at ?? null, questionMessage: snapshot?.questionMessage, isWaveTask: record.wave !== null };
  const handled = new Set<string>(snapshot?.handledMessages);
  const starting = waiting.find(({ message }) => !handled.has(message.id) && takesUp(task, message));
  if (starting === undefined) return undefined;
  const takesMessages = (await taskView(record)).actions.includes("tasks.message");
  return takesMessages ? starting : undefined;
}

/** Sends back at once what still waits for a coder that ended. Best effort: the tool server's look does it as well. */
export async function returnMessagesOfEnded(post: PostAddress): Promise<void> {
  try {
    const isWaitedFor = (await pendingPosts()).includes(post);
    if (isWaitedFor) await standingChanged(post);
  } catch (error) {
    console.error(`factory: telling the message pools that ${post} ended: ${errorText(error)}`);
  }
}
