/**
 * The steps of a task that read or change its wave: the one lookup of a task (an id or a unique prefix, or a wave and
 * the task's key or id in it; a reading action also takes a key alone), the task lock, and the checked steps start,
 * retry, cancel, remove and message take.
 * - What somebody says to a coder goes into its message pool (`coder-delivery.ts`), for a wave's pending task too
 *   (`queueMessage`): it gets it at its start. The orchestrator of the wave is told what others said
 * - Each step throws the task's `refusal` (`task-views.ts`) for its action before it acts
 * - `cancelTask` stores its request (`requestCancel`), stops a live runner and records the state itself, without a pi-slot or
 *   the engine. A request whose caller died or was refused as `busy` is completed by the task's runner as it ends and by
 *   each look of the wave's runner (`completeRequestedCancels`); a retry of the task ends it
 * - The task's scouts are cancelled by whoever records the cancel, under the task lock and before the request ends; one
 *   that could not be is named to `cancelTask`'s caller, the task stays cancelled
 * - A wave is woken after an action by the one rule of `wakeWave`: the action happened, so a failed wake is only logged
 * - A wave's pending task is dropped in its wave's log instead, and what waited for it waits for what it waited for (`cancelPendingWaveTask`)
 * - A done task of a merged wave has landed whatever its branch holds (`hasLandedWithWave`): removing it drops no work
 * - A task outside a wave never targets an open wave's central branch (invariant 13, `startLoneTask`)
 * - `messageTask` is the checked step. Without a speaker it hands over the factory's own word past the pool, through
 *   `launch.ts`' `messageTask` (imported as `deliverMessage`)
 * - The coder of a dropped or removed task has ended: what still waits for it goes back (`returnMessagesOfEnded`)
 */
import type { StoredSettings, WaveStage, WaveView } from "../answers.ts";
import { deleteTask, messageTask as deliverMessage, launchTask, requireRunnerStarted, stopRunners, type LaunchInput, type RunnerEnv } from "../task/launch.ts";
import { unlockFile } from "../base/lock.ts";
import { checkedOutBranch } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { requireModels } from "../base/models.ts";
import { loadSettings } from "../base/config.ts";
import { resolveSettings, taskCoderTier } from "../base/settings.ts";
import { readFactoryStates } from "../task/session-inbox.ts";
import { postAddress } from "../agents/messages.ts";
import { cancelScouts } from "../agents/scouts.ts";
import { droppedWork, sendToRestingTask } from "../task/task-steps.ts";
import { refusal } from "../task/task-views.ts";
import type { TaskActionName, TaskView } from "../answers.ts";
import { endCancelRequest, isCancelRequested, isHeldByPi, lockTask, readTask, requestCancel, taskByIdOrPrefix, taskLockPath, taskStart, tasksStartingWith, tasksWithIds, type TaskRecord } from "../task/tasks.ts";
import { byId, errorText, FactoryError, isBusy, nonEmpty, oneLine, short, unlessRemoved } from "../base/util.ts";
import { returnMessagesOfEnded, sayToCoder, sayToTask, type Speaker } from "./coder-delivery.ts";
import { coderSeat, waveCoderSeat } from "./coder-seat.ts";
import { waveFinal, type FoldedTask, type NewWaveEvent } from "./wave-record.ts";
import { appendWaveEvents, findWave, listReadableWaves, listWaves, pokeWave, readWave } from "./wave-store.ts";
import { afterWithout } from "./wave-tasks.ts";
import { lookWave, taskView, taskWave, waveTaskViews } from "./wave-views.ts";

/** How long a cancel tries for the task's lock while another action or a look of the wave's runner holds it. */
const CANCEL_LOCK_WAIT_MS = 10_000;

const CANCEL_LOCK_POLL_MS = 100;

/** A wave's task that has not started: its id, its key and its wave. */
export type PendingWaveTask = { id: string; key: string; wave: string };

/** The task whose id is `id` or starts with it: its record, else the first such pending task of the waves. */
export async function findTaskOrPending(id: string): Promise<TaskRecord | PendingWaveTask> {
  try {
    return await taskByIdOrPrefix(id);
  } catch (error) {
    const wanted = nonEmpty(id)?.trim();
    if (!(error instanceof FactoryError) || error.code !== "not_found" || wanted === undefined) throw error;
    for (const file of await listWaves()) {
      const pending = file.fold.tasks.find((task) => !task.started && task.id.startsWith(wanted));
      if (pending !== undefined) return { id: pending.id, key: pending.key, wave: file.declaration.id };
    }
    throw error;
  }
}

export const isPending = (found: TaskRecord | PendingWaveTask): found is PendingWaveTask => "key" in found;

/**
 * The task a reading action names: by its id, the start of it, or its key in a recent or open wave. The full id of a
 * started task reads no wave. A text that fits several tasks is refused with each of them; one that fits none while a
 * wave cannot be read fails naming that wave.
 */
export async function findTaskToRead(name: string): Promise<TaskRecord | PendingWaveTask> {
  const wanted = nonEmpty(name)?.trim();
  if (wanted === undefined) throw new FactoryError("invalid", "the id of a task must not be empty");
  const records = await tasksStartingWith(wanted);
  const exact = records.find((record) => record.id === wanted);
  if (exact !== undefined) return exact;

  const fitting = new Map<string, TaskRecord | PendingWaveTask>();
  const startedIdsOfKey: string[] = [];
  const { waves, unreadable } = await listReadableWaves();
  for (const { declaration, fold } of waves) {
    for (const task of fold.tasks) {
      const isKey = task.key === wanted;
      if (task.started && isKey) startedIdsOfKey.push(task.id);
      if (!task.started && (isKey || task.id.startsWith(wanted))) fitting.set(task.id, { id: task.id, key: task.key, wave: declaration.id });
    }
  }
  const startedOfKey = await tasksWithIds(startedIdsOfKey);
  for (const record of [...records, ...startedOfKey.values()]) fitting.set(record.id, record);

  const [first, ...others] = fitting.values();
  if (first === undefined) {
    if (unreadable.length === 0) throw new FactoryError("not_found", `no task has the key "${wanted}" or an id starting with it`);
    const unreadableWaves = unreadable.map(({ id, why }) => `wave ${id}: ${why}`).join("; ");
    throw new FactoryError("failed", `no readable wave has a task "${wanted}", and not every wave can be read (${unreadableWaves})`);
  }
  if (others.length === 0) return first;
  const named = await Promise.all([first, ...others].map(taskNames));
  throw new FactoryError("invalid", `"${wanted}" fits ${named.length} tasks (${named.join(", ")}): name one by its id, or by wave and key`);
}

/** The task's id, with its key and wave where it has them. */
async function taskNames(task: TaskRecord | PendingWaveTask): Promise<string> {
  if (task.wave === null) return task.id;
  const key = isPending(task) ? task.key : (await unlessRemoved(readWave(task.wave)))?.fold.tasks.find((candidate) => candidate.id === task.id)?.key;
  return key === undefined ? task.id : `${task.id} = ${key} of wave ${short(task.wave)}`;
}

/** The task whose id is `id` or starts with it; a wave's pending task is refused. */
export async function findTask(id: string): Promise<TaskRecord> {
  return requireStarted(await findTaskOrPending(id));
}

/** `found` as a task's record; a wave's pending task is refused. */
export function requireStarted(found: TaskRecord | PendingWaveTask): TaskRecord {
  if (!isPending(found)) return found;
  throw new FactoryError("refused", `task ${short(found.id)} (${found.key} of wave ${short(found.wave)}) has not started yet: tasks.update changes it, tasks.cancel drops it, tasks.message queues a message for it, waves.get shows it`);
}

/** What `tasks.cancel` answers for a wave's pending task. */
export interface PendingCancel {
  wave: WaveView;
  key: string;
  /** The keys of the tasks whose `after` named it: they wait for what it waited for instead. */
  waited: string[];
}

/**
 * Drops a wave's pending task in one compare-and-append: a `tasks` event with it `dropped`, and an `update` per task
 * whose `after` names it, with what it waited for in its place (`afterWithout`): none is stranded, and tasks sharing a
 * file keep their order. Then pokes the wave.
 */
export async function cancelPendingWaveTask({ key, wave }: PendingWaveTask, env: RunnerEnv | undefined): Promise<PendingCancel> {
  const shown = short(wave);
  let waited: string[] = [];
  await appendWaveEvents(wave, async (fold) => {
    if (waveFinal(fold.stage)) throw new FactoryError("refused", `wave ${shown} is ${fold.stage}, its tasks cannot be cancelled`);
    // Found pending by `findTaskOrPending`, and a fold never loses a task.
    const task = fold.tasks.find((candidate) => candidate.key === key)!;
    if (task.dropped) throw new FactoryError("refused", `task ${key} of wave ${shown} is cancelled already`);
    if (task.started || task.launching) throw new FactoryError("refused", `task ${key} of wave ${shown} has started meanwhile: cancel it again once it runs`);
    const waiting = fold.tasks.filter((other) => other.after.includes(key));
    waited = waiting.map((other) => other.key);
    const { states } = await waveTaskViews(fold);
    const reordered: NewWaveEvent[] = waiting.map((other) => ({ kind: "update", key: other.key, after: afterWithout(fold, other, key, states) }));
    return [{ kind: "tasks", tasks: [], dropped: [key] }, ...reordered];
  });
  await wakeWave(wave, env);
  await returnMessagesOfEnded(postAddress({ role: "coder", wave, key }));
  return { wave: (await lookWave(wave)).view, key, waited };
}

/** A task as an action names it: by `id`, or by `wave` and its `key` or `id` in that wave (an orchestrator's call). */
export interface TaskName {
  id?: string;
  wave?: string;
  key?: string;
}

/** The task of `wave` whose key is `name`, else whose id is or starts with it; `not_found` when the wave has none. */
export async function findWaveTask(wave: string, name: string): Promise<{ waveId: string; task: FoldedTask }> {
  const { declaration, fold } = await findWave(wave);
  const waveId = declaration.id;
  const task = fold.tasks.find((candidate) => candidate.key === name) ?? byId(fold.tasks, (candidate) => candidate.id, name, `task of wave ${short(waveId)}`);
  return { waveId, task };
}

/** The id of the task `name` names, exactly one way; a name its wave lacks is `not_found`. */
export async function namedTaskId({ id, wave, key }: TaskName, action: string): Promise<string> {
  const isNamedById = id !== undefined && wave === undefined && key === undefined;
  if (isNamedById) return id;
  const nameInWave = id === undefined ? key : key === undefined ? id : undefined;
  if (wave === undefined || nameInWave === undefined) throw new FactoryError("invalid", `${action} names its task either by id, or by wave and its key or id`);
  return (await findWaveTask(wave, nameInWave)).task.id;
}

/** Throws the task's refusal of `action`. `isWaveResuming`: its blocked wave is being retried and counts as building. */
export async function requireAction(record: TaskRecord, view: TaskView, action: TaskActionName, isWaveResuming = false): Promise<void> {
  let wave = await taskWave(record);
  if (isWaveResuming && wave !== null && wave !== "removed") wave = { ...wave, startsTasks: true };
  const refused = refusal(view, action, wave);
  if (refused !== null) throw refused;
}

/**
 * Runs `act` holding the task lock; a lock `act` handed to a runner stays with it. `check` runs first without the lock
 * (a refusal names the state, not the lock) and again under it.
 */
export async function withTaskLock<T>(record: TaskRecord, check: (view: TaskView) => Promise<void>, act: (view: TaskView) => Promise<T>): Promise<T> {
  await check(await taskView(record));
  await lockTask(record.id);
  try {
    const view = await taskView(record);
    await check(view);
    return await act(view);
  } finally {
    await unlockFile(taskLockPath(record.id));
  }
}

/**
 * Cancels a task (`tasks.cancel` after its state check) and pokes its wave; resolves once the final state is recorded:
 * `cancelled`, or `done` for a task that got there first; answers the task's scouts it could not cancel, each with its
 * error. After a throw the request stands and is completed later.
 */
export async function cancelTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<string[]> {
  await requestCancel(record.id);
  const deadline = Date.now() + CANCEL_LOCK_WAIT_MS;
  let scoutsLeft: string[];
  for (;;) {
    try {
      scoutsLeft = await withoutRunner(record, () => recordCancel(record));
      break;
    } catch (error) {
      const isWorthWaiting = isBusy(error) && Date.now() < deadline && !(await isHeldByPi(record.id));
      if (isWorthWaiting) {
        await Bun.sleep(CANCEL_LOCK_POLL_MS);
        continue;
      }
      if (!isBusy(error)) throw error;
      throw new FactoryError("busy", `${errorText(error)}. The cancel is remembered: ${await whoCompletesCancel(record)}`);
    }
  }
  await wakeOpenWaveOf(record, env);
  return scoutsLeft;
}

/** Who completes the cancel of a task another process still holds. */
async function whoCompletesCancel(record: TaskRecord): Promise<string> {
  if (await isInOpenWave(record)) return "the wave's runner completes it once the task is free";
  return "a runner of the task completes it as it ends, else cancel it again once the task is free";
}

/** Runs `act` holding the task lock once the task's runner, which holds it until it exits, is stopped. */
async function withoutRunner<T>(record: TaskRecord, act: () => Promise<T>): Promise<T> {
  await stopRunners(record);
  await lockTask(record.id);
  try {
    return await act();
  } finally {
    await unlockFile(taskLockPath(record.id));
  }
}

/**
 * Records the cancel, ends the task's scouts and only then its request; the caller holds the task lock and no runner lives.
 * Answers the scouts it could not cancel (`cancelScouts`).
 */
async function recordCancel(record: TaskRecord): Promise<string[]> {
  // Loaded here: the module that runs a coder's thread is large, and every read of the tasks reaches this file.
  const { cancelWithoutRunner } = await import("../task/thread-task.ts");
  await cancelWithoutRunner(record);
  const scoutsLeft = await cancelScouts({ kind: "task", id: record.id });
  await endCancelRequest(record.id);
  return scoutsLeft;
}

/** Completes the cancel asked for the task `id`, if one is; the caller holds the task lock and no other runner lives. */
export async function completeRequestedCancel(id: string): Promise<void> {
  if (isCancelRequested(id)) await recordCancel(await readTask(id));
}

/** Completes the cancels asked for the tasks `ids`; a failed one is told to `log`, and its request stands for the next call. */
export async function completeRequestedCancels(ids: readonly string[], log: (text: string) => void): Promise<void> {
  const requested = await tasksWithIds(ids.filter(isCancelRequested));
  for (const [id, record] of requested) {
    // A retry may have ended the request while an earlier task was stopped: its runner must not be.
    if (!isCancelRequested(id)) continue;
    try {
      // Asked again under the lock, for the same reason.
      await withoutRunner(record, () => completeRequestedCancel(id));
    } catch (error) {
      log(`completing the cancel of task ${short(id)}: ${errorText(error)}`);
    }
  }
}

/**
 * Refuses a task outside a wave whose target is the central branch of a wave not merged or cancelled (invariant 13): the wave
 * would neither wait for it nor watch it, and its gates and reviewer would see a change none of its tasks made.
 */
export async function requireNoOpenWaveCentral(repo: string, target: string): Promise<void> {
  for (const file of await listWaves({ repo, scope: "open" })) {
    const { stage, id, branch } = file.fold;
    if (branch !== target) continue;
    if (waveFinal(stage)) continue;
    throw new FactoryError(
      "refused",
      `${target} is the branch of wave ${short(id)}, which is ${stage}: only the wave's own tasks reach it; give the work to the wave with waves.add`,
    );
  }
}

/**
 * Has the wave `id` looked at after an action on it, by default through a poke of its runner (`wake`). The action has
 * happened already, so a failure is logged and never thrown; it leaves only what the next poke or `waves.retry` sets right.
 */
export async function wakeWave(id: string, env: RunnerEnv | undefined, wake: (id: string, env: RunnerEnv | undefined) => Promise<unknown> = pokeWave): Promise<void> {
  try {
    await wake(id, env);
  } catch (error) {
    console.error(`${new Date().toISOString()} waking wave ${short(id)} failed: ${oneLine(errorText(error))}`);
  }
}

/**
 * After a task of a wave runs again (`tasks.retry`, `tasks.message`): a runner that rested sees it run,
 * so a stuck wave is not taken for interrupted meanwhile.
 */
async function wakeWaveOf(record: TaskRecord, env: RunnerEnv | undefined): Promise<void> {
  if (record.wave !== null) await wakeWave(record.wave, env);
}

/** Wakes the task's wave unless it is merged, cancelled or removed, whose runner would do nothing. */
async function wakeOpenWaveOf(record: TaskRecord, env?: RunnerEnv): Promise<void> {
  if (record.wave === null) return;
  await wakeWave(record.wave, env, async (id) => {
    if (await isInOpenWave(record)) await pokeWave(id, env);
  });
}

/** Whether the task belongs to a wave neither merged, cancelled nor removed; throws when its wave cannot be read. */
async function isInOpenWave(record: TaskRecord): Promise<boolean> {
  const wave = await taskWave(record);
  return wave !== null && wave !== "removed" && !wave.isFinal;
}

/**
 * `tasks.retry` but the poke of its wave: the checks (blocked, cancelled or interrupted, continuable),
 * the end of an earlier cancel's request, `/factory retry` to its session and the wait until its runner started. Throws the refusal, or that the runner did not
 * start, as a `FactoryError`. `waves.retry` retries its interrupted tasks through it and pokes the wave once.
 */
export async function retryRestingTask(record: TaskRecord, env?: RunnerEnv, isWaveResuming = false): Promise<void> {
  // An interrupted task is set right by the session's start (`resumeTask`) before the retry runs; one without a state
  // never started: it gets its start command again.
  const statesBefore = await withTaskLock(record, (view) => requireAction(record, view, "tasks.retry", isWaveResuming), async (view) => {
    const { count } = await readFactoryStates(record.sessionDir, record.sessionId);
    await endCancelRequest(record.id);
    await sendToRestingTask(record, view.state === null ? await taskStart(record) : "/factory retry", env);
    return count;
  });
  await requireRunnerStarted(record, statesBefore);
}

/** Who calls `tasks.message`: the orchestrator through its `factory` tool, the owner or a supervisor through any other call. */
export type MessageSender = "supervisor" | "orchestrator";

/** Who speaks in a call by `sender`: without a calling session (`origin`) that is no orchestrator's, the owner. */
export function speakerOf(sender: MessageSender, origin: string | undefined): Speaker {
  const isOwner = sender === "supervisor" && origin === undefined;
  return isOwner ? "owner" : sender;
}

/** `tasks.message`: the checks, then the text said to the coder, then its wave poked. `speaker` absent: the factory's own word. `question`: as `sayToTask`. */
export async function messageTask(record: TaskRecord, text: string, env: RunnerEnv | undefined, speaker?: Speaker, question?: string): Promise<void> {
  await requireAction(record, await taskView(record), "tasks.message");
  if (speaker === undefined) await deliverMessage(record, text, env);
  else await sayToTask(record, text, speaker, env, question);
  await wakeWaveOf(record, env);
}

/** What `tasks.message` answers for a wave's pending task: its message waits until the task starts. */
export interface QueuedMessage {
  wave: WaveView;
  key: string;
  queued: true;
}

/** `tasks.message` to a wave's pending task: said into its coder's pool, where it waits until the task starts. */
export async function queueMessage({ key, wave }: PendingWaveTask, text: string, env: RunnerEnv | undefined, speaker: Speaker): Promise<QueuedMessage> {
  const shown = short(wave);
  const { fold } = await readWave(wave);
  if (waveFinal(fold.stage)) throw new FactoryError("refused", `wave ${shown} is ${fold.stage}, its tasks take no messages`);
  // Found pending by `findTaskOrPending`, and a fold never loses a task.
  const task = fold.tasks.find((candidate) => candidate.key === key)!;
  if (task.dropped) throw new FactoryError("refused", `task ${key} of wave ${shown} is cancelled`);
  if (task.started) throw new FactoryError("refused", `task ${key} of wave ${shown} has started meanwhile: send the message again`);
  // A task that starts from here on fetches the message itself.
  await sayToCoder(waveCoderSeat(fold, key), text, speaker);
  await wakeWave(wave, env);
  return { wave: (await lookWave(wave)).view, key, queued: true };
}

/** `tasks.retry` but its message: the checked retry, then its wave poked. */
export async function retryTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void> {
  await retryRestingTask(record, env);
  await wakeWaveOf(record, env);
}

/** `tasks.cancel` of a started task: its refusal, else cancelled. */
export async function cancelCheckedTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void> {
  await requireAction(record, await taskView(record), "tasks.cancel");
  await cancelTask(record, env);
}

/** Whether the task's commits are on the target with its wave's, though a squash or rebase left its branch with others. */
export function hasLandedWithWave(view: TaskView, waveStage: WaveStage | undefined): boolean {
  return waveStage === "merged" && view.state === "done";
}

/**
 * `tasks.remove`: its branch and record deleted under the task lock, then its open wave poked, whose runner may rest
 * because of the task; `dropped` what `force` dropped, or null.
 */
export async function removeTask(record: TaskRecord, force: boolean): Promise<{ removed: string; dropped: string | null }> {
  const removed = await withTaskLock(
    record,
    (view) => requireAction(record, view, "tasks.remove"),
    async (view) => {
      const wave = await taskWave(record);
      const waveStage = wave === null || wave === "removed" ? undefined : wave.stage;
      const dropped = await droppedWork(record, force, hasLandedWithWave(view, waveStage));
      // Best effort: a wave that cannot be read keeps no task from its removal.
      const seat = await coderSeat(record).catch(() => null);
      await deleteTask(record);
      if (seat !== null) await returnMessagesOfEnded(seat.post);
      return { removed: record.id, dropped };
    },
  );
  await wakeOpenWaveOf(record);
  return removed;
}

/**
 * A task outside a wave launched on `target`, by default the branch checked out in `cwd` (`tasks.start`), once its
 * models are available; answers its view.
 */
export async function startLoneTask({
  cwd,
  target: givenTarget,
  ...input
}: Omit<LaunchInput, "target" | "beforeRecord"> & { overrides: StoredSettings; cwd: string | undefined; target?: string }): Promise<TaskView> {
  const { repo, role, tier } = input;
  const resolved = resolveSettings([await loadSettings(repo), input.overrides]);
  // DECISION GATE: Task coder model: factory, from the resolved settings' coder tiers; the supervisor's per-call tier and thinking level
  await requireModels({ coder: resolved.models[taskCoderTier(resolved, role ?? "coder", tier)] });
  const target = givenTarget ?? (await checkedOutBranch(runCommand, cwd));
  await requireNoOpenWaveCentral(repo, target);
  // Again once the branch exists: a wave declared on the branch meanwhile (a racing `waves.start`) wins.
  const beforeRecord = (branch: string) => requireNoOpenWaveCentral(repo, branch);
  return taskView(await launchTask({ ...input, target, beforeRecord }));
}
