/**
 * Waves removed instead of cancelled: `waves.remove`, a wave's record deleted with its tasks (`removeWaveWithTasks`), and
 * waves that never started, taken away under a change of their goals (`withUnstartedWaves`, contract graph-batch).
 * - Both hold the wave runner's lock for the whole removal: no poke starts a runner meanwhile
 * - A final wave can still have a runner for a moment (`cancelWave` wakes one last): the refusal of `waves.remove` says to
 *   try again. `withUnstartedWaves` stops the runners itself, and judges a wave only then: a runner that is being stopped
 *   may still write the wave's `start`
 * - Every refusal comes before anything is deleted; a task is removed as `tasks.remove` removes it (`droppedWork`)
 * - The wave's central branch goes through `cleanUpCentral`, which keeps one with commits the target lacks. It stays as
 *   well while an open wave holds it, and that of a wave that started and did not merge
 */
import { existsSync } from "node:fs";
import { cleanUpCentral, detachOrphanedBranch } from "../central-worktree/central.ts";
import { deleteTask } from "../task/launch.ts";
import { unlockFile } from "../base/lock.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { droppedWork } from "../task/task-steps.ts";
import { refusal } from "../task/task-views.ts";
import type { TaskView } from "../answers.ts";
import { errorText, FactoryError, isBusy, short } from "../base/util.ts";
import { waveCentral, waveFinal, type WaveFile, type WaveFold } from "./wave-record.ts";
import { findWave, liveWaveRunners, listWaves, lockWave, pokeWave, readWave, removeWave, stopWaveRunners, waveLockPath, wavePath, waveRecords } from "./wave-store.ts";
import { hasLandedWithWave, withTaskLock } from "./wave-task-steps.ts";
import { servesGoals } from "../wave-graph/upstreams.ts";
import { removalBlockers, wavesLinkedTo } from "./wave-links.ts";
import { taskView } from "./wave-views.ts";

/** How long `withUnstartedWaves` tries for a wave's lock while pokes keep starting runners or another process holds it. */
const LOCK_WAIT_MS = 10_000;

const LOCK_POLL_MS = 20;

/** `waves.remove` removes a done task with its wave: it refuses only a running task or one waiting for its answer. */
function requireRemovable(view: TaskView): void {
  const refused = refusal(view, "tasks.remove", null);
  if (refused !== null) throw refused;
}

/** The refusal of a wave a runner holds: a final wave's runner ends by itself, any other needs a cancel. */
async function runnerRefusal(id: string): Promise<FactoryError> {
  const { stage } = (await readWave(id)).fold;
  const wayOut = waveFinal(stage) ? `is ${stage}, but its runner has not ended yet: try again shortly` : "has a runner, cancel it first";
  return new FactoryError("refused", `wave ${short(id)} ${wayOut}`);
}

export async function removeWaveWithTasks(waveId: string, force: boolean): Promise<{ removed: string }> {
  const { id } = (await findWave(waveId)).declaration;
  const shown = short(id);
  try {
    await lockWave(id);
  } catch (error) {
    if (isBusy(error)) throw await runnerRefusal(id);
    throw error;
  }
  try {
    if ((await liveWaveRunners(id)).length > 0) throw await runnerRefusal(id);
    const wave = await readWave(id);
    const { stage } = wave.fold;
    const blockers = await removalBlockers(wave.fold, await listWaves({ scope: "open" }));
    if (blockers.length > 0) throw new FactoryError("refused", `wave ${shown} cannot be removed: ${blockers.join("; ")}`);
    const records = await waveRecords(id);
    for (const record of records) {
      try {
        const view = await taskView(record);
        requireRemovable(view);
        await droppedWork(record, force, hasLandedWithWave(view, stage));
      } catch (error) {
        if (error instanceof FactoryError) throw new FactoryError(error.code, `wave ${shown}: ${error.message}`, error.detail);
        throw error;
      }
    }
    for (const record of records) {
      await withTaskLock(
        record,
        async (view) => requireRemovable(view),
        async (view) => {
          await droppedWork(record, force, hasLandedWithWave(view, stage));
          await deleteTask(record);
        },
      );
    }
    await removeWithBranch(wave);
    return { removed: id };
  } finally {
    await releaseWave(id);
  }
}

/** Removes the wave's record, and its central branch when nothing of it can be lost; the caller holds the wave's lock. */
async function removeWithBranch({ declaration, fold }: WaveFile): Promise<void> {
  const { id, repo, stage, branch, started } = fold;
  const isHeldByOpenWave = (await listWaves({ repo, scope: "open" })).some(({ fold: other }) => other.id !== id && other.branch === branch && !waveFinal(other.stage));
  const isMerged = stage === "merged";
  if (isHeldByOpenWave || (started && !isMerged)) await detachOrphanedBranch(repo, branch);
  else await cleanUpCentral(waveCentral(declaration), { isLanded: isMerged });
  await removeWave(id);
}

/** Never throws: what was done under the lock stands, so a lock file that stays is only logged. */
async function releaseWave(id: string): Promise<void> {
  const lock = waveLockPath(id);
  await unlockFile(lock).catch((error: unknown) => console.error(`removing the lock ${lock}: ${errorText(error)}`));
}

/**
 * Runs `act` while none of the waves `ids` can start: their runners are stopped and their locks held.
 * - `removeAll` deletes the waves with their empty central branches, after one more look for tasks added meanwhile
 * - `refused` before `act` runs, naming every wave that started, holds tasks or is named by another wave's `after`
 * - Waves still there afterwards are poked again, however it ended
 */
export async function withUnstartedWaves<Answer>(ids: readonly string[], env: RunnerEnv | undefined, act: (removeAll: () => Promise<void>) => Promise<Answer>): Promise<Answer> {
  // One order for every caller: two calls on the same waves never wait for each other.
  const orderedIds = [...new Set(ids)].sort();
  const lockedIds: string[] = [];
  try {
    for (const id of orderedIds) {
      await takeWaveFromRunner(id);
      lockedIds.push(id);
    }
    await readUnstarted(orderedIds);
    return await act(async () => {
      for (const wave of await readUnstarted(orderedIds)) await removeWithBranch(wave);
    });
  } finally {
    for (const id of lockedIds) await releaseWave(id);
    await pokeRemaining(orderedIds, env);
  }
}

/** Stops the wave's runner and takes its lock; a poke can start a new runner in between, which is stopped too. */
async function takeWaveFromRunner(id: string): Promise<void> {
  const deadline = Date.now() + LOCK_WAIT_MS;
  for (;;) {
    await stopWaveRunners(id);
    try {
      return await lockWave(id);
    } catch (error) {
      if (!isBusy(error) || Date.now() > deadline) throw error;
    }
    await Bun.sleep(LOCK_POLL_MS);
  }
}

/** The waves `ids`, none of which would lose anything by its removal; else `refused`, naming every one that would. */
async function readUnstarted(ids: readonly string[]): Promise<WaveFile[]> {
  const waves = await Promise.all(ids.map(readWave));
  const openWaves = await listWaves({ scope: "open" });
  const faults: string[] = [];
  for (const { fold } of waves) {
    const fault = await unstartedFault(fold, openWaves);
    if (fault !== null) faults.push(`wave ${fold.tag} (${short(fold.id)}) ${fault}`);
  }
  if (faults.length > 0) throw new FactoryError("refused", faults.join("; "));
  return waves;
}

/** Why the wave cannot be taken away as one that never started; null: it can. */
async function unstartedFault(fold: WaveFold, openWaves: readonly WaveFile[]): Promise<string | null> {
  if (fold.started) return "has started";
  const taskKeys = fold.tasks.filter((task) => task.dropped !== true).map((task) => task.key);
  if (taskKeys.length > 0) return `holds tasks, which would be lost (${taskKeys.join(", ")}): cancel those tasks or cancel the wave`;
  // A wave of goals finds the goal's next wave by itself; one that names this wave would wait for it forever.
  const namingWaves = (await wavesLinkedTo(fold, openWaves)).filter((linked) => !servesGoals(linked));
  if (namingWaves.length > 0) return `is what ${namingWaves.map((linked) => `wave ${linked.tag} (${short(linked.id)})`).join(", ")} comes after: change its after or cancel it`;
  return null;
}

/** Never throws: what `act` did stands. A wave whose poke failed keeps its poke marker, and its next poke starts a runner. */
async function pokeRemaining(ids: readonly string[], env: RunnerEnv | undefined): Promise<void> {
  for (const id of ids.filter((id) => existsSync(wavePath(id)))) {
    await pokeWave(id, env).catch((error: unknown) => console.error(`poking wave ${short(id)}: ${errorText(error)}`));
  }
}
