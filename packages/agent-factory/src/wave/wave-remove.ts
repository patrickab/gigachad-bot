/**
 * `waves.remove`: a wave's record deleted with its tasks (`removeWaveWithTasks`), and its branch when nothing of it
 * can be lost.
 * - Holds the wave runner's lock for the whole removal: no poke starts a runner meanwhile
 * - A final wave can still have a runner for a moment (`cancelWave` wakes one last): its refusal says to try again
 * - Every refusal comes before anything is deleted; a task is removed as `tasks.remove` removes it (`droppedWork`)
 * - The wave's central branch goes through `cleanUpCentral`, which keeps one with commits the target lacks. It stays as
 *   well while an open wave holds it, and that of a wave that started and did not merge
 */
import { cleanUpCentral, detachOrphanedBranch } from "../central/central.ts";
import { deleteTask } from "../task/launch.ts";
import { unlockFile } from "../base/lock.ts";
import { droppedWork } from "../task/task-steps.ts";
import { refusal } from "../task/task-views.ts";
import type { TaskView } from "../answers.ts";
import { FactoryError, isBusy, short } from "../base/util.ts";
import { waveCentral, waveFinal } from "./wave-record.ts";
import { findWave, liveWaveRunners, listWaves, lockWave, readWave, removeWave, waveLockPath, waveRecords } from "./wave-store.ts";
import { hasLandedWithWave, withTaskLock } from "./wave-task-steps.ts";
import { removalBlockers, taskView } from "./wave-views.ts";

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
  const { declaration } = await findWave(waveId);
  const { id, repo } = declaration;
  const shown = short(id);
  try {
    await lockWave(id);
  } catch (error) {
    if (isBusy(error)) throw await runnerRefusal(id);
    throw error;
  }
  try {
    if ((await liveWaveRunners(id)).length > 0) throw await runnerRefusal(id);
    const removed = (await readWave(id)).fold;
    const { stage, branch, started } = removed;
    const blockers = removalBlockers(removed, await listWaves({ scope: "open" }));
    if (blockers.length > 0) {
      const names = blockers.map((fold) => `${fold.tag} (${short(fold.id)}, ${fold.stage}, ${fold.started ? "started on its change" : "not started"})`).join(", ");
      const one = blockers.length === 1;
      throw new FactoryError("refused", `wave ${shown}: the ${one ? "wave" : "waves"} ${names} ${one ? "comes" : "come"} after it, cancel or remove ${one ? "that" : "those"} first`);
    }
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
    const isHeldByOpenWave = (await listWaves({ repo, scope: "open" })).some(({ fold }) => fold.id !== id && fold.branch === branch && fold.stage !== "merged" && fold.stage !== "cancelled");
    const isMerged = stage === "merged";
    if (isHeldByOpenWave || (started && !isMerged)) await detachOrphanedBranch(repo, branch);
    else await cleanUpCentral(waveCentral(declaration), { isLanded: isMerged });
    await removeWave(id);
    return { removed: id };
  } finally {
    await unlockFile(waveLockPath(id)).catch(() => undefined);
  }
}
