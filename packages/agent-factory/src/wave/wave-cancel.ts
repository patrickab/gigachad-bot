/**
 * A wave cancelled (`cancelWave`, `waves.cancel`) and the clean-up after it: its scouts and tasks cancelled, a conflict
 * task's branch move undone (`cancelWaveWork`). The wave's central branch stays.
 * - `cancelWave` appends the stage first: a runner (or a poke) that looks then sees the wave rest and starts nothing
 * - `cancelWaveWork` stops no runner: the wave's own runner calls it too
 */
import type { WaveView } from "../answers.ts";
import { cancelScouts } from "../agents/scouts.ts";
import { cancelTask } from "./wave-task-steps.ts";
import type { RunnerEnv } from "../task/launch.ts";
import { isFinal } from "../task/state.ts";
import { errorText, FactoryError, oneLine, short } from "../base/util.ts";
import { waveFinal } from "./wave-record.ts";
import { appendWaveEvents, findWave, listWaves, pokeWave, readWave, stopWaveRunners, waveRecords } from "./wave-store.ts";
import { lookWave, taskView, waveTaskViews, wavesAfter } from "./wave-views.ts";
import { undoConflictBranch } from "./wave-fixes.ts";
import { recordNeverStart } from "./wave-queue.ts";
import { recordWaveKept } from "./wave-kept.ts";

export async function cancelWave(waveId: string, env: RunnerEnv | undefined): Promise<{ wave: WaveView }> {
  const { id } = (await findWave(waveId)).declaration;
  await appendWaveEvents(id, (fold) => {
    if (waveFinal(fold.stage)) throw new FactoryError("refused", `wave ${short(id)} is ${fold.stage} already`);
    return [{ kind: "stage", stage: "cancelled", reason: null }];
  });
  await stopWaveRunners(id);
  // The waves not started that wait for it can never start: each records why (once). A started one is stacked on
  // it: a poke lets its runner see that.
  for (const fold of wavesAfter(id, await listWaves({ scope: "open" }))) {
    if (fold.started) await pokeWave(fold.id, env).catch(() => undefined);
    else await recordNeverStart(fold).catch(() => undefined);
  }
  const failures = await cancelWaveWork(id, env);
  await recordWaveKept(id);
  if (failures.length > 0) throw new FactoryError("failed", `wave ${short(id)} is cancelled, but cleaning up after it failed (${failures.join("; ")}); cancel its tasks with tasks.cancel, put its branch back by hand`);
  return { wave: (await lookWave(id)).view };
}

/**
 * The work of a wave whose stage is `cancelled` already: its scouts and tasks cancelled, a conflict task's move of its
 * branch undone. Resolves with what failed. It stops no runner: the wave's own runner calls it too.
 */
export async function cancelWaveWork(id: string, env?: RunnerEnv): Promise<string[]> {
  await cancelScouts({ kind: "wave", id });
  const failures: string[] = [];
  for (const record of await waveRecords(id)) {
    const view = await taskView(record);
    if (view.state !== null && isFinal(view.state)) continue;
    try {
      await cancelTask(record, env);
    } catch (error) {
      failures.push(`${short(record.id)}: ${oneLine(errorText(error))}`);
    }
  }
  // A conflict task that did not finish moved the wave's central branch onto the target's tip: back to the wave's own commits.
  const { fold } = await readWave(id);
  try {
    const undone = await undoConflictBranch(fold, (await waveTaskViews(fold)).states);
    if (undone !== null && undone.includes("checked out")) failures.push(`its branch ${fold.branch}: ${undone}`);
  } catch (error) {
    failures.push(`its branch ${fold.branch}: ${oneLine(errorText(error))}`);
  }
  return failures;
}
