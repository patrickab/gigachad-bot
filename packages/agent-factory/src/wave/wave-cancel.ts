/**
 * A wave cancelled (`cancelWave`, `waves.cancel`) and the clean-up after it: its scouts and tasks cancelled, a conflict
 * task's branch move undone (`cancelWaveWork`). The wave's central branch stays.
 * - A clean-up step that fails keeps no other from running: `cancelWave` then throws `failed`, naming what is left
 * - `cancelWave` appends the stage first: a runner (or a poke) that looks then sees the wave rest and starts nothing
 * - A wave linked to it keeps its work and waits; its supervisor is told once (`tellOfLostUpstream`)
 * - `cancelWave` wakes the runner of a plan's wave last: its look at the final wave runs the plan stage (`plan-stage.ts`)
 */
import type { WaveView } from "../answers.ts";
import { cancelScouts } from "../agents/scouts.ts";
import { cancelTask } from "./wave-task-steps.ts";
import type { RunnerEnv } from "../task/launch.ts";
import { isFinal } from "../task/state.ts";
import { attemptUndo, FactoryError, short } from "../base/util.ts";
import { waveFinal } from "./wave-record.ts";
import { appendWaveEvents, findWave, listWaves, pokeWave, readWave, stopWaveRunners, waveRecords } from "./wave-store.ts";
import { wavesLinkedTo } from "./wave-links.ts";
import { lookWave, taskView, waveTaskViews } from "./wave-views.ts";
import { restoreConflictBranch } from "./wave-fixes.ts";
import { tellOfLostUpstream } from "./wave-queue.ts";
import { recordWaveKept } from "./wave-kept.ts";

export async function cancelWave(waveId: string, env: RunnerEnv | undefined): Promise<{ wave: WaveView }> {
  const { id, plan } = (await findWave(waveId)).declaration;
  await appendWaveEvents(id, (fold) => {
    if (waveFinal(fold.stage)) throw new FactoryError("refused", `wave ${short(id)} is ${fold.stage} already`);
    return [{ kind: "stage", stage: "cancelled", reason: null }];
  });
  const failures: string[] = [];
  await attemptUndo(failures, "its runner", () => stopWaveRunners(id));
  const { fold: cancelled } = await readWave(id);
  for (const linked of await wavesLinkedTo(cancelled, await listWaves({ scope: "open" }))) {
    // The next look of its runner notes it otherwise.
    await tellOfLostUpstream(linked.id, env).catch(() => undefined);
  }
  failures.push(...(await cancelWaveWork(id, env)));
  await recordWaveKept(id);
  // Read before the poke: the view would show the woken runner as the cancelled wave's.
  const { view } = await lookWave(id);
  // A wave without a plan has no plan stage; a runner would only hold up its `waves.remove`.
  if (plan !== null) await pokeWave(id, env).catch(() => undefined);
  if (failures.length > 0) throw new FactoryError("failed", `wave ${short(id)} is cancelled, but cleaning up after it failed (${failures.join("; ")}); cancel its tasks with tasks.cancel, put its branch back by hand`);
  return { wave: view };
}

/**
 * The work of a wave whose stage is `cancelled` already: its scouts and tasks cancelled, a conflict task's move of its
 * branch undone. Resolves with what failed.
 */
async function cancelWaveWork(id: string, env?: RunnerEnv): Promise<string[]> {
  const failures: string[] = [];
  await attemptUndo(failures, "its scouts", () => cancelScouts({ kind: "wave", id }));
  for (const record of await waveRecords(id)) {
    await attemptUndo(failures, short(record.id), async () => {
      const view = await taskView(record);
      if (view.state === null || !isFinal(view.state)) await cancelTask(record, env);
    });
  }
  // A conflict task that did not finish moved the wave's central branch onto the target's tip: back to the wave's own commits.
  const { fold } = await readWave(id);
  const branch = `its branch ${fold.branch}`;
  await attemptUndo(failures, branch, async () => {
    const restored = await restoreConflictBranch(fold, (await waveTaskViews(fold)).states);
    if (restored !== null && !restored.isBack) failures.push(`${branch}: ${restored.detail}`);
  });
  return failures;
}
