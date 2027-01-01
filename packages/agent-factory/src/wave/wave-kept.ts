/**
 * The kept record of a final wave: its runs and its tasks' facts as its look computed them and its table (`keptOf`, the
 * one builder), recorded once as a `kept` event (`recordWaveKept`) so a reader outside the listing needs its fold alone.
 * - Its and its tasks' scouts still running are cancelled before the record, except the map update of a merged wave
 *   (`wave-map-update.ts`): the record holds what that one had spent by then, never what it spends or writes afterwards
 * - Recorded by the wave runner at a final stage (`wave-process.ts`) or by `waves.cancel`; computed for a final wave
 *   without one by the tree's input (`views/tree-input.ts`)
 * - Not recorded while a thread's transcript is out of reach, as it would miss those figures for good: the wave's runner
 *   tries again (`wave-runner.ts`). A thread the engine lost is not out of reach
 */
import type { AgentRun } from "../answers.ts";
import { FactoryError } from "../base/util.ts";
import { cancelScouts, type ScoutDeclaration } from "../agents/scouts.ts";
import type { Kept } from "../agents/metrics.ts";
import { trackSummaryReads } from "../task/task-views.ts";
import { appendWaveEvent, readWave } from "./wave-store.ts";
import { lookWave, type WaveLook } from "./wave-views.ts";
import { computeWaveTable } from "./wave-table.ts";
import { isMapUpdateScout } from "./wave-map-update.ts";

/** The kept record of a final wave from its look: its runs and its tasks' facts, exactly what the look computed, and its table. */
export async function keptOf(look: WaveLook, onPartial?: () => void): Promise<Kept> {
  const { view, runs, began, ended } = look;
  if (ended === null) throw new FactoryError("refused", `wave ${view.id} has no kept record before its final stage, it is ${view.stage}`);
  const tasks = view.tasks.map(({ key, id, role, state, time }) => ({ key, id, role, state, time }));
  return { runs: runs.map(agentRun), tasks, began: began ?? view.createdAt, ended, table: await computeWaveTable(look, onPartial) };
}

/** A run without the view fields of its row. */
function agentRun({ id, type, origin, plan, wave, task, started, time, usage, firstTurn, active }: AgentRun): AgentRun {
  return { id, type, origin, plan, wave, task, started, time, usage, firstTurn, active };
}

/**
 * Records the final wave `id`'s kept record (a `kept` event), its and its tasks' running scouts cancelled first; a merged
 * wave's map update goes on. False, nothing recorded, when a thread's transcript is out of reach.
 */
export async function recordWaveKept(id: string): Promise<boolean> {
  const { fold } = await readWave(id);
  const isLandedUpdate = (scout: ScoutDeclaration) => fold.stage === "merged" && isMapUpdateScout(scout);
  await cancelScouts({ kind: "wave", id }, isLandedUpdate);
  for (const task of fold.tasks) if (task.started) await cancelScouts({ kind: "task", id: task.id });
  const { value: look, isComplete } = await trackSummaryReads(() => lookWave(id));
  if (!isComplete) return false;
  let isWhole = true;
  const kept = await keptOf(look, () => (isWhole = false));
  if (isWhole) await appendWaveEvent(id, { kind: "kept", ...kept });
  return isWhole;
}
