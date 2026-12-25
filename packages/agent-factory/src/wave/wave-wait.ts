/**
 * `tasks.wait`, the supervisor's completion signal: `waitForTasks` polls the watched tasks, waves and gate proofs until
 * all rest or one needs attention, or the timeout passes.
 * - A watch (`Watched`) is read again on every poll: new tasks and waves of a tag count as they appear
 * - A queued wave that can still start neither rests nor needs attention: it starts once the waves it waits for merge
 * - Ids given are resolved once (`watchedIds`), so a prefix that turns ambiguous later does not end the wait
 * - A watched workspace rests when it is neither landing nor reviewing; the caller hands in the reader of its view, as
 *   this tier may not import the workspace area
 */
import { setTimeout as sleep } from "node:timers/promises";
import type { WaveView, WorkspaceView } from "../answers.ts";
<<<<<<< a78f869bfc1300f391ea0ab0c6d1d15a2562f6d5
import { needsAttention, rests, tasksIn } from "../task/task-views.ts";
import type { TaskView } from "../answers.ts";
import { tasksWithIds, type TaskRecord } from "../task/tasks.ts";
=======
import { needsAttention, rests, tasksIn, type TaskView } from "../task/task-views.ts";
import { tagInGroup, tasksWithIds, type TaskRecord } from "../task/tasks.ts";
>>>>>>> 27d2c682e3d861ae23020f5e07f8787354e93dd8
import { FactoryError } from "../base/util.ts";
import { findProof, proofNeedsAttention, proofRests, proofView, type ProofView } from "../central/central.ts";
import type { WaveFile } from "./wave-record.ts";
import { listWaves, readWave } from "./wave-store.ts";
import { findTask } from "./wave-task-steps.ts";
import { lookWave, taskView, waveLookRests, waveNeedsAttention } from "./wave-views.ts";

const WAIT_POLL_MS = 500;

/** What a `tasks.wait` watches, read again on every poll. */
type Watched = () => Promise<{ records: TaskRecord[]; waves: WaveFile[]; proofs?: string[] }>;

/** The workspaces (exact ids) a `tasks.wait` watches, and the reader of their current view. */
export type WatchedWorkspaces = { ids: string[]; read: (id: string) => Promise<WorkspaceView> };

/** `proofs` and `workspaces` only when the wait watches them: the answer of every other wait is as before. */
export type WaitAnswer = { tasks: TaskView[]; waves: WaveView[]; proofs?: ProofView[]; workspaces?: WorkspaceView[]; attention: string[]; timedOut: boolean };

/** What a wait of workspaces alone watches. */
export const watchedNothing: Watched = async () => ({ records: [], waves: [] });

export const isWorkspaceRunning = (view: WorkspaceView): boolean => view.state === "landing" || view.state === "reviewing";

/**
 * Polls the watched tasks and waves until all rest, one needs attention, the deadline passes or nothing is watched.
 * A cancelled task of a watched wave needs no attention: it left the wave, which goes on without it.
 */
export async function waitForTasks(watched: Watched, timeoutMs: number, signal: AbortSignal | undefined, workspaces?: WatchedWorkspaces): Promise<WaitAnswer> {
  const deadline = Date.now() + timeoutMs;
  while (true) {
    if (signal?.aborted) throw new FactoryError("failed", "tasks.wait was aborted");
    const timedOut = Date.now() >= deadline;
    const { records, waves: files, proofs: proofIds = [] } = await watched();
    const waveIds = new Set(files.map((file) => file.declaration.id));
    // A watched wave's task counts once its wave names it: its record exists before, and a fast coder may rest there
    // while the wave's view still shows the task pending, without its id.
    const named = new Set(files.flatMap((file) => file.fold.tasks.filter((task) => task.started).map((task) => task.id)));
    const recorded = records.filter((record) => record.wave === null || !waveIds.has(record.wave) || named.has(record.id));
    // One read of the open waves for the looks of all watched waves.
    const openWaves = files.length === 0 ? [] : await listWaves({ scope: "open" });
    const [tasks, looks, proofs, workspaceViews] = await Promise.all([
      Promise.all(recorded.map((record) => taskView(record))),
      Promise.all(files.map((file) => lookWave(file.declaration.id, openWaves))),
      Promise.all(proofIds.map(proofView)),
      workspaces === undefined ? [] : Promise.all(workspaces.ids.map((id) => workspaces.read(id))),
    ]);
    // A watched wave answers for its cancelled task: it left the wave.
    const isWavesToAnswer = (view: TaskView) => view.wave !== null && waveIds.has(view.wave) && view.state === "cancelled";
    const attention = [
      ...tasks.filter((view) => needsAttention(view) && !isWavesToAnswer(view)).map((view) => view.id),
      ...looks.filter(waveNeedsAttention).map((look) => look.view.id),
      ...proofs.filter(proofNeedsAttention).map((proof) => proof.id),
    ];
    const answer = { tasks, waves: looks.map((look) => look.view), ...(proofs.length === 0 ? {} : { proofs }), ...(workspaces === undefined ? {} : { workspaces: workspaceViews }), attention };
    if ((tasks.every(rests) && looks.every(waveLookRests) && proofs.every(proofRests) && !workspaceViews.some(isWorkspaceRunning)) || attention.length > 0) return { ...answer, timedOut: false };
    if (timedOut) return { ...answer, timedOut: true };
    // An abort ends the sleep; the loop head answers it.
    await sleep(Math.max(0, Math.min(WAIT_POLL_MS, deadline - Date.now())), undefined, { signal }).catch(() => undefined);
  }
}

/** The tasks and gate proofs `ids` name (an id no task has may be a proof's). */
export async function watchedIds(ids: readonly string[]): Promise<Watched> {
  const records: TaskRecord[] = [];
  const proofs: string[] = [];
  for (const id of ids) {
    const record = await findTask(id).catch(async (error: unknown) => {
      if (!(error instanceof FactoryError && error.code === "not_found")) throw error;
      proofs.push(await findProof(id).catch(() => Promise.reject(error)));
      return undefined;
    });
    if (record !== undefined) records.push(record);
  }
  return async () => ({ records, waves: [], proofs });
}

/** The wave `waveId` and its started tasks. */
export function watchedWave(waveId: string): Watched {
  return async () => {
    const wave = await readWave(waveId);
    const startedIds = wave.fold.tasks.filter((task) => task.started).map((task) => task.id);
    const records = await tasksWithIds(startedIds);
    return { records: [...records.values()], waves: [wave] };
  };
}

/** The tasks and waves under `tag`. */
export function watchedTag(tag: string): Watched {
  // A wave's tag never changes: one of another tag is read once per wait.
  const otherTagIds = new Set<string>();
  return async () => {
    const records = await tasksIn(undefined, tag);
    const waves: WaveFile[] = [];
    for (const wave of await listWaves({ skipIds: otherTagIds })) {
      if (tagInGroup(wave.declaration.tag, tag)) waves.push(wave);
      else otherTagIds.add(wave.declaration.id);
    }
    return { records, waves };
  };
}
