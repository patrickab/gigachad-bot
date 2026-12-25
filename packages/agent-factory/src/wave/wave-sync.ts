/**
 * What waves hand in for the syncs of their central branches (`central/sync.ts`; contract target-sync).
 * - Only a building wave whose review has not begun takes a merge; its record is read again right before it, since the
 *   run may spend minutes on other branches after listing the wave
 * - Every new tip of its central branch (a source merge or a task's merge moved it) gets one `WaveSync`; its message names
 *   the wave's other unmerged tasks the move affects and pokes the wave's runner, null (nobody told) when none is
 * - `syncedState`: by it a wave's runner sees that something moved a sync run has to look at
 */
import { git, mergeTrees } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { short } from "../base/util.ts";
import { affectedFiles, changedFiles, syncCentral, syncMessage, tipOf, type SyncHooks, type SyncRecords } from "../central/central.ts";
import { isFinal } from "../task/state.ts";
import type { TaskView } from "../task/task-views.ts";
import { waveCentral, type FoldedTask, type WaveFile, type WaveFold } from "./wave-record.ts";
import { appendWaveSync, pokeWave, readWave, readWaveSyncs } from "./wave-store.ts";
import { waveTaskViews } from "./wave-views.ts";

/** The recent waves of a repository, read once per sync run. */
export type RecentWaves = (repo: string) => Promise<WaveFile[]>;

type AffectedTask = { key: string; files: string[]; conflicts: string[] };

/** The hooks of the waves for one sync run; `records` words what their orchestrators read of merged commits. */
export const syncedWaves = (records: SyncRecords, recentWaves: RecentWaves): SyncHooks => ({
  openBranches: async (repo) => (await recentWaves(repo)).map(({ fold }) => fold).filter(takesSyncs).map(waveCentral),
  syncOwn: async (central, commit) => {
    if (commit === null) return;
    const { fold } = await readWave(central.id);
    if (takesSyncs(fold)) await syncCentral(central, commit);
  },
  afterSync: async ({ id, repo }, env) => {
    const wave = (await recentWaves(repo)).find(({ fold }) => fold.id === id);
    if (wave === undefined) throw new Error(`wave ${id} is not among the waves its sync run listed`);
    await recordWaveSync(wave.fold, records, env);
  },
});

/** A started wave still building whose review has not begun: its branch may take a merge (wave-record invariant 2). */
function takesSyncs(fold: WaveFold): boolean {
  const isBuilding = fold.stage === "orchestrating" || fold.stage === "building";
  return fold.started && isBuilding && !fold.reviewBegan;
}

/**
 * What a sync run started at `repositoryTarget` depends on for the wave, as one comparable text: the tips of that
 * target and, while the wave takes syncs, of its central branch, which its tasks' merges move.
 */
export async function syncedState(fold: WaveFold, repositoryTarget: string): Promise<string> {
  const branches = takesSyncs(fold) ? [repositoryTarget, fold.branch] : [repositoryTarget];
  const tips = await Promise.all(branches.map((branch) => tipOf(fold.repo, branch)));
  return tips.join(" ");
}

/** One WaveSync when the central branch's tip moved since the last one (or since the wave's base); pokes the wave when it has a message. */
async function recordWaveSync(wave: WaveFold, records: SyncRecords, env: RunnerEnv): Promise<void> {
  const tip = await tipOf(wave.repo, wave.branch);
  const last = (await readWaveSyncs(wave.id)).at(-1)?.commit ?? wave.base;
  if (tip === last) return;
  const message = await orchestratorMessage(wave, last, tip, records);
  await appendWaveSync(wave.id, { at: new Date().toISOString(), commit: tip, message });
  if (message !== null) await pokeWave(wave.id, env);
}

/** The orchestrator's message of the central branch's move `from..to`: its affected tasks, then the sync message; null when none is. */
async function orchestratorMessage(wave: WaveFold, from: string, to: string, records: SyncRecords): Promise<string | null> {
  const changed = await changedFiles(wave.repo, from, to);
  const { views } = await waveTaskViews(wave);
  const affected: AffectedTask[] = [];
  for (const task of wave.tasks) {
    const touch = await affectedTask(wave, task, views, changed, to);
    if (touch !== null) affected.push(touch);
  }
  if (affected.length === 0) return null;
  const files = [...new Set(affected.flatMap((task) => task.files))].sort();
  const taskLines = affected.map(({ key, files, conflicts }) => {
    const conflictPart = conflicts.length === 0 ? "" : `; merging the branch would conflict on ${conflicts.join(", ")}`;
    return `- ${key}: ${files.join(", ")}${conflictPart}`;
  });
  const body = await syncMessage({ cwd: wave.repo, from, to, files, conflicts: [] }, records);
  return `The wave's central branch ${wave.branch} moved to ${short(to)}. The tasks it affects (task: files; predicted conflicts):\n${taskLines.join("\n")}\n\n${body}`;
}

/**
 * What the move to `to` changes of the task's work; null when nothing or when the task is merged, merging or dropped.
 * A started task touches its branch's files since it forked and its declared ones, a pending task its declared ones.
 */
async function affectedTask(wave: WaveFold, task: FoldedTask, views: ReadonlyMap<string, TaskView>, changed: readonly string[], to: string): Promise<AffectedTask | null> {
  const declared = declaredTouches(task.files ?? [], changed);
  if (!task.started) {
    if (task.dropped) return null;
    const files = await affectedFiles(wave.repo, to, changed, declared);
    return files.length === 0 ? null : { key: task.key, files, conflicts: [] };
  }
  const view = views.get(task.key);
  if (view === undefined) return null;
  const isMergedOrMerging = view.state !== null && (view.state === "merging" || isFinal(view.state));
  if (isMergedOrMerging) return null;
  const head = await tipOf(wave.repo, view.branch);
  const fork = await git(runCommand, wave.repo, ["merge-base", head, to]);
  const touched = [...new Set([...(await changedFiles(wave.repo, fork, head)), ...declared])];
  const files = await affectedFiles(wave.repo, head, changed, touched);
  if (files.length === 0) return null;
  const { conflicts } = await mergeTrees(runCommand, wave.repo, fork, head, to);
  return { key: task.key, files, conflicts };
}

/** The paths a task declared: its files, and the changed files under its declared directories (ending in `/` or holding a changed file). */
function declaredTouches(declared: readonly string[], changed: readonly string[]): string[] {
  const isDirectory = (entry: string): boolean => entry.endsWith("/") || changed.some((path) => path.startsWith(`${entry}/`));
  const directories = declared.filter(isDirectory).map((entry) => (entry.endsWith("/") ? entry : `${entry}/`));
  const underDirectory = changed.filter((path) => directories.some((directory) => path.startsWith(directory)));
  return [...declared.filter((entry) => !isDirectory(entry)), ...underDirectory];
}
