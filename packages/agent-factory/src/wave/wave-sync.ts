/**
 * What waves hand in for the syncs of their central branches (`central-worktree/sync.ts`; contracts target-sync and central-sources),
 * and the runner's own look at the waves its wave comes after and at the merged code its carried minors tasks wait for
 * (`syncSources`), by which a lost announcement costs nothing.
 * - Only a building wave whose review has not begun takes a merge; its record is read again right before it, since the
 *   run may spend minutes on other branches after listing the wave
 * - Every new tip of its central branch (a source merge or a task's merge moved it) gets one `WaveSync`; its message names
 *   the wave's other unmerged tasks the move affects and pokes the wave's runner, null (nobody told) when none is
 * - Only a message with a predicted conflict carries the diff, the others the command that shows it (contract sync-notices)
 * - A conflict of a sync becomes one task of the wave at once (`settleConflicts`, `wave-fixes.ts`)
 * - `syncedTips`: by them a wave's runner sees that something moved a sync run has to look at
 */
import { git, mergeTrees } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { ownFactoryRoot, taskFactoryRoot } from "../base/release-roots.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { short } from "../base/util.ts";
import { affectedFiles, changedFiles, syncCentral, syncMessage, syncMoveError, tipOf, type CentralBranch, type SyncConflict, type SyncHooks, type SyncRecords } from "../central-worktree/central.ts";
import { isFinal } from "../task/state.ts";
import type { TaskView } from "../answers.ts";
import type { FoldedTask, WaveFile, WaveFold } from "./wave-record.ts";
import { conflictTask, missingCode, ProtectedConflictError } from "./wave-fixes.ts";
import { openConflict } from "./wave-tasks.ts";
import { waveUpstreams, type WaveUpstream } from "./wave-links.ts";
import { centralWithSources } from "./wave-queue.ts";
import { appendWaveEvents, appendWaveSync, pokeWave, readWave, readWaveSyncs } from "./wave-store.ts";
import { waveTaskViews } from "./wave-views.ts";

/** The recent waves of a repository, read once per sync run. */
export type RecentWaves = (repo: string) => Promise<WaveFile[]>;

type AffectedTask = { key: string; files: string[]; conflicts: string[] };

/** The hooks of the waves for one sync run; `records` words what their orchestrators read of merged commits. */
export const syncedWaves = (records: SyncRecords, recentWaves: RecentWaves): SyncHooks => ({
  openBranches: async (repo) => {
    const waves = await recentWaves(repo);
    const folds = waves.map(({ fold }) => fold).filter(takesSyncs);
    return Promise.all(folds.map(async (fold) => centralWithSources(fold, await waveUpstreams(fold, waves))));
  },
  syncOwn: async (central, commit) => {
    const { fold } = await readWave(central.id);
    return takesSyncs(fold) ? syncCentral(central, commit) : null;
  },
  settle: async (central, conflicts, env) => {
    await settleConflicts(central, conflicts, env);
  },
  afterSync: async ({ id, repo }, env) => {
    const wave = (await recentWaves(repo)).find(({ fold }) => fold.id === id);
    if (wave === undefined) throw new Error(`wave ${id} is not among the waves its sync run listed`);
    await recordWaveSync(wave.fold, records, env);
  },
});

export interface SourceSync {
  central: CentralBranch;
  /** One entry per source that did not merge. */
  conflicts: SyncConflict[];
}

/**
 * Merges what the wave's branch lacks of its sources into it, also while its review has begun; nothing without sources.
 * Throws when the branch cannot move. `withTarget`: the target's tip too, as it is; that it conflicts is left to the caller.
 */
export async function mergeSources(fold: WaveFold, upstreams: readonly WaveUpstream[], { withTarget }: { withTarget: boolean }): Promise<SourceSync> {
  const central = await centralWithSources(fold, upstreams);
  if (central.sources.length === 0) return { central, conflicts: [] };
  const { conflicts, refusedMove } = await syncCentral(central, withTarget ? undefined : null);
  if (refusedMove !== undefined) throw syncMoveError(central, refusedMove.output);
  return { central, conflicts: conflicts.filter(({ from }) => from.kind === "source") };
}

/**
 * The look of the building wave's own runner at its sources: merges them, and the code its carried minors tasks wait for,
 * and makes a new conflict a task of the wave; answers whether it did. Throws `ProtectedConflictError` for a conflict no
 * task may resolve.
 */
export async function syncSources(fold: WaveFold, upstreams: readonly WaveUpstream[], env: RunnerEnv): Promise<boolean> {
  const { central, conflicts } = await mergeSources(fold, upstreams, { withTarget: false });
  if (conflicts.length > 0 && (await settleConflicts(central, conflicts, env))) return true;
  const needed = await neededCommit(fold);
  if (needed === null) return false;
  const sync = await syncCentral({ ...central, sources: [] }, needed);
  if (sync.refusedMove !== undefined) throw syncMoveError(central, sync.refusedMove.output);
  return sync.conflicts.length > 0 && settleConflicts(central, sync.conflicts, env);
}

/** The first commit a carried minors task of the wave waits for; null: none waits. */
async function neededCommit(fold: WaveFold): Promise<string | null> {
  const pending = fold.tasks.filter((task) => !task.started && !task.dropped);
  for (const { key } of pending) {
    const needed = await missingCode(fold, key);
    if (needed !== null) return needed;
  }
  return null;
}

/**
 * Makes the first new conflict of a sync that can be one a task of the wave and answers whether it did; one conflict is
 * worked on at a time, the sync after its merge meets the others.
 * - A commit that has a `conflict` event gets no second task, also when its task was cancelled: the wave blocks for that
 *   before its review
 * - Nothing while a live runner of another release drives the wave: it would move the central branch onto the commit
 */
async function settleConflicts(central: CentralBranch, conflicts: readonly SyncConflict[], env: RunnerEnv): Promise<boolean> {
  const { fold } = await readWave(central.id);
  if (!takesSyncs(fold) || (await taskFactoryRoot(fold.id)) !== ownFactoryRoot) return false;
  if (openConflict(fold, (await waveTaskViews(fold)).states) !== null) return false;
  const unhandled = conflicts.filter(({ commit }) => !fold.conflicts.some(({ onto }) => onto === commit));
  const task = await firstConflictTask(fold, central, unhandled);
  if (task === null) return false;
  const isUnchanged = (now: WaveFold) => takesSyncs(now) && now.conflicts.length === fold.conflicts.length;
  const written = await appendWaveEvents(fold.id, (now) => (isUnchanged(now) ? task.events : null));
  if (written === null) return false;
  await pokeWave(fold.id, env);
  return true;
}

/** The task of the first conflict that gets one. A protected conflict is thrown only when no other gets a task. */
async function firstConflictTask(fold: WaveFold, central: CentralBranch, conflicts: readonly SyncConflict[]) {
  let protectedError: ProtectedConflictError | null = null;
  for (const conflict of conflicts) {
    try {
      const task = await conflictTask(fold, "sync", conflict.files, conflict, conflictLabel(central, conflict));
      if (task !== null) return task;
    } catch (error) {
      if (!(error instanceof ProtectedConflictError)) throw error;
      protectedError ??= error;
    }
  }
  if (protectedError !== null) throw protectedError;
  return null;
}

/** What a conflict's request calls the branch its commit is of. */
export function conflictLabel({ id: waveId, target, sources }: CentralBranch, { from }: SyncConflict): string {
  if (from.kind === "target") return target;
  const source = sources.find(({ id }) => id === from.id);
  if (source === undefined) throw new Error(`wave ${waveId} has no source ${from.id}`);
  return source.label;
}

/** A started wave still building whose review has not begun: its branch may take a merge (wave-record invariant 2). */
function takesSyncs(fold: WaveFold): boolean {
  const isBuilding = fold.stage === "orchestrating" || fold.stage === "building";
  return fold.started && isBuilding && !fold.reviewBegan;
}

export interface SyncedTips {
  target: string;
  /** Null while neither the wave nor a wave after it takes what lands on its branch. */
  branch: string | null;
}

/** What the sync runs that concern the wave depend on: the tips of `repositoryTarget` and of its central branch. */
export async function syncedTips(fold: WaveFold, repositoryTarget: string): Promise<SyncedTips> {
  const target = await tipOf(fold.repo, repositoryTarget);
  const branch = takesSyncs(fold) || fold.isBuilt ? await tipOf(fold.repo, fold.branch) : null;
  return { target, branch };
}

/** One WaveSync when the central branch's tip moved since the last one (or since the wave's base); pokes the wave when it has a message. */
async function recordWaveSync(wave: WaveFold, records: SyncRecords, env: RunnerEnv): Promise<void> {
  const tip = await tipOf(wave.repo, wave.branch);
  const last = (await readWaveSyncs(wave.id)).at(-1)?.commit ?? wave.base;
  if (tip === last) return;
  const notice = await orchestratorNotice(wave, last, tip, records);
  await appendWaveSync(wave.id, { at: new Date().toISOString(), commit: tip, ...(notice ?? { message: null }) });
  if (notice !== null) await pokeWave(wave.id, env);
}

/** What the orchestrator is told of the central branch's move `from..to`: its affected tasks, then the sync message; null when none is. */
async function orchestratorNotice(wave: WaveFold, from: string, to: string, records: SyncRecords): Promise<{ message: string; hasConflict: boolean } | null> {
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
  const hasConflict = affected.some(({ conflicts }) => conflicts.length > 0);
  const body = await syncMessage({ cwd: wave.repo, from, to, files, conflicts: [], isDiffIncluded: hasConflict }, records);
  const message = `The wave's central branch ${wave.branch} moved to ${short(to)}. The tasks it affects (task: files; predicted conflicts):\n${taskLines.join("\n")}\n\n${body}`;
  return { message, hasConflict };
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
