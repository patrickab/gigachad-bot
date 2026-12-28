/**
 * What plans hand in for the syncs of central branches (`central-worktree/sync.ts`; contract target-sync) and a landing's proof.
 * - `landedCommits`: what `central-worktree/proof.ts` cannot know itself, whether a wave's merge or a plan's
 *   landing produced a commit. Its gates ran on that tree then, so it is green without a proof
 * - `syncRecords`: that, the specifications merged waves served and which tasks resolve a wave's conflict, for whoever
 *   tells an agent of a sync
 * - `syncedPlans`: the open central branches of plans; nobody is told of a new tip, a plan has no agent. A conflict with
 *   the target becomes a fix wave at once (`plan-fix-waves.ts`)
 */
import { git } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import type { CentralBranch, LandedCommits, SyncHooks, SyncRecords } from "../central-worktree/central.ts";
import { isWaveMerge } from "../wave/wave-proof-gate.ts";
import type { WaveFile } from "../wave/wave-record.ts";
import { listWaves, readWave } from "../wave/wave-store.ts";
import type { RecentWaves } from "../wave/wave-sync.ts";
import { findBrainstorm } from "./brainstorm.ts";
import { declareConflictWave } from "./plan-fix-waves.ts";
import { readPlanState } from "./plan-state.ts";
import { isPlanLanded, isPlanLanding, isPlanSetAside, planCentral, planStoresOf } from "./plan-store.ts";

export const landedCommits: LandedCommits = { isWaveMerge, isPlanLanding };

export const syncRecords: SyncRecords = { landed: landedCommits, servedSpecifications, isWaveConflictTask };

/** The hooks of the plans, found through the waves that name them. */
export const syncedPlans = (recentWaves: RecentWaves): SyncHooks => ({
  openBranches: async (repo) => openPlanCentrals(repo, await recentWaves(repo)),
  settle: async ({ id }, [conflict], env) => {
    const plan = await readPlanState(id);
    if (plan !== null) await declareConflictWave(plan, conflict, { env, origin: plan.origin ?? undefined });
  },
});

async function openPlanCentrals(repo: string, waves: readonly WaveFile[]): Promise<CentralBranch[]> {
  const branches: CentralBranch[] = [];
  for (const store of planStoresOf(waves.map((wave) => wave.declaration))) {
    const plan = await readPlanState(store);
    if (plan !== null && plan.repo === repo && !(await isPlanLanded(store)) && !(await isPlanSetAside(plan))) branches.push(planCentral(plan));
  }
  return branches;
}

async function isWaveConflictTask(waveId: string, taskId: string): Promise<boolean> {
  const { fold } = await readWave(waveId);
  const key = fold.tasks.find((task) => task.id === taskId)?.key;
  return fold.conflicts.some((conflict) => conflict.key === key);
}

/** `<id> <title> (full text: <specification log>)` of every specification a wave merged in `from..to` served. */
async function servedSpecifications(cwd: string, from: string, to: string): Promise<string[]> {
  const commits = new Set((await git(runCommand, cwd, ["rev-list", `${from}..${to}`])).split("\n"));
  const merged = (await listWaves()).filter((wave) => commits.has(wave.fold.merge?.to ?? ""));
  const lines: string[] = [];
  for (const { declaration, fold } of merged) {
    const ids = fold.specifications ?? [];
    if (declaration.plan === null || ids.length === 0) continue;
    const plan = await readPlanState(declaration.plan);
    const brainstorm = plan === null ? null : findBrainstorm(plan.brainstormRepo);
    if (brainstorm === null) continue;
    const log = brainstorm.logs.specification;
    const titles = new Map((await log.state()).map((item) => [item.id, item.title as string]));
    for (const id of ids) lines.push(`${id} ${titles.get(id) ?? ""} (wave ${declaration.tag}; full text: ${log.file})`);
  }
  return lines;
}
