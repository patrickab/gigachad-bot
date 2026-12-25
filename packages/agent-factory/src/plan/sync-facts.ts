/**
 * What plans hand in for the syncs of central branches (`central/sync.ts`; contract target-sync), and with them the waves,
 * whose messages name what a plan asked for.
 * - `landedCommits`: what the target gate (`central/proof.ts`) cannot know itself, whether a wave's merge or a plan's
 *   landing produced a commit. Its gates ran on that tree then, so it is green without a proof
 * - `syncRecords`: that, and the specifications merged waves served, for whoever tells an agent of a sync
 * - `planAndWaveSyncs`: a sync run's reach from a wave's runner; the detached run adds the workspaces
 */
import { git } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { RULES, type CentralBranch, type LandedCommits, type SyncHooks, type SyncRecords, type SyncRun } from "../central/central.ts";
import { isWaveMerge } from "../wave/wave-proof-gate.ts";
import { listWaves } from "../wave/wave-store.ts";
import { syncedWaves } from "../wave/wave-sync.ts";
import { findBrainstorm } from "./brainstorm.ts";
import { readPlanState } from "./plan-state.ts";
import { isPlanLanded, planCentral } from "./plan-store.ts";

export const landedCommits: LandedCommits = { isWaveMerge, isPlanLanding };

export const syncRecords: SyncRecords = { landed: landedCommits, servedSpecifications };

const syncedPlans: SyncHooks = { rules: RULES.plan, openBranches: openPlanCentrals };

export const planAndWaveSyncs: SyncRun = { kinds: [syncedPlans, syncedWaves(syncRecords)], landed: landedCommits };

/** The plan stores the waves of `repo` name. */
async function planStoresOf(repo: string): Promise<Set<string>> {
  const waves = await listWaves({ repo });
  return new Set(waves.flatMap(({ declaration }) => (declaration.plan === null ? [] : [declaration.plan])));
}

async function openPlanCentrals(repo: string): Promise<CentralBranch[]> {
  const branches: CentralBranch[] = [];
  for (const store of await planStoresOf(repo)) {
    const plan = await readPlanState(store);
    if (plan !== null && plan.repo === repo && !(await isPlanLanded(store))) branches.push(planCentral(plan));
  }
  return branches;
}

/** Whether a plan of `repo`'s waves landed `commit` last. */
async function isPlanLanding(repo: string, commit: string): Promise<boolean> {
  for (const store of await planStoresOf(repo)) {
    if ((await readPlanState(store))?.landed?.commit === commit) return true;
  }
  return false;
}

/** `<id> <title> (full text: <specification log>)` of every specification a wave merged in `from..to` served. */
async function servedSpecifications(cwd: string, from: string, to: string): Promise<string[]> {
  const commits = new Set((await git(runCommand, cwd, ["rev-list", `${from}..${to}`])).split("\n"));
  const merged = (await listWaves()).filter((wave) => commits.has(wave.fold.merge?.to ?? ""));
  const lines: string[] = [];
  for (const { declaration } of merged) {
    const ids = declaration.specifications ?? [];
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
