/**
 * Every worktree is kept up to the branch it lands on, whichever branch that is (contract target-sync): once a branch
 * moved, all that depend on it follow.
 * - Plans and waves: `syncTarget`. Tasks: at their coder's next turn boundary (`boundarySync`), a waiting merge by its queue
 * - Workspaces, here: one whose agent rests is synced now, one in a turn syncs itself at its next step (`syncAtStep`)
 * - Only a green tip merges; a tip without a proof gets one, whose end runs this again
 */
import { primaryCheckout } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { errorText, short } from "../base/util.ts";
import { syncTarget } from "../plan/target-sync.ts";
import { localBranchExists } from "../task/launch.ts";
import { syncRestingWorkspace } from "./workspace-sync.ts";
import { listWorkspaces } from "./workspaces.ts";

/** Brings what lands on `target` up to its green tip; one worktree that fails is logged and holds back no other. */
export async function syncDependents(repo: string, target: string, env: RunnerEnv): Promise<void> {
  const { primary } = await primaryCheckout(runCommand, repo);
  if (!(await localBranchExists(primary, target))) return;
  await syncTarget(primary, target, null, env).catch((error: unknown) => console.error(`factory: syncing the plans and waves on ${target}: ${errorText(error)}`));
  for (const { id } of (await listWorkspaces({ repo: primary })).filter((record) => record.target === target)) {
    await syncRestingWorkspace(id, env).catch((error: unknown) => console.error(`factory: syncing workspace ${short(id)}: ${errorText(error)}`));
  }
}
