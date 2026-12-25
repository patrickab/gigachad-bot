/**
 * `bun target-moved-runner.ts <repo> <target> [origin]`: the detached runner `targetMoved` of `central/sync.ts` starts,
 * with the one list of all kinds' hooks. Runs of one target wait for each other, so the last one always sees the last
 * tip. Session `origin` is told of the end of a proof the run starts.
 */
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { closeEngine } from "../base/engine.ts";
import { withLock } from "../base/lock.ts";
import { factoryHome, repoDirName } from "../base/settings.ts";
import { errorText } from "../base/util.ts";
import { syncDependents, type SyncHooks } from "../central/central.ts";
import { landedCommits, syncedPlans, syncRecords } from "../plan/sync-facts.ts";
import type { WaveFile } from "../wave/wave-record.ts";
import { listWaves } from "../wave/wave-store.ts";
import { syncedWaves, type RecentWaves } from "../wave/wave-sync.ts";
import { syncedWorkspaces } from "./workspace-sync.ts";

/** Made anew for each run, which looks at one repository: plans and waves share one reading of its waves. */
function everyKind(): SyncHooks[] {
  let listing: Promise<WaveFile[]> | undefined;
  const recentWaves: RecentWaves = (repo) => (listing ??= listWaves({ repo }));
  return [syncedPlans(recentWaves), syncedWaves(syncRecords, recentWaves), syncedWorkspaces];
}

/** Brings what lands on `target` of `repo` up to it, after the runs of the same target before it. */
export async function syncMovedTarget(repo: string, target: string, origin: string | null = null): Promise<void> {
  const dir = join(factoryHome(), "target-syncs");
  await mkdir(dir, { recursive: true });
  const lock = join(dir, `${repoDirName(repo)}.${encodeURIComponent(target)}.lock`);
  await withLock(lock, `a sync of ${target} runs`, Infinity, () => syncDependents(repo, target, process.env, { kinds: everyKind(), landed: landedCommits, origin }));
}

if (import.meta.main) {
  const [repo, target, origin] = process.argv.slice(2) as [string, string, string?];
  try {
    await syncMovedTarget(repo, target, origin);
    await closeEngine();
  } catch (error) {
    console.error(`${new Date().toISOString()} ${repo} ${target}: ${errorText(error)}`);
    process.exit(1);
  }
}
