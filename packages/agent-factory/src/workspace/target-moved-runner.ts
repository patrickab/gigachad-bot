/**
 * `bun target-moved-runner.ts <repo> <target>`: the detached runner `task/target-moved.ts` starts. Runs of one target
 * wait for each other, so the last one always sees the last tip.
 */
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { withLock } from "../base/lock.ts";
import { factoryHome, repoDirName } from "../base/settings.ts";
import { errorText } from "../base/util.ts";
import { syncDependents } from "./sync-dependents.ts";

/** Brings what lands on `target` of `repo` up to it, after the runs of the same target before it. */
export async function syncMovedTarget(repo: string, target: string): Promise<void> {
  const dir = join(factoryHome(), "target-syncs");
  await mkdir(dir, { recursive: true });
  const lock = join(dir, `${repoDirName(repo)}.${encodeURIComponent(target)}.lock`);
  await withLock(lock, `a sync of ${target} runs`, Infinity, () => syncDependents(repo, target, process.env));
}

if (import.meta.main) {
  const [repo, target] = process.argv.slice(2) as [string, string];
  try {
    await syncMovedTarget(repo, target);
  } catch (error) {
    console.error(`${new Date().toISOString()} ${repo} ${target}: ${errorText(error)}`);
    process.exit(1);
  }
}
