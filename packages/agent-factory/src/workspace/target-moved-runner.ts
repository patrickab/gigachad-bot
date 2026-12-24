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

if (import.meta.main) {
  const [repo, target] = process.argv.slice(2) as [string, string];
  const dir = join(factoryHome(), "target-syncs");
  await mkdir(dir, { recursive: true });
  const lock = join(dir, `${repoDirName(repo)}.${encodeURIComponent(target)}.lock`);
  try {
    await withLock(lock, `a sync of ${target} runs`, Infinity, () => syncDependents(repo, target, process.env));
  } catch (error) {
    console.error(`${new Date().toISOString()} ${repo} ${target}: ${errorText(error)}`);
    process.exit(1);
  }
}
