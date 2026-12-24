/**
 * Tells the factory that a branch moved or turned green: every worktree that lands on it is brought up to it.
 * - Called once a new commit is recorded as mergeable, else the sync would prove it again: after a wave's `merge` event
 *   (`wave-runner.ts`), a plan's `landed` event (`plan-landing.ts`), the merge of a task outside a wave (`ops.ts`) and a passed proof
 *   (`gates-prove.ts`), which a session's landing gets from its full run
 * - The work is a detached runner's (`workspace/target-moved-runner.ts`, `syncDependents`): it needs higher areas
 * - Without an open workspace in the repository nothing starts (one may land on a plan's branch that follows): waves and tasks sync from their own runners
 */
import { mkdir, readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { primaryCheckout } from "../base/git.ts";
import { inheritableEnv, runCommand } from "../base/run.ts";
import { factoryHome } from "../base/settings.ts";
import { onPath, spawnDetached, type RunnerEnv } from "../base/spawn.ts";
import { errorText, ifMissing } from "../base/util.ts";

const RUNNER_PATH = join(import.meta.dirname, "..", "workspace", "target-moved-runner.ts");

/** Starts the sync of what lands on `target` of the repository `cwd` lies in; a failure is only logged. */
export async function pokeDependents(cwd: string, target: string, env: RunnerEnv = process.env): Promise<void> {
  try {
    const { primary: repo } = await primaryCheckout(runCommand, cwd);
    if (!(await hasOpenWorkspace(repo))) return;
    const bun = onPath("bun");
    if (bun === null) throw new Error("bun is not on PATH");
    const logs = join(factoryHome(), "target-syncs");
    await mkdir(logs, { recursive: true });
    await spawnDetached([bun, RUNNER_PATH, repo, target], inheritableEnv(env), join(logs, "runner.log"), import.meta.dirname);
  } catch (error) {
    console.error(`factory: the worktrees on ${target} were not synced: ${errorText(error)}`);
  }
}

/** Read as plain JSON: the records belong to a higher area (`workspace/workspaces.ts`). */
async function hasOpenWorkspace(repo: string): Promise<boolean> {
  const dir = join(factoryHome(), "workspaces");
  const names = (await ifMissing(readdir(dir), [])).filter((name) => name.endsWith(".json"));
  const records = await Promise.all(names.map(async (name) => JSON.parse(await readFile(join(dir, name), "utf8")) as { repo: string; state: string }));
  return records.some((record) => record.repo === repo && (record.state === "open" || record.state === "conflict"));
}
