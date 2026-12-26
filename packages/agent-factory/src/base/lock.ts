/**
 * Processes and the pid locks of the factory's runners (a task's, a wave's, a proof's, a scout's).
 * - The lifecycle of the detached runners that are not a task's or a wave's (proof, land hook, scout, architect) is
 *   `job.ts`'s; it builds on these helpers
 * - The lock helpers themselves are memory-store's, re-exported here; a held lock throws its MemoryStoreError `busy`
 * - A lock file holds `<pid> <start time>`: a holder that no longer runs leaves a stale lock the next `lockFile` takes
 *   over
 * - `startRunner` is the one way a runner starts: the caller holds the lock, the spawned runner gets it and removes it
 *   when it exits. Beside it starts the machine sampler (`machine-sampler.ts`) when none runs
 * - `lockRunner` is the one rule of a runner's life: the process the lock names runs with the runner's id among its
 *   arguments
 */
import { readFile } from "node:fs/promises";
import { handLockFile, lockHolderPid, unlockFile } from "memory-store";
import { startMachineSampler } from "./machine-sampler.ts";
import { AGENTS_SLICE, STANDING_SLICE } from "./control-group.ts";
import { runnerEnv } from "./run.ts";
import { onPath, spawnDetached, type RunnerEnv } from "./spawn.ts";

export { handLockFile, lockFile, lockHeld, lockHolderPid, procAlive, procStart, unlockFile, withLock } from "memory-store";

/** The runner holding the lock file `path`: its pid when that process runs with `id` among its arguments, else null. */
export async function lockRunner(path: string, id: string): Promise<number | null> {
  const pid = await lockHolderPid(path);
  if (pid === null) return null;
  return (await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "")).split("\0").includes(id) ? pid : null;
}

export type RunnerStart = {
  lock: string;
  argv: string[];
  env: RunnerEnv;
  vars?: RunnerEnv;
  log: string;
  cwd: string;
  /** The runner stays up without work of its own: it does not keep the machine sampler running. */
  isStanding?: boolean;
};

/**
 * Starts `bun <argv>` detached in `cwd` (`spawnDetached`), output appended to `log`, with the `runnerEnv` of
 * `env` plus `vars`, and hands it the lock file `lock`, which the caller holds. A runner that does not start
 * releases the lock and throws.
 */
export async function startRunner(runner: RunnerStart): Promise<void> {
  // Not awaited: the sampler must not delay the runner, and it never throws.
  void startMachineSampler();
  let pid: number | undefined;
  try {
    const bun = onPath("bun");
    if (bun === null) throw new Error("bun is not on PATH: the factory's runners need it");
    const slice = runner.isStanding ? STANDING_SLICE : AGENTS_SLICE;
    pid = await spawnDetached([bun, ...runner.argv], { ...runnerEnv(runner.env), ...runner.vars }, runner.log, runner.cwd, slice);
    if (pid === undefined) throw new Error("the runner did not start");
  } catch (error) {
    await unlockFile(runner.lock);
    throw error;
  }
  await handLockFile(runner.lock, pid);
}
