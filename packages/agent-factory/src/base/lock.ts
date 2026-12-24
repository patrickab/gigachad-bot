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
import { procStart, unlockFile, writeAtomic } from "memory-store";
import { startMachineSampler } from "./machine-sampler.ts";
import { AGENTS_SLICE, STANDING_SLICE } from "./control-group.ts";
import { inheritableEnv } from "./run.ts";
import { onPath, spawnDetached, type RunnerEnv } from "./spawn.ts";

export { lockFile, lockHeld, procStart, unlockFile, withLock } from "memory-store";

async function lockOwner(pid: number): Promise<string> {
  return `${pid} ${(await procStart(pid)) ?? "0"}\n`;
}

/** Liveness from `/proc`: the pid runs and its start time is `start`, which a reused pid never repeats. */
export async function procAlive(pid: number, start: string): Promise<boolean> {
  return (await procStart(pid)) === start;
}

/** The runner holding the lock file `path`: its pid when that process runs with `id` among its arguments, else null. */
export async function lockRunner(path: string, id: string): Promise<number | null> {
  const pid = Number((await readFile(path, "utf8").catch(() => "")).split(" ")[0]);
  if (!(pid > 0)) return null;
  return (await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "")).split("\0").includes(id) ? pid : null;
}

/** Passes the lock file `path` to the process `pid` (a runner this process spawned); only while this process holds it. */
export async function handLockFile(path: string, pid: number): Promise<void> {
  const text = await readFile(path, "utf8").catch(() => "");
  if (text.split(" ")[0] === String(process.pid)) await writeAtomic(path, await lockOwner(pid));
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
 * Starts `bun <argv>` detached in `cwd` (`spawnDetached`), output appended to `log`, with the `inheritableEnv` of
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
    pid = await spawnDetached([bun, ...runner.argv], { ...inheritableEnv(runner.env), ...runner.vars }, runner.log, runner.cwd, slice);
    if (pid === undefined) throw new Error("the runner did not start");
  } catch (error) {
    await unlockFile(runner.lock);
    throw error;
  }
  await handLockFile(runner.lock, pid);
}
