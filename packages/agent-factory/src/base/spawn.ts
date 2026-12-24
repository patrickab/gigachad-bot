/**
 * The detached spawn of a factory runner, in its own process group, its output appended to a log file.
 * - `runnerSpawn` is the one place that decides a systemd user scope (when `systemd-run` is on PATH), in the slice of
 *   all runners and agents or, inside it, that of the standing runners
 * - `holdFactoryCpuWeight` makes everything the factory runs yield a busy CPU to the user's own programs
 * - A scope whose `systemd-run` fails at once is not a runner: the plain detached spawn takes its place, so the lock
 *   is never handed to a dead pid
 * - Imports only node built-ins and `control-group.ts`, which keeps to them too: a task's runner imports it
 */
import { spawn, type ChildProcess } from "node:child_process";
import { closeSync, existsSync, openSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { AGENTS_SLICE, FACTORY_SLICE, STANDING_SLICE, readCpuWeight, sliceControlGroup } from "./control-group.ts";

/** The environment of the runners a caller starts (`process.env` when it gives none). */
export type RunnerEnv = Record<string, string | undefined>;

/** `Bun.which` reads the PATH the process started with unless it is given the current one. */
export function onPath(binary: string): string | null {
  return Bun.which(binary, { PATH: process.env.PATH ?? "" });
}

/**
 * The factory's share of a busy CPU, next to the 100 of the slice of the user's programs: agents fill the cores nobody
 * else needs. Only the weight of `factory.slice` does that; a runner's own ranks it among the factory's units.
 */
const RUNNER_CPU_WEIGHT = 20;

/** Where a runner's scope is placed; the machine sampler takes only those outside `STANDING_SLICE` for work. */
type RunnerSlice = typeof AGENTS_SLICE | typeof STANDING_SLICE;

/** What a systemd user scope needs to reach the user manager; copied from the host when `env` lacks it. */
const SYSTEMD_USER_ENV = ["XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"];

/**
 * The argv and environment of a runner. With `systemdRun` (on PATH) and the user manager reachable (`XDG_RUNTIME_DIR`)
 * it runs in a transient user scope of its own (`--collect`: unloaded even when it failed), outside the caller's
 * process group and control group: a restart of the service or the terminal the caller lived in leaves it. Else the
 * command as it is (detached by `spawnDetached`). `systemd-run --scope` execs the command, so the spawned pid and its
 * command line are the runner's (`lockRunner` finds it).
 */
function runnerSpawn(command: string[], env: RunnerEnv, hostEnv: RunnerEnv, systemdRun: string | null, slice: RunnerSlice): { argv: string[]; env: RunnerEnv } {
  if (systemdRun === null || (env.XDG_RUNTIME_DIR ?? hostEnv.XDG_RUNTIME_DIR) === undefined) return { argv: command, env };
  const scopeEnv = { ...env };
  for (const key of SYSTEMD_USER_ENV) if (scopeEnv[key] === undefined && hostEnv[key] !== undefined) scopeEnv[key] = hostEnv[key];
  return { argv: [systemdRun, "--user", "--scope", "--quiet", "--collect", `--slice=${slice}`, `--property=CPUWeight=${RUNNER_CPU_WEIGHT}`, "--", ...command], env: scopeEnv };
}

/**
 * Makes `factory.slice` carry `RUNNER_CPU_WEIGHT` until logout; call it before placing a unit in one of its slices.
 * - Answers whether it had to set the weight; a weight that holds costs one file read
 * - Never throws or waits: the weight also reaches a slice that already runs, or that starts later
 */
export function holdFactoryCpuWeight(env: RunnerEnv = process.env, factoryGroup = sliceControlGroup(FACTORY_SLICE)): boolean {
  const runtimeDirectory = env.XDG_RUNTIME_DIR;
  const hasUserManager = runtimeDirectory !== undefined && existsSync(join(runtimeDirectory, "systemd", "private"));
  if (!hasUserManager || readCpuWeight(factoryGroup) === RUNNER_CPU_WEIGHT) return false;
  const systemctl = onPath("systemctl");
  if (systemctl === null) return false;
  const setWeight = ["--user", "set-property", "--runtime", FACTORY_SLICE, `CPUWeight=${RUNNER_CPU_WEIGHT}`];
  try {
    const child = spawn(systemctl, setWeight, { cwd: "/", detached: true, env, stdio: "ignore" });
    // Without the priority a runner still works; the next start tries again.
    child.once("error", () => {});
    child.unref();
  } catch {
    return false;
  }
  return true;
}

/** How long a scoped spawn must live to count: `systemd-run` that cannot reach the user manager exits sooner. */
const SCOPE_GRACE_MS = 250;
const SCOPE_POLL_MS = 5;

/** The command line of `pid`, "" when it is unreadable (gone, or a zombie). */
function cmdline(pid: number): string {
  try {
    return readFileSync(`/proc/${pid}/cmdline`, "utf8");
  } catch {
    return "";
  }
}

/**
 * Resolves once the child runs its own command or ended. Bun reports `spawn` while the forked child may still show
 * this process's command line (often under load): `lockRunner` would not know the runner, `scopeFails` would take the
 * scope for exec'd.
 */
async function startChild(argv: string[], env: RunnerEnv, logPath: string, cwd: string): Promise<ChildProcess> {
  const log = openSync(logPath, "a");
  let child: ChildProcess;
  try {
    child = spawn(argv[0], argv.slice(1), { cwd, detached: true, env, stdio: ["ignore", log, log] });
  } finally {
    closeSync(log);
  }
  await new Promise((resolveSpawn, reject) => {
    child.once("spawn", resolveSpawn);
    child.once("error", reject);
  });
  const own = cmdline(process.pid);
  for (let line = cmdline(child.pid ?? 0); (line === "" || line === own) && child.exitCode === null && child.signalCode === null; line = cmdline(child.pid ?? 0)) {
    await new Promise((resolveTick) => setTimeout(resolveTick, SCOPE_POLL_MS));
  }
  return child;
}

/** Whether `pid` still runs `systemdRun` (as argv[0], or argv[1] under a script's interpreter); "" argv when unreadable. */
function stillRuns(pid: number, systemdRun: string): { readable: boolean; still: boolean } {
  const argv = cmdline(pid).split("\0");
  return { readable: argv[0] !== "", still: argv[0] === systemdRun || argv[1] === systemdRun };
}

/**
 * Whether the scope `child` (`systemd-run` at `systemdRun`) fails before it execs the runner: it exits with a failure
 * within `SCOPE_GRACE_MS` while its pid still runs `systemd-run`. Resolves as soon as the pid runs anything else, so a
 * working scope costs no wait; still `systemd-run` at the deadline counts as working (the fallback would run it twice).
 */
async function scopeFails(child: ChildProcess, systemdRun: string): Promise<boolean> {
  const deadline = Date.now() + SCOPE_GRACE_MS;
  for (;;) {
    const { readable, still } = stillRuns(child.pid ?? 0, systemdRun);
    if (readable && !still) return false;
    if (child.exitCode !== null || child.signalCode !== null) return child.exitCode !== 0;
    if (Date.now() >= deadline) return false;
    await new Promise((resolveTick) => setTimeout(resolveTick, SCOPE_POLL_MS));
  }
}

/**
 * Starts `command` (through `runnerSpawn`) detached in `cwd` with `env`, output appended to `logPath`. Resolves with its
 * pid. A scoped spawn that fails before it execs the runner (`scopeFails`) is replaced by the plain one.
 */
export async function spawnDetached(command: string[], env: RunnerEnv, logPath: string, cwd: string, slice: RunnerSlice = AGENTS_SLICE): Promise<number | undefined> {
  const systemdRun = onPath("systemd-run");
  const runner = runnerSpawn(command, env, process.env, systemdRun, slice);
  const isScoped = runner.argv !== command;
  if (isScoped) holdFactoryCpuWeight(runner.env);
  let child = await startChild(runner.argv, runner.env, logPath, cwd);
  if (systemdRun !== null && isScoped && (await scopeFails(child, systemdRun))) child = await startChild(command, env, logPath, cwd);
  child.unref();
  return child.pid;
}

/** Signals a runner's process group (it leads one), else the runner alone. */
export function signalRunner(pid: number, signal: NodeJS.Signals): void {
  // A runner leads its own process group, Pi is in it. Every command the plugin starts has a group of its own
  // (`run.ts`), so a Pi killed with SIGKILL leaves those running.
  for (const target of [-pid, pid]) {
    try {
      process.kill(target, signal);
      return;
    } catch {
      // not a group leader, or gone already
    }
  }
}

/**
 * Ends the runners `find` lists: SIGTERM, SIGKILL after 10 s, an error after 10 s more. Each pass signals the ones it
 * has not yet: a runner that appears meanwhile (a task's runner that ends pokes its wave) is stopped too.
 */
export async function stopProcesses(find: () => Promise<number[]>, what: string): Promise<void> {
  for (const signal of ["SIGTERM", "SIGKILL"] as const) {
    const signalled = new Set<number>();
    const deadline = Date.now() + 10_000;
    for (;;) {
      const pids = await find();
      if (pids.length === 0) return;
      if (Date.now() > deadline) break;
      for (const pid of pids.filter((pid) => !signalled.has(pid))) {
        signalled.add(pid);
        signalRunner(pid, signal);
      }
      await Bun.sleep(100);
    }
  }
  throw new Error(`${what} does not end`);
}
