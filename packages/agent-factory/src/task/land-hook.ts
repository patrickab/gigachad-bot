/**
 * The push and the hook job that follow a landing once a target branch fast-forwarded: a plan's landing, a wave's or
 * workspace's on the default branch and a lone task's merge, never a merge into a wave's or plan's central branch.
 * - Consumed by `publishLanding` (`central-worktree/land.ts`), the one caller of `pushLanded` and `startLandHook` on the landing
 *   path. Consumes `upstream.ts` to bring in what other hosts landed and to check that merge
 * - `pushLanded`: the push of the landed commit to its target's upstream (unless `push: false`), at once, so its outcome is
 *   recorded. Never the branch by name: a commit made on it after the landing is unchecked
 * - `pushPlanCentral`: the same push of a plan's central branch at a merged commit to the remote of its target's upstream, so
 *   another repository's plan can pin it by git (`plan-approval.ts`, which asks again after a refused one)
 * - `startLandHook`: `hooks.after_land` (contract after-land-hook), detached in the main checkout, so it may outlive its
 *   caller; it also carries a refused push, so the declaring session hears of both once (`plans` notices). Its files in
 *   `land-hooks/` of the factory home: `<id>.json` the declaration, `<id>.log` the output, `<id>.exit` the exit code
 * - Once per landing, also across restarts: the id derives from (repo, branch, commit) and the declaration is created
 *   exclusively before the job starts; a start that fails removes it again, so a later start can run it
 * - A kind of `src/base/job.ts`: it owns the runner's lock; the runner writes `.exit` before `runJob` gives the lock up
 * - The commands run in order; the first that fails ends the run with its exit code
 */
import { createHash } from "node:crypto";
import { mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { MERGE_ATTEMPTS } from "merge-queue";
import { hookTimeoutMs, type FactoryConfig } from "../base/config.ts";
import { git, isAncestor } from "../base/git.ts";
import { jobsOf, runJob, startJob, type JobKind } from "../base/job.ts";
import { runCommand } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import type { GateRequirement } from "./merge.ts";
import { bringUpstreamIn, gatesOnMerge, upstreamOf, type Upstream } from "./upstream.ts";
import { errorText, FactoryError, ifMissing, short, writeAtomic } from "../base/util.ts";

export interface LandHook {
  repo: string;
  /** The target branch that moved. */
  branch: string;
  commit: string;
  /** The plan's store for a plan's landing, null for a task's merge. */
  plan: string | null;
  /** The declaring Pi session, null from the CLI. */
  origin: string | null;
  commands: string[][];
  /** Git's error line of the landing's refused push (`PushOutcome.error`), null when none was refused. */
  pushError: string | null;
}

/** What the push of a landing did. */
export interface LandedPush extends PushOutcome {
  /** Another host's landing came into the local target: the caller tells the target's dependents (`targetMoved`). */
  isTargetMoved: boolean;
}

/** What a push of a landing or of a plan's central branch did. */
export interface PushOutcome {
  /** The line shown of it (task record, `plans.finish`, a dependent wave's goal): pushed, not pushed or refused. */
  line: string;
  /** Git's error line of a refused push, else null. */
  error: string | null;
}

export interface LandHookEnd extends LandHook {
  origin: string;
  id: string;
  exitCode: number;
  /** The last `TAIL_LINES` lines of its output. */
  tail: string;
  log: string;
}

/** A hook's declaration and its exit code, null while it runs. */
type LandHookRecord = LandHook & { exitCode: number | null };

const TAIL_LINES = 10;
/** The exit code of a command that could not be started (not found, not executable), as a shell answers it. */
const NOT_STARTED_EXIT = 127;
/** Hex digits of a hook's id: unique enough among one factory home's landings. */
const ID_LENGTH = 32;

export const landHooksDir = () => join(factoryHome(), "land-hooks");
const declarationPath = (id: string) => join(landHooksDir(), `${id}.json`);
const logPath = (id: string) => join(landHooksDir(), `${id}.log`);
const exitPath = (id: string) => join(landHooksDir(), `${id}.exit`);

const landHookKind: JobKind<LandHookRecord> = {
  name: "land hook",
  runner: join(import.meta.dirname, "land-hook.ts"),
  files: (id) => ({ lock: join(landHooksDir(), `${id}.runner.lock`), log: logPath(id) }),
  ids: async () => {
    const names = await ifMissing(readdir(landHooksDir()), []);
    return names.filter((name) => name.endsWith(".json")).map((name) => name.slice(0, -".json".length));
  },
  read: async (id) => {
    const declaration = await ifMissing(readFile(declarationPath(id), "utf8"), null);
    if (declaration === null) throw new FactoryError("not_found", `no land hook has the id "${id}"`);
    const exit = await ifMissing(readFile(exitPath(id), "utf8"), null);
    return { ...(JSON.parse(declaration) as LandHook), exitCode: exit === null ? null : Number(exit) };
  },
  ended: (record) => record.exitCode !== null,
  origin: (record) => record.origin,
};

/** The variables the hook's commands get on top of the caller's environment. */
export function landHookEnv(hook: LandHook): Record<string, string> {
  const landing = { FACTORY_REPO: hook.repo, FACTORY_BRANCH: hook.branch, FACTORY_COMMIT: hook.commit };
  return hook.plan === null ? landing : { ...landing, FACTORY_PLAN: hook.plan };
}

function landHookId({ repo, branch, commit }: LandHook): string {
  return createHash("sha256").update(`${repo}\0${branch}\0${commit}`).digest("hex").slice(0, ID_LENGTH);
}

/** Creates the declaration of `id` unless it exists; false when it did: that landing's hook started already. */
async function declare(id: string, hook: LandHook): Promise<boolean> {
  try {
    await writeFile(declarationPath(id), JSON.stringify(hook), { flag: "wx" });
    return true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "EEXIST") return false;
    throw error;
  }
}

/**
 * Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to
 * run or tell (no commands, no refused push): no start.
 */
export async function startLandHook(hook: LandHook, env: RunnerEnv): Promise<void> {
  if (hook.commands.length === 0 && hook.pushError === null) return;
  const id = landHookId(hook);
  await mkdir(landHooksDir(), { recursive: true });
  if (!(await declare(id, hook))) return;
  try {
    await startJob(landHookKind, id, { env, vars: landHookEnv(hook), cwd: hook.repo });
  } catch (error) {
    await rm(declarationPath(id), { force: true });
    throw error;
  }
}

/** Whether the upstream, as last pushed or fetched, holds `commit`. */
async function isHeldByUpstream(repo: string, { trackingRef }: Upstream, commit: string): Promise<boolean> {
  if (trackingRef === "") return false;
  return (await git(runCommand, repo, ["for-each-ref", "--contains", commit, trackingRef])) !== "";
}

/** Pushes `refspec` to `remote`; null when it was pushed, else git's error line. */
async function pushRefused(repo: string, remote: string, refspec: string): Promise<string | null> {
  // Nobody could answer a credentials prompt.
  const result = await runCommand(["git", "push", remote, refspec], { cwd: repo, env: { GIT_TERMINAL_PROMPT: "0" }, timeoutMs: hookTimeoutMs() });
  if (result.exitCode === 0) return null;
  const lines = result.output.split("\n").map((line) => line.trim());
  return lines.find((line) => /^(error|fatal):|^! /.test(line)) ?? (result.timedOut ? `git push timed out after ${hookTimeoutMs()} ms` : `git push exited ${result.exitCode}`);
}

/**
 * Pushes `commit`, landed on `branch`, to the branch's upstream; null with `push: false`. When other hosts landed
 * meanwhile, their commits come in and the merge of both is pushed once `gates`, those of the landing itself, passed on it.
 */
export async function pushLanded(repo: string, branch: string, commit: string, config: FactoryConfig, gates: GateRequirement): Promise<LandedPush | null> {
  if (!config.push) return null;
  const upstream = await upstreamOf(repo, branch);
  if (upstream === null) return { line: "not pushed: no upstream", error: null, isTargetMoved: false };
  const check = gatesOnMerge(repo, config, gates);
  let isTargetMoved = false;
  let error = await pushRefused(repo, upstream.remote, `${commit}:${upstream.ref}`);
  for (let attempt = 0; error !== null && attempt < MERGE_ATTEMPTS; attempt += 1) {
    const { tip, isMoved, holdsUpstream, problem } = await bringUpstreamIn(repo, branch, config, check);
    isTargetMoved ||= isMoved;
    // Git also refuses a commit older than the upstream's: a later landing's push took this one along.
    if (await isHeldByUpstream(repo, upstream, commit)) {
      error = null;
      break;
    }
    if (!holdsUpstream) {
      error = problem ?? error;
      // Another landing or a catch-up moved the branch while the gates ran: look again.
      if ((await git(runCommand, repo, ["rev-parse", `refs/heads/${branch}`])) !== tip) continue;
      break;
    }
    // The branch holds both landings also when their packages did not install.
    if (problem !== null) console.error(problem);
    if (!isMoved) {
      // Git refused the landing itself, or a catch-up brought the other one in: then the branch's tip holds both.
      if (tip === commit || !(await isAncestor(runCommand, repo, commit, tip))) break;
      const refusal = await check(tip, upstream.trackingRef);
      if (refusal !== null) {
        error = refusal;
        break;
      }
    }
    error = await pushRefused(repo, upstream.remote, `${tip}:${upstream.ref}`);
  }
  if (error === null) return { line: `pushed ${branch} to ${upstream.remote} at ${short(commit)}`, error: null, isTargetMoved };
  return { line: `push refused: ${error}`, error, isTargetMoved };
}

/**
 * Pushes `commit` as `refs/heads/<branch>` to the remote of `target`'s upstream; its line is the pushed ref
 * (`<remote>/<branch> at <commit>`) or why it was not pushed.
 */
export async function pushPlanCentral(repo: string, branch: string, target: string, commit: string, config: FactoryConfig): Promise<PushOutcome> {
  if (!config.push) return { line: "not pushed: push: false", error: null };
  const upstream = await upstreamOf(repo, target);
  if (upstream === null) return { line: `not pushed: ${target} has no upstream`, error: null };
  const error = await pushRefused(repo, upstream.remote, `${commit}:refs/heads/${branch}`);
  const line = error === null ? `${upstream.remote}/${branch} at ${commit}` : `not pushed: push refused: ${error}`;
  return { line, error };
}

/** The hooks `origin` declared, read once: a hook that ends meanwhile cannot be missed by both answers. */
export async function landHooksOf(origin: string): Promise<{ ended: LandHookEnd[]; isRunning: boolean }> {
  const jobs = await jobsOf(landHookKind, origin);
  const ended: LandHookEnd[] = [];
  for (const { id, record, state } of jobs) {
    if (state !== "ended") continue;
    const { exitCode, ...hook } = record;
    const output = await ifMissing(readFile(logPath(id), "utf8"), "");
    const tail = output.trimEnd().split("\n").slice(-TAIL_LINES).join("\n");
    ended.push({ ...hook, origin, id, exitCode: exitCode as number, tail, log: logPath(id) });
  }
  return { ended, isRunning: jobs.some((job) => job.state === "running") };
}

/** The ended hooks `origin` declared. */
export async function endedLandHooksOf(origin: string): Promise<LandHookEnd[]> {
  return (await landHooksOf(origin)).ended;
}

/** Runs the commands with the runner's stdio (the log file); the exit code of the first that fails, else 0. */
async function runCommands(commands: string[][]): Promise<number> {
  for (const argv of commands) {
    console.log(`$ ${argv.join(" ")}`);
    let exitCode: number;
    try {
      exitCode = await Bun.spawn(argv, { stdio: ["ignore", "inherit", "inherit"] }).exited;
    } catch (error) {
      console.error(errorText(error));
      exitCode = NOT_STARTED_EXIT;
    }
    if (exitCode !== 0) return exitCode;
  }
  return 0;
}

if (import.meta.main) {
  const id = process.argv[2] ?? "";
  await runJob(landHookKind, id, async () => {
    const { commands } = JSON.parse(await readFile(declarationPath(id), "utf8")) as LandHook;
    const exitCode = await runCommands(commands);
    await writeAtomic(exitPath(id), String(exitCode));
  });
}
