/**
 * The explainer of each repository (contract finding-explainer): the detached job that runs its queue
 * (`explainer-queue.ts`), what wakes it and what it answers about itself. Its agents are scouts of role `explainer`.
 * - An agent is asked for `finding_outcomes` as its typed answer
 * - A job is the folder `explainers/<memory_store's name>/` under the factory home, also its id: the lock, the queue's
 *   record, and `checkout`, the primary checkout it was last woken for. It needs no `factory.yaml` and no registration
 * - Waking is cheap and repeatable: it starts a job only where there is work and none runs. A job looks for work once more
 *   after it gave up its lock (`explainer-runner.ts`), so a finding stored while it ended is not left waiting
 * - `wakeExplainers` and `cleanUpFindings` work in the machine's current release, as an agent of an older one calls them;
 *   a sandbox starts and requests nothing
 * - A runner gets none of the calling agent's values: they would name a task or scout it does not belong to
 * - A repository whose folder name cannot be a memory_store (`.os`) has no log: nothing ever waits there
 */
import { existsSync } from "node:fs";
import { mkdir, readdir, readFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { FINDING_OUTCOMES } from "agent-definitions/contracts";
import { MemoryStoreError } from "memory-store";
import { finishCleanUp, readReportedFindings, requestCleanUp, requestedCleanUp, waitingForExplanation } from "memory-store/exploration";
import { headCommit, repoStoreName } from "memory-store/repo-map";
import type { ExplainerState } from "../answers.ts";
import { AGENT_VALUE_NAMES } from "../base/agent-values.ts";
import { factoryHome } from "../base/home.ts";
import { startJob, type JobKind } from "../base/job.ts";
import { lockHeld } from "../base/lock.ts";
import { startInRelease } from "../base/release-call.ts";
import { currentFactoryRoot } from "../base/release-roots.ts";
import { isSandboxCall } from "../base/run.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";
import { errorText, FactoryError, ifMissing, isBusy, writeAtomic } from "../base/util.ts";
import type { AgentCaller } from "./agent-runs.ts";
import { readCleanUpWork, readQueueRecord, type ExplainerAgent, type QueueRecord } from "./explainer-queue.ts";
import { scoutDir, sendScout, waitForScout } from "./scouts.ts";

export type WokenExplainers = { explainers: ExplainerState[] };

/** Nobody's session: the scouts belong to the repository and make no notice. */
const EXPLAINER_CALLER: AgentCaller = { kind: "session", id: null };

const explainersDir = (): string => join(factoryHome(), "explainers");
const explainerDir = (store: string): string => join(explainersDir(), store);
const checkoutPath = (dir: string): string => join(dir, "checkout");

/** The primary checkout the explainer in `dir` was last woken for. */
export function readCheckout(dir: string): Promise<string> {
  return readFile(checkoutPath(dir), "utf8");
}

export const explainerJob: JobKind<QueueRecord> = {
  name: "explainer",
  runner: join(import.meta.dirname, "explainer-runner.ts"),
  files: (dir) => ({ lock: join(dir, "lock"), log: join(dir, "runner.log") }),
  ids: async () => (await ifMissing(readdir(explainersDir()), [])).sort().map(explainerDir),
  read: readQueueRecord,
  ended: (record) => record.current === null,
  origin: () => null,
};

/** The explainer of the repository with the primary checkout `repo`: a scout there per run. */
export function scoutExplainer(repo: string): ExplainerAgent {
  return {
    headCommit: () => headCommit(repo),
    start: async (brief) => {
      const { dir } = await sendScout({
        type: "explainer", task: brief, answer: FINDING_OUTCOMES.name, params: {}, caller: EXPLAINER_CALLER, plan: null, repo, waveOverrides: null, dir: repo,
      });
      return basename(dir);
    },
    answer: async (id) => {
      const dir = scoutDir(EXPLAINER_CALLER, id);
      let waited = await waitForScout(dir);
      while (waited.timedOut) waited = await waitForScout(dir);
      const { report, answer, error, interrupted, state } = waited.scout;
      if (report === null) throw new Error(error ?? (interrupted ? "the explainer's process died" : `the explainer ended ${state}`));
      return { report, answer };
    },
  };
}

/** Whether the memory_store of this name can hold findings: a folder name such as `.os` cannot. */
async function canHoldFindings(store: string): Promise<boolean> {
  try {
    await requestedCleanUp(store);
    return true;
  } catch (error) {
    if (error instanceof MemoryStoreError && error.code === "invalid_path") return false;
    throw error;
  }
}

/** The state of the explainer of the repository with the primary checkout `repo`. */
export async function explainerState(repo: string): Promise<ExplainerState> {
  const store = await repoStoreName(repo);
  if (!(await canHoldFindings(store))) return { repo, running: null, findings: [], waiting: 0, coolingDownUntil: null, cleanUp: null };

  const { current, coolingDownUntil, cleanUpMisses } = await readQueueRecord(explainerDir(store));
  const findings = (current?.run.ids ?? []).map((id) => ({ exploration: current!.run.exploration, id }));
  const waiting = waitingForExplanation(await readReportedFindings(store));
  const isInRun = (id: string): boolean => current?.run.kind === "explain" && current.run.ids.includes(id);
  const cleanUp = await readCleanUpWork(store, cleanUpMisses);
  const isCoolingDown = coolingDownUntil !== null && Date.now() < Date.parse(coolingDownUntil);
  return {
    repo,
    running: current?.run.kind ?? null,
    findings,
    waiting: waiting.filter(({ id }) => !isInRun(id)).length,
    coolingDownUntil: isCoolingDown ? coolingDownUntil : null,
    cleanUp: cleanUp && { since: cleanUp.since, left: cleanUp.logs.reduce((sum, { ids }) => sum + ids.length, 0) },
  };
}

/** The primary checkouts explainers were woken for and that still exist. */
async function wokenCheckouts(): Promise<string[]> {
  const checkouts = await Promise.all((await explainerJob.ids()).map((dir) => ifMissing(readCheckout(dir), null)));
  return checkouts.filter((checkout) => checkout !== null).filter((checkout) => existsSync(checkout));
}

/** Starts the explainer of `repo` (a primary checkout) where it has work and does not run; without `repo` that of every repository woken before. */
export async function wakeExplainers(repo?: string, env: RunnerEnv = process.env): Promise<WokenExplainers> {
  const wakeHere = async (): Promise<WokenExplainers> => {
    if (repo !== undefined) return { explainers: [await wakeExplainer(repo, env)] };
    return forEachWoken((checkout) => wakeExplainer(checkout, env));
  };
  if (isSandboxCall()) return repo === undefined ? forEachWoken(explainerState) : { explainers: [await explainerState(repo)] };
  return startInRelease(await currentFactoryRoot(), "explainers.wake", repo === undefined ? {} : { repo }, { env: withoutAgentValues(env) }, wakeHere);
}

/** What `visit` answers for each repository woken before; one that fails is logged and keeps no other from its turn. */
async function forEachWoken(visit: (checkout: string) => Promise<ExplainerState>): Promise<WokenExplainers> {
  const explainers: ExplainerState[] = [];
  for (const checkout of await wokenCheckouts()) {
    try {
      explainers.push(await visit(checkout));
    } catch (error) {
      console.error(`explainer of ${checkout}: ${errorText(error)}`);
    }
  }
  return { explainers };
}

/** `wakeExplainers` for one repository in this process's release; answers its state before the start. */
async function wakeExplainer(repo: string, env: RunnerEnv): Promise<ExplainerState> {
  await rememberCheckout(repo);
  const state = await explainerState(repo);
  const hasWork = state.running !== null || state.waiting > 0 || state.cleanUp !== null;
  if (hasWork) await startExplainer(repo, env);
  return state;
}

/** Requests a clean-up of all findings of `repo` (a primary checkout) and starts its explainer; `refused` while one is unfinished. */
export async function cleanUpFindings(repo: string, env: RunnerEnv = process.env): Promise<ExplainerState> {
  if (isSandboxCall()) throw new FactoryError("refused", "a preview starts no clean-up of findings");
  return startInRelease(await currentFactoryRoot(), "explainers.cleanUp", { repo }, { env: withoutAgentValues(env) }, async () => {
    const store = await repoStoreName(repo);
    if (!(await canHoldFindings(store))) throw new FactoryError("refused", `no findings can be kept for a repository whose folder is named ${store}, so there is nothing to clean up`);
    // Before the request: a process that dies in between leaves none the sweep does not know of.
    await rememberCheckout(repo);
    await requestCleanUp(store);
    try {
      await startExplainer(repo, env);
    } catch (error) {
      await finishCleanUp(store);
      throw error;
    }
    return explainerState(repo);
  });
}

async function rememberCheckout(repo: string): Promise<void> {
  const dir = explainerDir(await repoStoreName(repo));
  if ((await ifMissing(readCheckout(dir), null)) === repo) return;
  await mkdir(dir, { recursive: true });
  await writeAtomic(checkoutPath(dir), repo);
}

/** Starts the job of `repo`'s explainer unless one runs or is being started. */
async function startExplainer(repo: string, env: RunnerEnv): Promise<void> {
  const dir = explainerDir(await repoStoreName(repo));
  if (await lockHeld(explainerJob.files(dir).lock)) return;
  try {
    await startJob(explainerJob, dir, { env: withoutAgentValues(env), cwd: import.meta.dirname });
  } catch (error) {
    if (!isBusy(error)) throw error;
  }
}

function withoutAgentValues(env: RunnerEnv): RunnerEnv {
  const agentNames: readonly string[] = [...AGENT_VALUE_NAMES, ASSIGNMENT_ENV];
  return Object.fromEntries(Object.entries(env).filter(([name]) => !agentNames.includes(name)));
}
