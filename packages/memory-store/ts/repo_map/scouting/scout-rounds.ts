/**
 * The scout engine: starts scouts through the factory command, waits for each to end, checks every job through its pass
 * and gives every job with missed paths exactly one retry for those paths.
 *
 * - Consumes the factory's `--call` interface (child process, params as JSON on stdin, one JSON line answered on stdout)
 *   and a ScoutPass, whose `prepare` writes the delivery and whose `missedOf` checks through repo-map
 *   - `scouts.start` without `wait` answers at once; `scouts.get` with `wait` answers after at most 15 minutes, also for
 *     a scout that still runs, so it is repeated until the scout ended or SCOUT_TIME_LIMIT_MS is over
 * - Provides `runScoutJobs` to the notes, overviews and check passes and to the exploring passes; the last two also use
 *   `awaitScout` for a scout started earlier, and `mapWithConcurrency` to keep the limit when they await several
 * - Invariants:
 *   - At most MAX_CONCURRENT_SCOUTS scouts run at once, from start to end: a scout queued inside the factory would use up
 *     its time limit before it ran
 *   - A failed scout run never aborts the others; its job is checked like any other
 *   - A job whose scout may still run (time limit over, or a failed wait) gets no retry: the factory cannot cancel a
 *     scout, and two scouts must not write the same paths
 *     - A wait the factory answers with `not_found` is final: a removed scout runs no more
 *   - Retries start only after every first run returned and was checked; a retry delivers into
 *     `<deliveryDirectory>-retry`; nothing written is ever undone
 *   - Every request of a round is prepared before its first scout starts, so a `prepare` error fails before any scout runs
 *   - `scouts.start` takes the scout's type, its task and that type's params; `writes` is among them exactly when the
 *     request carries it, and an explainer's params name the repository alone
 */
import type { ScoutRun } from "./types.ts";

export const MAX_CONCURRENT_SCOUTS = 4;
export const SCOUT_TIME_LIMIT_MS = 60 * 60 * 1000;

const FINAL_SCOUT_STATES = ["done", "failed", "cancelled"];
const UNKNOWN_SCOUT_CODE = "not_found";

/** What one scout is asked for. concern: its task. role: its type, default scout. writes and length (of the report, default brief): of a scout only. */
export interface ScoutRequest {
  concern: string;
  writes?: string[];
  length?: "brief" | "normal" | "full";
  role?: "scout" | "explainer";
}

/** What a pass supplies to run its scouts. */
export interface ScoutPass {
  repositoryDir: string;
  factoryCommand: string;
  /** Writes what the scout reads for `paths` into `deliveryDirectory` and answers its request. */
  prepare(paths: readonly string[], deliveryDirectory: string): Promise<ScoutRequest>;
  /** Called with the id of the scout started for `paths`, before the engine waits for it. */
  started?(scoutId: string, paths: readonly string[]): Promise<void>;
  /** Those of `paths` not written, in the given order; read through repo-map. Called once per run, also for a failed one. */
  missedOf(paths: readonly string[], run: ScoutRun): Promise<string[]>;
}

/** The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run. */
export interface ScoutJob {
  paths: string[];
  deliveryDirectory: string;
}

/** written and missed together are the job's paths, in their order; scoutRuns: the first run, then the retry if one was made. */
export interface JobOutcome {
  written: string[];
  missed: string[];
  scoutRuns: ScoutRun[];
}

/** One scout run and the job's paths still missed after it. */
interface ScoutAttempt {
  run: ScoutRun;
  missed: string[];
}

/** A factory call that answered no scout; code: of the factory's error, null when it answered none. */
interface FailedCall {
  failure: string;
  code: string | null;
}

/** The parts of the factory's scout this module reads. */
interface FactoryScout {
  id: string;
  state: string;
  error: string | null;
  interrupted: boolean;
  usage: { cost?: number } | null;
  report: string | null;
}

/** The parts of the factory's `--call` answer this module reads. */
interface FactoryAnswer {
  result?: { scout?: FactoryScout };
  error?: { code: string; message: string };
}

/** The params of `scouts.start`, sent as JSON on stdin. */
interface ScoutStartParams {
  type: NonNullable<ScoutRequest["role"]>;
  task: string;
  /** The params of the type. */
  params: {
    repo: string;
    length?: ScoutRequest["length"];
    writes?: string[];
  };
}

/** The params of `scouts.get`, sent as JSON on stdin. */
interface ScoutWaitParams {
  id: string;
  wait: true;
}

interface CommandOutput {
  exitCode: number;
  stdout: string;
  stderr: string;
}

/** One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked again. Outcomes in job order. */
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]> {
  const firstAttempts = await runScoutRound(pass, jobs);

  const needsRetry = (attempt: ScoutAttempt) => attempt.missed.length > 0 && !attempt.run.mayStillRun;
  const retriedJobIndices = jobs.flatMap((_, jobIndex) => (needsRetry(firstAttempts[jobIndex]) ? [jobIndex] : []));
  const retryJobs = retriedJobIndices.map((jobIndex) => ({
    paths: firstAttempts[jobIndex].missed,
    deliveryDirectory: `${jobs[jobIndex].deliveryDirectory}-retry`,
  }));
  const retryAttempts = await runScoutRound(pass, retryJobs);
  const retryAttemptByJobIndex = new Map(retriedJobIndices.map((jobIndex, retryIndex) => [jobIndex, retryAttempts[retryIndex]]));

  return jobs.map((job, jobIndex) => {
    const attempts = [firstAttempts[jobIndex], retryAttemptByJobIndex.get(jobIndex)].filter((attempt) => attempt !== undefined);
    const missed = attempts[attempts.length - 1].missed;
    const written = job.paths.filter((path) => !missed.includes(path));
    return { written, missed, scoutRuns: attempts.map((attempt) => attempt.run) };
  });
}

/** The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over. */
export function awaitScout(factoryCommand: string, scoutId: string): Promise<ScoutRun> {
  return waitForEnding(factoryCommand, scoutId, Date.now() + SCOUT_TIME_LIMIT_MS);
}

/** Prepares every job, then runs its scouts at most MAX_CONCURRENT_SCOUTS at once; attempts in job order. */
async function runScoutRound(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<ScoutAttempt[]> {
  const requests: ScoutRequest[] = [];
  for (const job of jobs) requests.push(await pass.prepare(job.paths, job.deliveryDirectory));
  const jobIndices = jobs.map((_, jobIndex) => jobIndex);
  return mapWithConcurrency(jobIndices, MAX_CONCURRENT_SCOUTS, async (jobIndex) => {
    const { paths } = jobs[jobIndex];
    const run = await runScout(pass, paths, requests[jobIndex]);
    const missed = await pass.missedOf(paths, run);
    return { run, missed };
  });
}

async function runScout(pass: ScoutPass, paths: readonly string[], request: ScoutRequest): Promise<ScoutRun> {
  const scout = await callFactory(pass.factoryCommand, "scouts.start", startParamsOf(request, pass.repositoryDir));
  if ("failure" in scout) return failedRun(null, scout.failure, false);
  const deadlineMs = Date.now() + SCOUT_TIME_LIMIT_MS;
  await pass.started?.(scout.id, paths);
  if (hasEnded(scout)) return endedRun(scout);
  return waitForEnding(pass.factoryCommand, scout.id, deadlineMs);
}

function startParamsOf(request: ScoutRequest, repositoryDir: string): ScoutStartParams {
  const { concern: task, role: type = "scout", length = "brief", writes } = request;
  const params = type === "explainer" ? { repo: repositoryDir } : { repo: repositoryDir, length, writes };
  return { type, task, params };
}

/** Waits until the scout ended; gives up once `deadlineMs` (epoch) is over or a wait fails. */
async function waitForEnding(factoryCommand: string, scoutId: string, deadlineMs: number): Promise<ScoutRun> {
  const params: ScoutWaitParams = { id: scoutId, wait: true };
  while (Date.now() < deadlineMs) {
    const scout = await callFactory(factoryCommand, "scouts.get", params);
    if ("failure" in scout) {
      const isUnknownScout = scout.code === UNKNOWN_SCOUT_CODE;
      return failedRun(scoutId, scout.failure, !isUnknownScout);
    }
    if (hasEnded(scout)) return endedRun(scout);
  }
  return failedRun(scoutId, `scout ${scoutId} timed out`, true);
}

function hasEnded(scout: FactoryScout): boolean {
  return scout.interrupted || FINAL_SCOUT_STATES.includes(scout.state);
}

function endedRun(scout: FactoryScout): ScoutRun {
  const failure = failureOf(scout);
  return {
    scoutId: scout.id,
    failure,
    costDollars: scout.usage?.cost ?? null,
    report: failure === null ? scout.report : null,
    mayStillRun: false,
  };
}

function failureOf(scout: FactoryScout): string | null {
  if (scout.interrupted) return `scout ${scout.id} was interrupted`;
  if (scout.state !== "done") return `scout ${scout.id} ended in state ${scout.state}: ${scout.error ?? "no error given"}`;
  return null;
}

function failedRun(scoutId: string | null, failure: string, mayStillRun: boolean): ScoutRun {
  return { scoutId, failure, costDollars: null, report: null, mayStillRun };
}

/** The scout a factory call answers, or why it answered none. */
async function callFactory(
  factoryCommand: string,
  action: "scouts.start" | "scouts.get",
  params: ScoutStartParams | ScoutWaitParams,
): Promise<FactoryScout | FailedCall> {
  let output: CommandOutput;
  try {
    output = await runFactoryCommand(factoryCommand, action, params);
  } catch (error) {
    return { failure: `cannot start ${factoryCommand}: ${(error as Error).message}`, code: null };
  }
  const answer = parsedAnswer(output.stdout);
  if (answer?.error) return { failure: `factory answered ${answer.error.code}: ${answer.error.message}`, code: answer.error.code };
  if (output.exitCode !== 0) return { failure: `factory exited with ${output.exitCode}: ${output.stderr.trim()}`, code: null };
  return answer?.result?.scout ?? { failure: `factory printed no parsable answer: ${output.stdout.trim()}`, code: null };
}

async function runFactoryCommand(
  factoryCommand: string,
  action: string,
  params: ScoutStartParams | ScoutWaitParams,
): Promise<CommandOutput> {
  const factory = Bun.spawn([factoryCommand, action, "-", "--call"], {
    // env: the current process.env, so a PATH changed at run time is the one that finds the command
    env: process.env,
    stdin: new Blob([JSON.stringify(params)]),
    stdout: "pipe",
    stderr: "pipe",
  });
  const [exitCode, stdout, stderr] = await Promise.all([
    factory.exited,
    new Response(factory.stdout).text(),
    new Response(factory.stderr).text(),
  ]);
  return { exitCode, stdout, stderr };
}

function parsedAnswer(stdout: string): FactoryAnswer | null {
  try {
    return JSON.parse(stdout) as FactoryAnswer;
  } catch {
    return null;
  }
}

/** `transform` over `items` with at most `concurrency` calls open at once; results in item order. */
export async function mapWithConcurrency<Item, Result>(
  items: readonly Item[],
  concurrency: number,
  transform: (item: Item) => Promise<Result>,
): Promise<Result[]> {
  const results: Result[] = new Array(items.length);
  let nextIndex = 0;
  async function work(): Promise<void> {
    while (nextIndex < items.length) {
      const itemIndex = nextIndex++;
      results[itemIndex] = await transform(items[itemIndex]);
    }
  }
  const workerCount = Math.min(concurrency, items.length);
  await Promise.all(Array.from({ length: workerCount }, work));
  return results;
}
