/**
 * The scout engine: starts scouts through the factory command, reads each answer into a ScoutRun, checks every job
 * through its pass and gives every job with missed paths exactly one retry for those paths.
 *
 * - Consumes `<factoryCommand> scouts.start - --call` (child process, params as JSON on stdin, one JSON line answered
 *   on stdout) and a ScoutPass, whose `prepare` writes the delivery and whose `missedOf` checks through repo-map
 * - Provides `runScoutJobs`, used by the notes pass (./fan-out.ts) and the overviews pass
 * - Invariants:
 *   - At most MAX_CONCURRENT_SCOUTS factory calls are open at once: the factory's 15-minute wait runs from the call,
 *     so a call queued inside the factory could time out before its scout ran
 *   - A failed scout run never aborts the others; its job is checked like any other
 *   - Retries start only after every first run returned and was checked; a retry delivers into
 *     `<deliveryDirectory>-retry`; nothing written is ever undone
 *   - Every request of a round is prepared before its first scout starts, so a `prepare` error fails before any scout runs
 *   - `writes` is in the scouts.start params exactly when the request carries it
 */
import type { ScoutRun } from "./types.ts";

export const MAX_CONCURRENT_SCOUTS = 4;

/** What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. */
export interface ScoutRequest {
  concern: string;
  writes?: string[];
}

/** What a pass supplies to run its scouts. */
export interface ScoutPass {
  repositoryDir: string;
  factoryCommand: string;
  /** Writes what the scout reads for `paths` into `deliveryDirectory` and answers its request. */
  prepare(paths: readonly string[], deliveryDirectory: string): Promise<ScoutRequest>;
  /** Those of `paths` not written, in the given order; read through repo-map. */
  missedOf(paths: readonly string[]): Promise<string[]>;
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

/** The parts of the factory's `--call` answer this module reads. */
interface FactoryAnswer {
  result?: {
    scout?: { id: string; state: string; error: string | null; interrupted: boolean; usage: { cost?: number } | null };
    timedOut: boolean;
  };
  error?: { code: string; message: string };
}

/** The params of `scouts.start`, sent as JSON on stdin. */
interface ScoutStartParams {
  concern: string;
  repo: string;
  wait: true;
  length: "brief";
  writes?: string[];
}

interface CommandOutput {
  exitCode: number;
  stdout: string;
  stderr: string;
}

/** One scout per job, checked; then one retry per job with missed paths, for those paths only, checked again. Outcomes in job order. */
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]> {
  const firstAttempts = await runScoutRound(pass, jobs);

  const retriedJobIndices = jobs.flatMap((_, jobIndex) => (firstAttempts[jobIndex].missed.length > 0 ? [jobIndex] : []));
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

/** Prepares every job, then runs its scouts at most MAX_CONCURRENT_SCOUTS at once; attempts in job order. */
async function runScoutRound(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<ScoutAttempt[]> {
  const requests: ScoutRequest[] = [];
  for (const job of jobs) requests.push(await pass.prepare(job.paths, job.deliveryDirectory));
  const jobIndices = jobs.map((_, jobIndex) => jobIndex);
  return mapWithConcurrency(jobIndices, MAX_CONCURRENT_SCOUTS, async (jobIndex) => {
    const run = await runScout(pass, requests[jobIndex]);
    const missed = await pass.missedOf(jobs[jobIndex].paths);
    return { run, missed };
  });
}

async function runScout(pass: ScoutPass, request: ScoutRequest): Promise<ScoutRun> {
  const params: ScoutStartParams = { concern: request.concern, repo: pass.repositoryDir, wait: true, length: "brief" };
  if (request.writes !== undefined) params.writes = request.writes;
  try {
    return scoutRunOf(await runFactoryCall(pass.factoryCommand, params));
  } catch (error) {
    return { scoutId: null, failure: `cannot start ${pass.factoryCommand}: ${(error as Error).message}`, costDollars: null };
  }
}

async function runFactoryCall(factoryCommand: string, params: ScoutStartParams): Promise<CommandOutput> {
  const factory = Bun.spawn([factoryCommand, "scouts.start", "-", "--call"], {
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

/** The run a factory call's output describes; failure null only for a scout answered in state done. */
function scoutRunOf(output: CommandOutput): ScoutRun {
  const answer = parsedAnswer(output.stdout);
  const scout = answer?.result?.scout;
  const scoutId = scout?.id ?? null;
  const cost = scout?.usage?.cost;
  const costDollars = typeof cost === "number" ? cost : null;
  return { scoutId, failure: failureOf(output, answer), costDollars };
}

function failureOf(output: CommandOutput, answer: FactoryAnswer | null): string | null {
  if (answer?.error) return `factory answered ${answer.error.code}: ${answer.error.message}`;
  if (output.exitCode !== 0) return `factory exited with ${output.exitCode}: ${output.stderr.trim()}`;
  const scout = answer?.result?.scout;
  if (!answer?.result || !scout) return `factory printed no parsable answer: ${output.stdout.trim()}`;
  if (answer.result.timedOut) return `scout ${scout.id} timed out`;
  if (scout.interrupted) return `scout ${scout.id} was interrupted`;
  if (scout.state !== "done") return `scout ${scout.id} ended in state ${scout.state}: ${scout.error ?? "no error given"}`;
  return null;
}

function parsedAnswer(stdout: string): FactoryAnswer | null {
  try {
    return JSON.parse(stdout) as FactoryAnswer;
  } catch {
    return null;
  }
}

/** `transform` over `items` with at most `concurrency` calls open at once; results in item order. */
async function mapWithConcurrency<Item, Result>(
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
