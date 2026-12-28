/**
 * Runs scouts through the factory command: starts one per job, waits for it, checks what it missed and retries those
 * paths once.
 * A factory that takes no typed answers is asked for a JSON block instead.
 */
import type { AgentContract } from "agent-definitions/contracts";
import { jsonBlockRules } from "../../plugin-kit.ts";
import type { ScoutRun } from "./types.ts";

// A scout queued inside the factory would use up its time limit before it ran
export const MAX_CONCURRENT_SCOUTS = 4;
export const SCOUT_TIME_LIMIT_MS = 60 * 60 * 1000;

const FINAL_SCOUT_STATES = ["done", "failed", "cancelled"];
const UNKNOWN_SCOUT_CODE = "not_found";

type ReportLength = "brief" | "normal" | "full";

/**
 * What one scout is asked for. `task` says nothing of the form of a typed answer, `answer` is that answer's contract,
 * default none; `length` is that of its report, default "brief".
 */
export type ScoutRequest = { task: string; answer?: AgentContract<unknown> } & (
  | { role?: "scout"; writes?: string[]; length?: ReportLength }
  | { role: "explainer" }
);

/** What a pass supplies to run its scouts. */
export interface ScoutPass {
  repositoryDir: string;
  factoryCommand: string;
  /** Writes what the scout reads for `paths` into `deliveryDirectory`. */
  prepare(paths: readonly string[], deliveryDirectory: string): Promise<ScoutRequest>;
  /** Called once the scout for `paths` started, before the wait for it. */
  started?(scoutId: string, paths: readonly string[]): Promise<void>;
  /** Those of `paths` not written, in the given order. Called once per run, also for a failed one. */
  missedOf(paths: readonly string[], run: ScoutRun): Promise<string[]>;
}

export interface ScoutJob {
  /** Files or directories. */
  paths: string[];
  /** Absolute; a retry delivers into `<deliveryDirectory>-retry`. */
  deliveryDirectory: string;
}

export interface JobOutcome {
  written: string[];
  missed: string[];
  /** The first run, then the retry if one was made. */
  scoutRuns: ScoutRun[];
}

interface ScoutAttempt {
  run: ScoutRun;
  missed: string[];
}

interface FailedCall {
  failure: string;
  /** The factory's error code, null when it answered none. */
  code: string | null;
}

interface FactoryScout {
  id: string;
  state: string;
  error: string | null;
  interrupted: boolean;
  usage: { cost?: number } | null;
  report: string | null;
  /** Absent from an older factory. */
  answer?: unknown;
}

interface FactoryAnswer {
  result?: { scout?: FactoryScout };
  error?: { code: string; message: string };
}

/** The parts of the factory's listing of `scouts.start` this module reads. */
interface StartListing {
  params: { properties: { answer?: unknown } };
}

interface ScoutStartParams {
  type: NonNullable<ScoutRequest["role"]>;
  task: string;
  /** The name of a contract. */
  answer?: string;
  /** The params of the type. */
  params: {
    repo: string;
    length?: ReportLength;
    writes?: string[];
  };
}

interface ScoutWaitParams {
  id: string;
  wait: true;
}

interface CommandOutput {
  exitCode: number;
  stdout: string;
  stderr: string;
}

/**
 * One scout per job; a job with missed paths whose scout has ended gets one retry for those paths. A failed scout does
 * not stop the others. Outcomes in job order.
 */
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]> {
  let listing: Promise<boolean> | undefined;
  const takesTypedAnswers = (): Promise<boolean> => (listing ??= listsTypedAnswers(pass.factoryCommand));
  const firstAttempts = await runScoutRound(pass, jobs, takesTypedAnswers);

  // The factory cannot cancel a scout, and two scouts must not write the same paths
  const needsRetry = (attempt: ScoutAttempt) => attempt.missed.length > 0 && !attempt.run.mayStillRun;
  const retriedJobIndices = jobs.flatMap((_, jobIndex) => (needsRetry(firstAttempts[jobIndex]) ? [jobIndex] : []));
  const retryJobs = retriedJobIndices.map((jobIndex) => ({
    paths: firstAttempts[jobIndex].missed,
    deliveryDirectory: `${jobs[jobIndex].deliveryDirectory}-retry`,
  }));
  const retryAttempts = await runScoutRound(pass, retryJobs, takesTypedAnswers);
  const retryAttemptByJobIndex = new Map(retriedJobIndices.map((jobIndex, retryIndex) => [jobIndex, retryAttempts[retryIndex]]));

  return jobs.map((job, jobIndex) => {
    const attempts = [firstAttempts[jobIndex], retryAttemptByJobIndex.get(jobIndex)].filter((attempt) => attempt !== undefined);
    const missed = attempts[attempts.length - 1].missed;
    const written = job.paths.filter((path) => !missed.includes(path));
    return { written, missed, scoutRuns: attempts.map((attempt) => attempt.run) };
  });
}

/** Waits for a scout started earlier, at most SCOUT_TIME_LIMIT_MS from now. */
export function awaitScout(factoryCommand: string, scoutId: string): Promise<ScoutRun> {
  return waitForEnding(factoryCommand, scoutId, Date.now() + SCOUT_TIME_LIMIT_MS);
}

async function runScoutRound(
  pass: ScoutPass,
  jobs: readonly ScoutJob[],
  takesTypedAnswers: () => Promise<boolean>,
): Promise<ScoutAttempt[]> {
  // All prepared before the first start, so a `prepare` error fails before any scout runs
  const requests: ScoutRequest[] = [];
  for (const job of jobs) {
    const request = await pass.prepare(job.paths, job.deliveryDirectory);
    const { answer } = request;
    const needsJsonBlock = answer !== undefined && !(await takesTypedAnswers());
    requests.push(needsJsonBlock ? askingForJsonBlock(request, answer) : request);
  }
  const jobIndices = jobs.map((_, jobIndex) => jobIndex);
  return mapWithConcurrency(jobIndices, MAX_CONCURRENT_SCOUTS, async (jobIndex) => {
    const { paths } = jobs[jobIndex];
    const run = await runScout(pass, paths, requests[jobIndex]);
    const missed = await pass.missedOf(paths, run);
    return { run, missed };
  });
}

function askingForJsonBlock(request: ScoutRequest, contract: AgentContract<unknown>): ScoutRequest {
  const asked = { ...request, answer: undefined, task: [request.task, ...jsonBlockRules(contract)].join("\n") };
  return asked.role === "explainer" ? asked : { ...asked, length: "full" };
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
  const { task } = request;
  const answer = request.answer?.name;
  if (request.role === "explainer") return { type: "explainer", task, answer, params: { repo: repositoryDir } };
  const { length = "brief", writes } = request;
  return { type: "scout", task, answer, params: { repo: repositoryDir, length, writes } };
}

/** Gives up once `deadlineMs` (epoch) is over or a wait fails. */
async function waitForEnding(factoryCommand: string, scoutId: string, deadlineMs: number): Promise<ScoutRun> {
  const params: ScoutWaitParams = { id: scoutId, wait: true };
  // One `scouts.get` returns after at most 15 minutes, also for a scout that still runs
  while (Date.now() < deadlineMs) {
    const scout = await callFactory(factoryCommand, "scouts.get", params);
    if ("failure" in scout) {
      // A scout the factory no longer knows runs no more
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
    answer: failure === null ? (scout.answer ?? null) : null,
    mayStillRun: false,
  };
}

function failureOf(scout: FactoryScout): string | null {
  if (scout.interrupted) return `scout ${scout.id} was interrupted`;
  if (scout.state !== "done") return `scout ${scout.id} ended in state ${scout.state}: ${scout.error ?? "no error given"}`;
  return null;
}

function failedRun(scoutId: string | null, failure: string, mayStillRun: boolean): ScoutRun {
  return { scoutId, failure, costDollars: null, report: null, answer: null, mayStillRun };
}

/** Whether `scouts.start` takes the name of an answer's contract; any other outcome of the listing counts as an older factory. */
async function listsTypedAnswers(factoryCommand: string): Promise<boolean> {
  try {
    const { exitCode, stdout } = await runFactoryCommand(factoryCommand, ["actions", "scouts.start", "--json"], "");
    const { params } = JSON.parse(stdout) as StartListing;
    return exitCode === 0 && params.properties.answer !== undefined;
  } catch {
    return false;
  }
}

async function callFactory(
  factoryCommand: string,
  action: "scouts.start" | "scouts.get",
  params: ScoutStartParams | ScoutWaitParams,
): Promise<FactoryScout | FailedCall> {
  let output: CommandOutput;
  try {
    output = await runFactoryCommand(factoryCommand, [action, "-", "--call"], JSON.stringify(params));
  } catch (error) {
    return { failure: `cannot start ${factoryCommand}: ${(error as Error).message}`, code: null };
  }
  const answer = parsedAnswer(output.stdout);
  if (answer?.error) return { failure: `factory answered ${answer.error.code}: ${answer.error.message}`, code: answer.error.code };
  if (output.exitCode !== 0) return { failure: `factory exited with ${output.exitCode}: ${output.stderr.trim()}`, code: null };
  return answer?.result?.scout ?? { failure: `factory printed no parsable answer: ${output.stdout.trim()}`, code: null };
}

async function runFactoryCommand(factoryCommand: string, args: readonly string[], input: string): Promise<CommandOutput> {
  const factory = Bun.spawn([factoryCommand, ...args], {
    // env: the current process.env, so a PATH changed at run time is the one that finds the command
    env: process.env,
    stdin: new Blob([input]),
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

/** Results in item order. */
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
