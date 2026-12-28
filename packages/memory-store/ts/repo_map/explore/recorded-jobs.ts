/**
 * Runs exploring scouts whose jobs survive an abort: a later run of the same exploration collects what an aborted one
 * left open. A refused report is the scout's failure; an error while storing ends the run and leaves the scout open.
 */
import { awaitScout, mapWithConcurrency, MAX_CONCURRENT_SCOUTS, runScoutJobs, type ScoutJob, type ScoutPass } from "../scouting/scout-rounds.ts";
import type { ScoutRun } from "../scouting/types.ts";
import { isScoutRecorded, readScoutLog, recordStartedScout, settleScout } from "./records.ts";
import type { AcceptedReport, ExplorationJob, RecordedOutcome, RecordedPass, ReportVerdict } from "./types.ts";

/** The one path of a workflow-list job. */
export const WORKFLOW_LIST_LABEL = "workflow list";

/** What one scout's ended or given up run left of its paths. */
interface JudgedRun {
  paths: readonly string[];
  /** Path -> reason. */
  missed: ReadonlyMap<string, string>;
  scoutRun: ScoutRun;
}

/** The names under which outcomes list what a job works on. */
export function pathsOfJob(job: ExplorationJob): string[] {
  switch (job.kind) {
    case "workflow-list":
      return [WORKFLOW_LIST_LABEL];
    case "workflow":
      return [job.workflow.name];
    case "decoupling":
      return job.folders;
    case "explain":
    case "judge":
      return job.findingIds;
  }
}

/** One recorded scout per job, then one retry for the paths it missed. */
export async function runRecordedJobs(pass: RecordedPass, jobs: readonly ScoutJob[]): Promise<RecordedOutcome> {
  const { repositoryDir, factoryCommand, store, exploration } = pass;
  const judgedRuns: JudgedRun[] = [];
  const scoutPass: ScoutPass = {
    repositoryDir,
    factoryCommand,
    prepare: (paths, deliveryDirectory) => pass.prepare(paths, deliveryDirectory, missedAfter(judgedRuns, paths)),
    started: async (scoutId, paths) => {
      // The factory can answer a start with a scout it already runs on the same task
      if (await isScoutRecorded(store, scoutId)) return;
      await recordStartedScout(store, { scoutId, exploration, job: pass.jobOf(paths) });
    },
    missedOf: async (paths, scoutRun) => {
      const judgedRun = await judgeRun(pass, pass.jobOf(paths), paths, scoutRun);
      judgedRuns.push(judgedRun);
      return paths.filter((path) => judgedRun.missed.has(path));
    },
  };
  const jobOutcomes = await runScoutJobs(scoutPass, jobs);
  const scoutRuns = jobOutcomes.flatMap((outcome) => outcome.scoutRuns);
  return outcomeOf(jobs.flatMap(({ paths }) => paths), judgedRuns, scoutRuns);
}

/** Waits for the scouts of `kinds` an aborted run of this exploration left open and settles them; starts none. */
export async function collectOpenJobs(pass: RecordedPass, kinds: readonly ExplorationJob["kind"][]): Promise<RecordedOutcome> {
  const { open } = await readScoutLog(pass.store, pass.exploration);
  const openOfKinds = open.filter(({ job }) => kinds.includes(job.kind));
  const judgedRuns = await mapWithConcurrency(openOfKinds, MAX_CONCURRENT_SCOUTS, async ({ scoutId, job }) => {
    const scoutRun = await awaitScout(pass.factoryCommand, scoutId);
    return judgeRun(pass, job, pathsOfJob(job), scoutRun);
  });
  const paths = new Set(judgedRuns.flatMap((judgedRun) => judgedRun.paths));
  return outcomeOf([...paths], judgedRuns, judgedRuns.map(({ scoutRun }) => scoutRun));
}

/** Refuses a report that `read` throws on, with its message; else `accept` stores what was read. */
export async function acceptIfReadable<Content>(
  read: () => Content,
  accept: (content: Content) => Promise<AcceptedReport>,
): Promise<ReportVerdict> {
  let content: Content;
  try {
    content = read();
  } catch (error) {
    return { kind: "refused", reason: (error as Error).message };
  }
  return accept(content);
}

/** Has the pass accept the scout's report and settles the scout, unless it may still run. */
async function judgeRun(pass: RecordedPass, job: ExplorationJob, paths: readonly string[], scoutRun: ScoutRun): Promise<JudgedRun> {
  const allMissed = (reason: string): JudgedRun => ({ paths, missed: new Map(paths.map((path) => [path, reason])), scoutRun });
  if (scoutRun.mayStillRun) return allMissed(scoutRun.failure ?? "its scout may still run");

  // Stored before the scout is settled: an abort in between repeats the acceptance and loses nothing
  const verdict = await verdictOn(pass, job, scoutRun);
  const { scoutId } = scoutRun;
  if (scoutId !== null && (await isOpenHere(pass, scoutId))) {
    const settlement =
      verdict.kind === "accepted" ? { failure: null, workflows: verdict.workflows } : { failure: verdict.reason, workflows: [] };
    await settleScout(pass.store, { scoutId, ...settlement });
  }
  return verdict.kind === "accepted" ? { paths, missed: verdict.missed, scoutRun } : allMissed(verdict.reason);
}

async function verdictOn(pass: RecordedPass, job: ExplorationJob, { scoutId, failure, report, answer }: ScoutRun): Promise<ReportVerdict> {
  if (failure !== null) return { kind: "refused", reason: failure };
  if (scoutId === null || report === null) return { kind: "refused", reason: "its scout gave no report" };
  return pass.accept(job, { report, answer }, scoutId);
}

// Another exploration's scout stays open there, also when the factory joined a start of this one to it
async function isOpenHere({ store, exploration }: RecordedPass, scoutId: string): Promise<boolean> {
  const { open } = await readScoutLog(store, exploration);
  return open.some((started) => started.scoutId === scoutId);
}

/** Those of `paths` that runs missed and none did, each with its last reason. */
function missedAfter(judgedRuns: readonly JudgedRun[], paths: readonly string[]): Map<string, string> {
  const done = new Set(judgedRuns.flatMap((run) => run.paths.filter((path) => !run.missed.has(path))));
  const lastReasons = new Map(judgedRuns.flatMap(({ missed }) => [...missed]));
  const missedPaths = paths.filter((path) => lastReasons.has(path) && !done.has(path));
  return new Map(missedPaths.map((path) => [path, lastReasons.get(path)!]));
}

function outcomeOf(paths: readonly string[], judgedRuns: readonly JudgedRun[], scoutRuns: ScoutRun[]): RecordedOutcome {
  const missed = missedAfter(judgedRuns, paths);
  const pathsOfRunning = new Set(judgedRuns.flatMap((run) => (run.scoutRun.mayStillRun ? run.paths : [])));
  return {
    done: paths.filter((path) => !missed.has(path)),
    missed,
    stillRunning: [...missed.keys()].filter((path) => pathsOfRunning.has(path)),
    scoutRuns,
  };
}
