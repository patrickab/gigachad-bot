/**
 * The queue of one repository's explainer (contract finding-explainer): which findings the next run gets, when it starts,
 * and what becomes of its answer. One run at a time, on one log of findings.
 * - Decides apart from processes: the agent and the clock are handed in (`ExplainerQueue`); `explainers.ts` owns the job
 *   that runs it, whose lock makes it the only one of its repository
 * - What waits and whether a clean-up is requested is read from the logs (`memory-store/exploration`) before every step.
 *   The record `queue.json` holds only what they cannot say: the run in progress, batching with its cooldown, and the
 *   findings a clean-up run left unchecked
 * - A run is recorded before its agent starts, so a queue that finds one in its record takes that agent's answer. One cut
 *   off before the agent's id was stored sends the same brief again, which joins the agent while it is at work
 * - Everything between an answer and the cleared record may be repeated: a report applied twice under one name changes
 *   nothing, and a failure is recorded once per run
 * - A report the log refuses for good (`invalid`, `not_found`) counts as a failed run, so its record is cleared
 * - Waiting findings go before a clean-up run, which would only note them as checked: with a clean-up requested they do
 *   not wait for the end of a cooldown
 * - A log of an exploration that does not read is left out of a clean-up, which could never end otherwise
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { MemoryStoreError } from "memory-store";
import {
  applyExplainerReport, explainerBrief, finishCleanUp, leftToCleanUp, listExplorations, MAX_CLEANED_TOGETHER, MAX_EXPLAINED_TOGETHER, readExplainerAnswer,
  readFindings, readReportedFindings, recordExplainFailure, REPORTED_EXPLORATION, requestedCleanUp, waitingForExplanation,
  type AgentAnswer, type ExplainerReport, type ExplainerRun, type Finding,
} from "memory-store/exploration";
import { errorText, ifMissing, writeAtomic } from "../base/util.ts";

export const COOLDOWN_MS = 3 * 60_000;
/** How often a cooldown looks for new findings and a requested clean-up. */
const COOLDOWN_LOOK_MS = 5_000;
/** After as many runs without an outcome a clean-up skips a finding. */
const MAX_CLEAN_UP_MISSES = 2;

export interface RunInProgress {
  run: ExplainerRun;
  /** The id of its agent, null until that started. */
  agent: string | null;
  startedAt: string;
}

export interface QueueRecord {
  current: RunInProgress | null;
  isBatching: boolean;
  /** Set only while batching. */
  coolingDownUntil: string | null;
  /** How many runs of the requested clean-up left a finding unchecked, by `missKey`. */
  cleanUpMisses: Record<string, number>;
}

/** The agent of the runs, at the repository's checkout. */
export interface ExplainerAgent {
  headCommit(): Promise<string>;
  /** Starts it on `brief` and answers its id, by which a later process finds it. */
  start(brief: string): Promise<string>;
  /** What it left once it ended; rejects saying why there is nothing. */
  answer(id: string): Promise<AgentAnswer>;
}

export interface Clock {
  now(): number;
  sleep(milliseconds: number): Promise<void>;
}

export interface ExplainerQueue {
  /** The memory_store's name of the repository. */
  repository: string;
  /** Where its record lies. */
  dir: string;
  agent: ExplainerAgent;
  clock: Clock;
}

/** Findings of one log for one run. */
type LogFindings = { exploration: string; ids: string[] };

/** A requested clean-up; `logs`: those with findings it has not checked yet, the reported ones first. */
export interface CleanUpWork {
  since: string;
  logs: LogFindings[];
}

type QueueStep = { kind: "run"; run: Omit<ExplainerRun, "commit"> } | { kind: "finish-clean-up" } | { kind: "wait"; milliseconds: number } | { kind: "end" };

const IDLE_QUEUE: QueueRecord = { current: null, isBatching: false, coolingDownUntil: null, cleanUpMisses: {} };

const recordPath = (dir: string): string => join(dir, "queue.json");
const reportedLog = (repository: string): string => `${repository}/explorations/${REPORTED_EXPLORATION}`;
const missKey = (exploration: string, id: string): string => `${exploration}#${id}`;

/** The record in `dir`; an idle queue's when none was written yet. */
export async function readQueueRecord(dir: string): Promise<QueueRecord> {
  const stored = await ifMissing(readFile(recordPath(dir), "utf8"), null);
  return stored === null ? IDLE_QUEUE : (JSON.parse(stored) as QueueRecord);
}

export async function writeQueueRecord(dir: string, record: QueueRecord): Promise<void> {
  await writeAtomic(recordPath(dir), JSON.stringify(record));
}

/** What the clean-up requested for `repository` has not checked yet, without the findings it skips; null when none is requested. */
export async function readCleanUpWork(repository: string, cleanUpMisses: QueueRecord["cleanUpMisses"]): Promise<CleanUpWork | null> {
  const since = await requestedCleanUp(repository);
  if (since === null) return null;
  const reported = reportedLog(repository);
  const explorations = await listExplorations(repository);
  const reportedFirst = explorations.toSorted((left, right) => Number(right === reported) - Number(left === reported));
  const logs: LogFindings[] = [];
  for (const exploration of reportedFirst) {
    const left = leftToCleanUp(await readableFindings(exploration), since);
    const ids = left.map(({ id }) => id).filter((id) => (cleanUpMisses[missKey(exploration, id)] ?? 0) < MAX_CLEAN_UP_MISSES);
    if (ids.length > 0) logs.push({ exploration, ids });
  }
  return { since, logs };
}

/** The findings of `exploration`; none, with a line in the log, when it does not read. */
async function readableFindings(exploration: string): Promise<Finding[]> {
  try {
    return await readFindings(exploration);
  } catch (error) {
    console.error(`explainer: the findings of ${exploration} are left out of the clean-up: ${errorText(error)}`);
    return [];
  }
}

/** Runs the queue until nothing waits, no clean-up is requested and no cooldown is left. */
export async function runExplainerQueue(queue: ExplainerQueue): Promise<void> {
  const { repository, dir, clock } = queue;
  for (;;) {
    const stored = await readQueueRecord(dir);
    if (stored.current !== null) {
      await carryOutRun(queue, stored, stored.current);
      continue;
    }

    const waiting = waitingForExplanation(await readReportedFindings(repository));
    const cleanUp = await readCleanUpWork(repository, stored.cleanUpMisses);
    const record = withoutPassedCooldown(stored, waiting.length, clock.now());
    const step = nextStep(record, { exploration: reportedLog(repository), ids: waiting.map(({ id }) => id) }, cleanUp, clock.now());
    if (step.kind === "end") {
      await writeQueueRecord(dir, IDLE_QUEUE);
      return;
    }
    if (step.kind === "wait") {
      await clock.sleep(step.milliseconds);
    } else if (step.kind === "finish-clean-up") {
      await writeQueueRecord(dir, { ...record, cleanUpMisses: {} });
      await finishCleanUp(repository);
    } else {
      await beginRun(queue, record, step.run);
    }
  }
}

/** `record` once its cooldown passed: batching goes on only with findings that arrived in it. */
function withoutPassedCooldown(record: QueueRecord, waitingCount: number, now: number): QueueRecord {
  const { coolingDownUntil } = record;
  if (coolingDownUntil === null || now < Date.parse(coolingDownUntil)) return record;
  return { ...record, coolingDownUntil: null, isBatching: waitingCount > 0 };
}

/** What the queue does next, no run being in progress. `waiting`: the findings waiting for an explanation, the first ones first. */
function nextStep({ isBatching, coolingDownUntil }: QueueRecord, waiting: LogFindings, cleanUp: CleanUpWork | null, now: number): QueueStep {
  const waitingCount = waiting.ids.length;
  const isHeldBack = coolingDownUntil !== null && waitingCount < MAX_EXPLAINED_TOGETHER && cleanUp === null;
  if (waitingCount > 0 && !isHeldBack) {
    const runSize = isBatching ? MAX_EXPLAINED_TOGETHER : 1;
    return { kind: "run", run: { ...waiting, kind: "explain", ids: waiting.ids.slice(0, runSize) } };
  }
  if (cleanUp !== null) {
    const [log] = cleanUp.logs;
    if (log === undefined) return { kind: "finish-clean-up" };
    return { kind: "run", run: { ...log, kind: "clean-up", ids: log.ids.slice(0, MAX_CLEANED_TOGETHER) } };
  }
  if (coolingDownUntil === null) return { kind: "end" };
  return { kind: "wait", milliseconds: Math.min(COOLDOWN_LOOK_MS, Date.parse(coolingDownUntil) - now) };
}

/** Records `run` as the one in progress; the queue's next step carries it out. */
async function beginRun({ dir, agent }: ExplainerQueue, record: QueueRecord, run: Omit<ExplainerRun, "commit">): Promise<void> {
  // A checkout without a commit refuses the agent's start, whose error then says so on each finding.
  const commit = await agent.headCommit().catch(() => "");
  // The machine's clock, as the log stamps failures with it.
  const startedAt = new Date().toISOString();
  const coolingDownUntil = run.kind === "explain" ? null : record.coolingDownUntil;
  await writeQueueRecord(dir, { ...record, coolingDownUntil, current: { run: { ...run, commit }, agent: null, startedAt } });
}

/** Gets the answer to the run in progress, its agent started unless it was before, applies it and clears the run. */
async function carryOutRun(queue: ExplainerQueue, record: QueueRecord, current: RunInProgress): Promise<void> {
  const { repository, dir, clock } = queue;
  const { run } = current;
  const outcome = await runOutcome(queue, record, current);
  // The name a repeated run finds again: a clean-up's report is recognised by it.
  const by = outcome.agent === null ? "explainer" : `scout:${outcome.agent}`;
  const missed = "report" in outcome ? await applyReport(run, outcome.report, by) : allMissed(run, outcome.failure);
  if (run.kind === "explain") await recordFailures(current, missed, by);

  const waitingCount = waitingForExplanation(await readReportedFindings(repository)).length;
  const isBatching = record.isBatching || waitingCount >= 2;
  const isBatchingDone = run.kind === "explain" && isBatching && waitingCount === 0;
  await writeQueueRecord(dir, {
    current: null,
    isBatching,
    coolingDownUntil: isBatchingDone ? new Date(clock.now() + COOLDOWN_MS).toISOString() : record.coolingDownUntil,
    cleanUpMisses: run.kind === "clean-up" ? await countCleanUpMisses(repository, run, record.cleanUpMisses) : record.cleanUpMisses,
  });
}

/** The findings the report missed; all of the run's when the log refuses it for good, which else every wake would meet again. */
async function applyReport(run: ExplainerRun, report: ExplainerReport, by: string): Promise<{ id: string; reason: string }[]> {
  try {
    return (await applyExplainerReport(run, report, by)).missed;
  } catch (error) {
    if (!isLastingRefusal(error)) throw error;
    return allMissed(run, errorText(error));
  }
}

function allMissed({ ids }: ExplainerRun, reason: string): { id: string; reason: string }[] {
  return ids.map((id) => ({ id, reason }));
}

/** Whether the log would refuse the same write again. */
function isLastingRefusal(error: unknown): boolean {
  return error instanceof MemoryStoreError && (error.code === "invalid" || error.code === "not_found");
}

/** The report of the run's agent, or why there is no usable one. */
async function runOutcome(
  { dir, agent }: ExplainerQueue,
  record: QueueRecord,
  current: RunInProgress,
): Promise<{ agent: string | null } & ({ report: ExplainerReport } | { failure: string })> {
  let id = current.agent;
  try {
    if (id === null) {
      id = await agent.start(await explainerBrief(current.run));
      await writeQueueRecord(dir, { ...record, current: { ...current, agent: id } });
    }
    return { agent: id, report: readExplainerAnswer(await agent.answer(id)) };
  } catch (error) {
    return { agent: id, failure: errorText(error) };
  }
}

/** Records each finding the run missed on it, except where the same run did so before its process died. */
async function recordFailures({ run, startedAt }: RunInProgress, missed: { id: string; reason: string }[], by: string): Promise<void> {
  if (missed.length === 0) return;
  const findings = await readFindings(run.exploration).catch((error: unknown) => {
    if (!isLastingRefusal(error)) throw error;
    console.error(`explainer: no failure is recorded on ${run.exploration}: ${errorText(error)}`);
    return null;
  });
  if (findings === null) return;
  const isRecorded = ({ explain_failures }: Finding): boolean => explain_failures.some(({ date }) => Date.parse(date) > Date.parse(startedAt));
  const recordedIds = new Set(findings.filter(isRecorded).map(({ id }) => id));
  for (const { id, reason } of missed) {
    if (!recordedIds.has(id)) await recordExplainFailure({ ...run, ids: [id] }, reason, by);
  }
}

/** `misses` with one more for each finding of the clean-up's `run` that is still unchecked. */
async function countCleanUpMisses(repository: string, run: ExplainerRun, misses: QueueRecord["cleanUpMisses"]): Promise<QueueRecord["cleanUpMisses"]> {
  const cleanUp = await readCleanUpWork(repository, misses);
  const leftIds = cleanUp?.logs.find(({ exploration }) => exploration === run.exploration)?.ids ?? [];
  const missedKeys = run.ids.filter((id) => leftIds.includes(id)).map((id) => missKey(run.exploration, id));
  return { ...misses, ...Object.fromEntries(missedKeys.map((key) => [key, (misses[key] ?? 0) + 1])) };
}
