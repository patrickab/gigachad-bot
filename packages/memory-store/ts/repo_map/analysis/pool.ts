/** Extracts many files, from the parse cache where possible and else on worker threads or the calling thread. */
import { availableParallelism } from "node:os";
import { RepoMapError } from "../types.ts";
import type { ExtractionCache } from "./cache.ts";
import { extract, FAILED_EXTRACTION, type Extraction } from "./extract.ts";
import type { LanguageUnit } from "./languages/unit.ts";

export const WORKERS_SETTING = "REPO_MAP_PARSE_WORKERS";
const EXTRACTION_MS_PER_FILE = 4;
const WORKER_COST_MS = 250;
const MIN_WORKER_COUNT = 2;
/** Restarts of workers that died holding no job before the calling thread takes over. */
const MAX_RESTARTS_WITHOUT_PROGRESS = 3;
export const MIN_FILES_FOR_WORKERS = Math.ceil((MIN_WORKER_COUNT ** 2 * WORKER_COST_MS) / EXTRACTION_MS_PER_FILE);
export const FILES_HELD_PER_WORKER = 4;
const WORKER_ENTRY = new URL("./worker.ts", import.meta.url);

export interface ExtractionRequest {
  path: string;
  content: string;
  unit: LanguageUnit;
}

type RequestMessage = { id: number; path: string; content: string };
type AnswerMessage =
  | { type: "ready" }
  | { type: "extracted"; id: number; extraction: Extraction }
  | { type: "failed"; id: number; code: RepoMapError["code"] | null; message: string };

interface Job {
  id: number;
  request: ExtractionRequest;
  cacheKey: string;
}

/** `isCacheable` is false for an extraction standing in for a failure. */
type Settle = (job: Job, extraction: Extraction, isCacheable: boolean) => void;

let hasReportedStartFailure = false;

/**
 * The extraction of each request by path.
 *
 * - `REPO_MAP_PARSE_WORKERS` caps the workers: unset = cores - 1, 0 = none; an invalid value throws "invalid_setting"
 * - A file whose extraction fails on a worker gets the outcome "failed"
 * - A grammar that cannot load rejects the call with "grammar_unavailable"
 */
export async function extractAll(
  requests: readonly ExtractionRequest[],
  cache: ExtractionCache,
  workerEntry: URL = WORKER_ENTRY,
): Promise<Map<string, Extraction>> {
  const workerLimit = workerLimitOf(process.env[WORKERS_SETTING], availableParallelism());
  const extractions = new Map<string, Extraction>();
  const missingJobs: Job[] = [];
  for (const request of requests) {
    const { key, extraction } = cache.get(request.content, request.unit);
    if (extraction === undefined) missingJobs.push({ id: missingJobs.length, request, cacheKey: key });
    else extractions.set(request.path, extraction);
  }

  const settle: Settle = ({ request, cacheKey }, extraction, isCacheable) => {
    extractions.set(request.path, isCacheable ? cache.put(cacheKey, extraction) : extraction);
  };
  const workerCount = workerCountFor(missingJobs.length, workerLimit);
  const jobsLeft = workerCount === 0 ? missingJobs : await extractOnWorkers(missingJobs, workerCount, workerEntry, settle);
  for (const job of jobsLeft) settle(job, await extract(job.request.content, job.request.unit), true);
  return extractions;
}

/** A worker entry's whole work: answers extraction requests one at a time, in the order they arrive. */
export function serveExtractions(extractFile: (path: string, content: string) => Promise<Extraction>): void {
  let previousAnswer = Promise.resolve();
  self.onmessage = (event: MessageEvent<RequestMessage>) => {
    previousAnswer = previousAnswer.then(() => answer(event.data, extractFile));
  };
  postAnswer({ type: "ready" });
}

async function answer({ id, path, content }: RequestMessage, extractFile: (path: string, content: string) => Promise<Extraction>): Promise<void> {
  try {
    postAnswer({ type: "extracted", id, extraction: await extractFile(path, content) });
  } catch (error) {
    const code = error instanceof RepoMapError ? error.code : null;
    postAnswer({ type: "failed", id, code, message: error instanceof Error ? error.message : String(error) });
  }
}

function postAnswer(message: AnswerMessage): void {
  postMessage(message);
}

export function workerLimitOf(value: string | undefined, coreCount: number): number {
  if (value === undefined || value === "") return Math.max(coreCount - 1, 0);
  if (!/^\d+$/.test(value)) {
    throw new RepoMapError("invalid_setting", `${WORKERS_SETTING} is ${JSON.stringify(value)}; expected a non-negative integer (0 = no parse workers)`);
  }
  return Number(value);
}

/** How many workers to start for `fileCount` files; 0 = none. */
export function workerCountFor(fileCount: number, workerLimit: number): number {
  // Least read time, taken as workers * WORKER_COST_MS + files * EXTRACTION_MS_PER_FILE / workers
  const fastestCount = Math.floor(Math.sqrt((fileCount * EXTRACTION_MS_PER_FILE) / WORKER_COST_MS));
  const justifiedCount = Math.min(workerLimit, fastestCount);
  return justifiedCount >= MIN_WORKER_COUNT ? justifiedCount : 0;
}

interface PoolWorker {
  worker: Worker;
  // A worker answers in the order sent, so the first job is the one in progress
  heldJobs: Job[];
  isReady: boolean;
  startFailure: string | null;
}

/** Returns the jobs left to the calling thread: none, unless no worker can run. */
function extractOnWorkers(jobs: readonly Job[], workerCount: number, workerEntry: URL, settle: Settle): Promise<Job[]> {
  return new Promise<Job[]>((resolve, reject) => {
    const waitingJobs = [...jobs];
    const poolWorkers = new Set<PoolWorker>();
    let unsettledCount = jobs.length;
    let restartsWithoutProgress = 0;
    let isFinished = false;

    const finish = (conclude: () => void): void => {
      if (isFinished) return;
      isFinished = true;
      for (const { worker } of poolWorkers) worker.terminate();
      conclude();
    };

    const settleJob = (poolWorker: PoolWorker, id: number, extraction: Extraction, isCacheable: boolean): void => {
      const heldIndex = poolWorker.heldJobs.findIndex((job) => job.id === id);
      if (heldIndex === -1) return;
      const [job] = poolWorker.heldJobs.splice(heldIndex, 1);
      settle(job!, extraction, isCacheable);
      restartsWithoutProgress = 0;
      unsettledCount -= 1;
    };

    const feed = (poolWorker: PoolWorker): void => {
      if (unsettledCount === 0) return finish(() => resolve([]));
      while (poolWorker.heldJobs.length < FILES_HELD_PER_WORKER && waitingJobs.length > 0) {
        const job = waitingJobs.shift()!;
        poolWorker.heldJobs.push(job);
        poolWorker.worker.postMessage({ id: job.id, path: job.request.path, content: job.request.content } satisfies RequestMessage);
      }
    };

    const onAnswer = (poolWorker: PoolWorker, message: AnswerMessage): void => {
      if (isFinished) return;
      if (message.type === "ready") {
        poolWorker.isReady = true;
      } else if (message.type === "extracted") {
        settleJob(poolWorker, message.id, message.extraction, true);
      } else if (message.code === "grammar_unavailable") {
        return finish(() => reject(new RepoMapError("grammar_unavailable", message.message)));
      } else {
        settleJob(poolWorker, message.id, FAILED_EXTRACTION, false);
      }
      feed(poolWorker);
    };

    const onClose = (poolWorker: PoolWorker): void => {
      poolWorkers.delete(poolWorker);
      if (isFinished) return;
      if (poolWorker.isReady) {
        const jobInProgress = poolWorker.heldJobs[0];
        if (jobInProgress !== undefined) settleJob(poolWorker, jobInProgress.id, FAILED_EXTRACTION, false);
        waitingJobs.unshift(...poolWorker.heldJobs);
        if (unsettledCount === 0) return finish(() => resolve([]));
        if (jobInProgress === undefined) restartsWithoutProgress += 1;
        if (restartsWithoutProgress <= MAX_RESTARTS_WITHOUT_PROGRESS) startWorker();
      }
      if (poolWorkers.size === 0) {
        reportStartFailure(poolWorker.startFailure ?? "every parse worker stopped");
        finish(() => resolve(waitingJobs));
      }
    };

    const startWorker = (): void => {
      if (typeof globalThis.Worker !== "function") return reportStartFailureAndFinish("this host has no Worker");
      let worker: Worker;
      try {
        worker = new Worker(workerEntry);
      } catch (error) {
        return reportStartFailureAndFinish(error instanceof Error ? error.message : String(error));
      }
      const poolWorker: PoolWorker = { worker, heldJobs: [], isReady: false, startFailure: null };
      poolWorkers.add(poolWorker);
      worker.addEventListener("message", (event: MessageEvent<AnswerMessage>) => onAnswer(poolWorker, event.data));
      worker.addEventListener("error", (event: ErrorEvent) => {
        event.preventDefault();
        if (!poolWorker.isReady) poolWorker.startFailure = event.message;
      });
      worker.addEventListener("close", () => onClose(poolWorker));
    };

    const reportStartFailureAndFinish = (reason: string): void => {
      if (poolWorkers.size > 0 || isFinished) return;
      reportStartFailure(reason);
      finish(() => resolve(waitingJobs));
    };

    for (let index = 0; index < workerCount; index += 1) startWorker();
  });
}

function reportStartFailure(reason: string): void {
  if (hasReportedStartFailure) return;
  hasReportedStartFailure = true;
  console.error(`repo-map: cannot start parse workers (${reason}); parsing on the calling thread`);
}
