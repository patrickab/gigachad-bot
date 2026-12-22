/**
 * Extraction of a read's files on worker threads (contract parallel-parse): the files the parse cache lacks are
 * extracted on up to `REPO_MAP_PARSE_WORKERS` Bun workers, else on the calling thread. Works with ./cache.ts (lookups
 * and checkpoints, always on the calling thread), ./extract.ts (the calling thread's extraction) and ./worker.ts (the
 * worker entry, which serves requests through `serveExtractions` below, so both ends of the protocol live here).
 *
 * - Setting: `REPO_MAP_PARSE_WORKERS`, read at every call; unset or empty = available cores - 1; 0 = no worker, every
 *   file extracted on the calling thread in input order; anything but a non-negative integer = RepoMapError
 *   "invalid_setting"
 * - Worker count rule, over counts only: n files to extract cost about n x `EXTRACTION_MS_PER_FILE` spread over w
 *   workers, and every worker adds about `WORKER_COST_MS` to the read however few files it gets, so the read takes
 *   about w x `WORKER_COST_MS` + n x `EXTRACTION_MS_PER_FILE` / w, least at w = sqrt(n x 4 / 250) = sqrt(n / 62.5);
 *   rounded down, at most the setting (whose default, cores - 1, brings in the host's cores). Fewer than two workers
 *   start none, as one worker leaves the calling thread waiting for the same work: below `MIN_FILES_FOR_WORKERS`
 *   (250) files a call stays on the calling thread. Examples: 1,000 files 4 workers, 5,000 files 8, 25,000 files 20
 *   - `EXTRACTION_MS_PER_FILE`: 2 to 6 ms per file on one thread (contract parallel-parse)
 *   - `WORKER_COST_MS`, measured with cold reads (bun 1.4.5, 20 cores): every worker beyond the best count made the
 *     read 0.2 to 0.3 s slower on 1,130 and on 4,794 files to extract; a worker spends 1.2 to 1.7 s of CPU before
 *     its extraction pays (WebAssembly runtime, each grammar and its queries compiled again per worker), and its
 *     first file is back after about 100 ms
 * - Batches: each worker holds at most `FILES_HELD_PER_WORKER` files and gets the next one as each result comes back.
 *   A worker extracts its files strictly in the order sent, so the oldest file it holds is the one in progress
 * - Checkpoint: each result is written to the cache as it comes back; a kill loses at most the files the workers hold
 * - Failures: a file whose extraction throws, or the file in progress of a worker that dies, gets the extraction of a
 *   failed parse, never written to the cache; the dead worker's other files go to a new worker. A
 *   "grammar_unavailable" in a worker rejects the call. Workers that cannot start leave the rest to the calling thread,
 *   with one line on stderr per process
 * - Lifetime: every worker a call started is terminated when the call settles
 * - Order: answers a Map keyed by path; callers iterate their own inputs, so finishing order never reaches a result
 */
import { availableParallelism } from "node:os";
import { RepoMapError } from "../types.ts";
import type { ExtractionCache } from "./cache.ts";
import { extract, type Extraction } from "./extract.ts";
import type { LanguageUnit } from "./languages/unit.ts";

export const WORKERS_SETTING = "REPO_MAP_PARSE_WORKERS";
const EXTRACTION_MS_PER_FILE = 4;
const WORKER_COST_MS = 250;
const MIN_WORKER_COUNT = 2;
/** Restarts after a worker died holding no job that a call tolerates before leaving the rest to the calling thread. */
const MAX_RESTARTS_WITHOUT_PROGRESS = 3;
/** The fewest files to extract for which a call starts workers: `MIN_WORKER_COUNT` of them. */
export const MIN_FILES_FOR_WORKERS = Math.ceil((MIN_WORKER_COUNT ** 2 * WORKER_COST_MS) / EXTRACTION_MS_PER_FILE);
export const FILES_HELD_PER_WORKER = 4;
const WORKER_ENTRY = new URL("./worker.ts", import.meta.url);
const FAILED_EXTRACTION: Extraction = { outcome: "failed", definitions: [], imports: [] };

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
  /** The request's parse cache key, from its lookup. */
  cacheKey: string;
}

/** Called as each extraction is known; `isCacheable` false for one standing in for a failure. */
type Settle = (job: Job, extraction: Extraction, isCacheable: boolean) => void;

let hasReportedStartFailure = false;

/**
 * The extraction of each request by path: from the cache where it holds one, else extracted and written to it.
 *
 * `workerEntry` is the module each worker runs; tests pass a fixture.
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

/** Serve extraction requests in the order they arrive; the worker entry's whole work. */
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

/** The largest worker count the setting's `value` allows on a host of `coreCount` cores. */
export function workerLimitOf(value: string | undefined, coreCount: number): number {
  if (value === undefined || value === "") return Math.max(coreCount - 1, 0);
  if (!/^\d+$/.test(value)) {
    throw new RepoMapError("invalid_setting", `${WORKERS_SETTING} is ${JSON.stringify(value)}; expected a non-negative integer (0 = no parse workers)`);
  }
  return Number(value);
}

/** The workers a call with `fileCount` files to extract starts: the worker count rule of the header. */
export function workerCountFor(fileCount: number, workerLimit: number): number {
  const fastestCount = Math.floor(Math.sqrt((fileCount * EXTRACTION_MS_PER_FILE) / WORKER_COST_MS));
  const justifiedCount = Math.min(workerLimit, fastestCount);
  return justifiedCount >= MIN_WORKER_COUNT ? justifiedCount : 0;
}

interface PoolWorker {
  worker: Worker;
  /** Jobs sent and not answered, oldest first: the first is in progress. */
  heldJobs: Job[];
  isReady: boolean;
  startFailure: string | null;
}

/**
 * Extract `jobs` on up to `workerCount` workers, settling each as it comes back.
 *
 * Answers the jobs left to the calling thread: none, or the rest when no worker can run.
 */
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
