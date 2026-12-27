/**
 * Records what the app's TypeScript processes spend their time on, as JSON lines the perf reports read.
 * - Used by genai-host and harness-bridge's Pi service. The Python recorder writes the same lines: field names, folders and
 *   the variables `GIGACHAD_PERF_INSTANCE` and `GIGACHAD_PERF_DIR` are shared with it
 * - A `sample.*` record is a state at a time, not an event: it tells of the `detail.interval_ms` that end at its `at`
 * - Off until `startRecording` got an instance: until then every call only runs the measured code
 * - Never throws and never blocks: a call appends to memory, a timer writes it. What does not fit or cannot be written is
 *   dropped and counted
 * - `Bun.spawn` without `env` hands a child the environment this process started with, so also the removed instance: give it
 *   `env: process.env` where the child could record
 * - `area`, `name` and `detail` never hold user text, paths, queries or secrets
 * - The rest is written on the process's `exit` event: a process ended by a signal it does not handle loses the last second,
 *   and `process.exit` during a write can lose that write
 */
import { AsyncLocalStorage } from "node:async_hooks";
import { execFileSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { appendFileSync, mkdirSync } from "node:fs";
import { appendFile, mkdir } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join } from "node:path";

const INSTANCES = ["production", "dev", "preview"] as const;
export type Instance = (typeof INSTANCES)[number];
export type Outcome = "ok" | "not_modified" | "refused" | "error" | "cancelled";
type DetailValue = string | number | boolean | DetailValue[] | { [key: string]: DetailValue };
export type Detail = Record<string, DetailValue>;

/** One line of a raw file. */
export interface PerfRecord {
  /** When the event ended, UTC. */
  at: string;
  /** `agent`: caused by an agent's browser. Only the Python recorder writes it, no process starts as it. */
  instance: Instance | "agent";
  commit: string;
  area: string;
  name: string;
  /** Own time, without awaited model time; the sum when `count` is given. */
  ms?: number;
  bytes?: number;
  /** How many events the record stands for, omitted when 1. */
  count?: number;
  outcome: Outcome;
  trace?: string;
  detail?: Detail;
}

const INSTANCE_VARIABLE = "GIGACHAD_PERF_INSTANCE";
const FLUSH_INTERVAL_MS = 1_000;
const MAX_BUFFERED_RECORDS = 10_000;
const COMMIT_LENGTH = 12;
const GIT_TIMEOUT_MS = 5_000;
const TRACE_PATTERN = /^[A-Za-z0-9_-]{8,64}$/;
const LOOP_TICK_MS = 50;
const LOOP_STALL_MS = 200;
const SAMPLE_INTERVAL_MS = 10_000;

const traces = new AsyncLocalStorage<string | undefined>();
let recorder: Recorder | undefined;

/** The buffer of a recording process and the file it is written to. */
class Recorder {
  private lines: string[] = [];
  private droppedCount = 0;
  private isWriting = false;
  private isWriteFailing = false;
  private readonly rawDir = join(dataDir(), "raw");
  private readonly fileName: string;

  constructor(
    processName: string,
    readonly instance: Instance,
    readonly commit: string,
  ) {
    this.fileName = `${processName}-${process.pid}-${randomBytes(4).toString("hex")}.jsonl`;
    setInterval(() => void this.flush(), FLUSH_INTERVAL_MS).unref();
    process.on("exit", () => this.writeRest());
  }

  add(perfRecord: PerfRecord): void {
    if (this.lines.length >= MAX_BUFFERED_RECORDS) this.droppedCount++;
    else this.lines.push(`${JSON.stringify(perfRecord)}\n`);
  }

  private async flush(): Promise<void> {
    if (this.isWriting || this.lines.length === 0) return;
    this.isWriting = true;
    const lines = this.takeLines();
    const file = this.currentFile();
    try {
      await mkdir(dirname(file), { recursive: true });
      await appendFile(file, lines.join(""));
      this.reportDropped();
    } catch (error) {
      this.dropUnwritten(lines, error);
    } finally {
      this.isWriting = false;
    }
  }

  /** Writes synchronously: nothing asynchronous runs any more while the process exits. */
  private writeRest(): void {
    if (this.lines.length === 0) return;
    const lines = this.takeLines();
    const file = this.currentFile();
    try {
      mkdirSync(dirname(file), { recursive: true });
      appendFileSync(file, lines.join(""));
      this.reportDropped();
    } catch (error) {
      this.dropUnwritten(lines, error);
    }
  }

  private takeLines(): string[] {
    const lines = this.lines;
    this.lines = [];
    return lines;
  }

  /** The file of the current UTC day. */
  private currentFile(): string {
    const day = new Date().toISOString().slice(0, "YYYY-MM-DD".length);
    return join(this.rawDir, day, this.fileName);
  }

  private reportDropped(): void {
    this.isWriteFailing = false;
    if (this.droppedCount === 0) return;
    console.warn(`perf: ${this.droppedCount} records were dropped`);
    this.droppedCount = 0;
  }

  /** Warns once per run of failed writes, not every second. */
  private dropUnwritten(lines: string[], error: unknown): void {
    this.droppedCount += lines.length;
    if (!this.isWriteFailing) console.warn(`perf: records cannot be written: ${error}`);
    this.isWriteFailing = true;
  }
}

/** The folder all instances of the machine share. An empty variable counts as unset. */
function dataDir(): string {
  const stateDir = process.env.XDG_STATE_HOME || join(homedir(), ".local", "state");
  return process.env.GIGACHAD_PERF_DIR || join(stateDir, "gigachad-bot", "perf");
}

/** The commit of the checkout this file lies in. A release has no `.git`; naming it keeps git from finding a repository above. */
function checkoutCommit(): string {
  const gitDir = join(import.meta.dirname, "..", ".git");
  try {
    const head = execFileSync("git", ["--git-dir", gitDir, "rev-parse", "HEAD"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
      timeout: GIT_TIMEOUT_MS,
    });
    return head.slice(0, COMMIT_LENGTH);
  } catch {
    return "unknown";
  }
}

function isInstance(value: string): value is Instance {
  return (INSTANCES as readonly string[]).includes(value);
}

/**
 * Turns recording on for this process, once: a later call changes nothing.
 *
 * Without `instance` the environment names it, and the variable is removed there so that no child inherits it. Without
 * either, recording stays off.
 */
export function startRecording(processName: string, instance?: Instance): void {
  const chosenInstance = instance ?? process.env[INSTANCE_VARIABLE];
  delete process.env[INSTANCE_VARIABLE];
  if (recorder !== undefined || !chosenInstance) return;
  if (!isInstance(chosenInstance)) {
    console.warn(`perf: recording is off, the instance must be one of ${INSTANCES.join(", ")}, got ${JSON.stringify(chosenInstance)}`);
    return;
  }
  recorder = new Recorder(processName, chosenInstance, checkoutCommit());
}

/** Records an event that ended now, or at `at`; without a valid `trace` it gets the current one. */
export function record(event: {
  area: string;
  name: string;
  ms?: number;
  bytes?: number;
  count?: number;
  outcome?: Outcome;
  trace?: string;
  at?: Date;
  detail?: Detail;
}): void {
  if (recorder === undefined) return;
  const { area, name, ms, bytes, count, outcome = "ok", trace, at, detail } = event;
  const isDatedNow = at === undefined || Number.isNaN(at.getTime());
  const hasDetail = detail !== undefined && Object.keys(detail).length > 0;
  recorder.add({
    at: (isDatedNow ? new Date() : at).toISOString(),
    instance: recorder.instance,
    commit: recorder.commit,
    area,
    name,
    ms,
    bytes,
    count: count === 1 ? undefined : count,
    outcome,
    trace: validTrace(trace) ?? currentTrace(),
    detail: hasDetail ? detail : undefined,
  });
}

/** Records how long `run` takes; a rejection is recorded as `error` and passed on. */
export async function measure<Result>(area: string, name: string, run: () => Promise<Result>, detail?: Detail): Promise<Result> {
  const startedAt = performance.now();
  let outcome: Outcome = "error";
  try {
    const result = await run();
    outcome = "ok";
    return result;
  } finally {
    record({ area, name, ms: performance.now() - startedAt, outcome, detail });
  }
}

function validTrace(trace: string | undefined): string | undefined {
  return trace !== undefined && TRACE_PATTERN.test(trace) ? trace : undefined;
}

/** Runs `run` and all it awaits under `trace`; under none when it is undefined or invalid. */
export function runWithTrace<Result>(trace: string | undefined, run: () => Result): Result {
  return traces.run(validTrace(trace), run);
}

export function currentTrace(): string | undefined {
  return traces.getStore();
}

/** Records what `read` answers about every `SAMPLE_INTERVAL_MS`, as a sample. Call it after `startRecording`. */
export function recordSamples(area: string, name: string, read: () => Detail): void {
  if (recorder === undefined) return;
  let sampledAt = performance.now();
  setInterval(() => {
    const now = performance.now();
    record({ area, name, detail: { interval_ms: Math.round(now - sampledAt), ...read() } });
    sampledAt = now;
  }, SAMPLE_INTERVAL_MS).unref();
}

/**
 * Records every stall of the event loop from `LOOP_STALL_MS` on, and a sample of the lag of its ticks about every
 * `sampleIntervalMs`. Call it after `startRecording`.
 *
 * A stall's `ms` is the time between two ticks: up to one tick more than the stall, so that none of this length is missed.
 * A tick's lag is how much later than `LOOP_TICK_MS` it came.
 */
export function watchEventLoop(processName: string, sampleIntervalMs = SAMPLE_INTERVAL_MS): void {
  if (recorder === undefined) return;
  let tickedAt = performance.now();
  let sampledAt = tickedAt;
  let lagsMs: number[] = [];
  setInterval(() => {
    const now = performance.now();
    const gapMs = now - tickedAt;
    tickedAt = now;
    if (gapMs >= LOOP_STALL_MS) record({ area: "loop.stall", name: processName, ms: gapMs });
    lagsMs.push(Math.max(0, gapMs - LOOP_TICK_MS));

    const intervalMs = now - sampledAt;
    if (intervalMs < sampleIntervalMs) return;
    const totalLagMs = lagsMs.reduce((total, lagMs) => total + lagMs, 0);
    const detail = {
      interval_ms: Math.round(intervalMs),
      max_lag_ms: Math.round(Math.max(...lagsMs)),
      mean_lag_ms: Number((totalLagMs / lagsMs.length).toFixed(2)),
    };
    record({ area: "sample.loop", name: processName, detail });
    sampledAt = now;
    lagsMs = [];
  }, LOOP_TICK_MS).unref();
}
