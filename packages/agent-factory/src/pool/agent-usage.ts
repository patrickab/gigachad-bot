/**
 * Measures one agent launch: its `agent_usage` readings and the marker by which the machine sampler counts it.
 * - A Pi agent (`measureAgent`, started and ended by `pi-slot-host-runner.ts`): the control group of its host. The group
 *   outlives a launch, so every figure counts from the launch's start
 * - A thread agent (`measureThreadAgent`, `role-child.ts` and `runner.ts`): `Engine.resourceUsage` of its thread, summed
 *   over the thread's processes that ran during the launch. The engine forgets an ended process, so it is also read
 *   after each model response, and a later reading never drops a known figure
 * - A figure that cannot be separated from other launches, or that the source does not know, is null
 * - Never throws: an unreadable source gives null figures, a failed write is logged
 */
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import type { Engine, ResourceUsage, SessionId } from "harness-bridge";
import type { MachineUsage } from "../answers.ts";
import { ownControlGroup, readGroupUsage, trackMemoryPeak, usageBetween } from "../base/control-group.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { factoryHome } from "../base/settings.ts";
import { errorText } from "../base/util.ts";
import { isAssistantEnd, type PiEvent } from "./pi-slot-host.ts";

export interface AgentMeasurement {
  /** Takes each event of the agent: the first `turn_start` dates its first model request. */
  observe(event: PiEvent): void;
  /** Records what the launch used so far; the figures are asked for before it returns, the write follows. */
  read(): void;
  /** Records the last reading and removes the marker, once; resolves when every reading is written. */
  end(): Promise<void>;
}

export interface ThreadMeasurement extends AgentMeasurement {
  /** Measures `thread` from now on. Await it before a turn is sent: what its process used before is not the launch's. */
  follow(thread: SessionId): Promise<void>;
}

/** Where the figures of a launch come from. */
interface UsageSource {
  /** What the launch used so far. */
  soFar(): MachineUsage | Promise<MachineUsage>;
  /** Call it once, after the last `soFar`. */
  close(): void;
}

const UNKNOWN_USAGE: MachineUsage = { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null };

const machineFactsDir = () => join(factoryHome(), "run-facts", "machine");
/** Holds the pid of the process that measures the launch of `session`, while it does. */
export const runningMarker = (session: string) => join(machineFactsDir(), "running", session);

/**
 * `group` when it is the runner `pid`'s own, in whatever slice; null when the runner started without a scope and so
 * shares its caller's. `systemd-run --scope` names the scope after its pid (`run-p<pid>-i<id>.scope`), then execs the runner.
 */
export function ownRunnerGroup(group = ownControlGroup(), pid = process.pid): string | null {
  const isOwnScope = group !== null && basename(group).startsWith(`run-p${pid}-`);
  return isOwnScope ? group : null;
}

const UNKNOWN_GROUP_USAGE: UsageSource = { soFar: () => UNKNOWN_USAGE, close: () => {} };

/** What `group` uses from this call on. */
function usageFromNow(group: string): UsageSource {
  const first = readGroupUsage(group);
  let memoryPeak = trackMemoryPeak(group);
  let highestBytes: number | null = 0;
  const soFar = () => {
    // The next tracker starts before this one ends, so no peak falls between them.
    const nextMemoryPeak = trackMemoryPeak(group);
    const latestBytes = memoryPeak.end();
    memoryPeak = nextMemoryPeak;
    highestBytes = highestBytes === null || latestBytes === null ? null : Math.max(highestBytes, latestBytes);
    const usage = usageBetween(first, readGroupUsage(group));
    return { ...usage, memoryPeakBytes: highestBytes ?? usage.memoryPeakBytes };
  };
  return { soFar, close: () => void memoryPeak.end() };
}

const machineUsageOf = (usage: ResourceUsage): MachineUsage => ({
  cpuUserMs: usage.cpuUserMs,
  cpuSystemMs: usage.cpuSystemMs,
  cpuStalledMs: null,
  memoryPeakBytes: usage.memoryPeakBytes,
  pidsPeak: usage.processesPeak,
});

/** `latest`, with the figures it no longer tells taken from `earlier`. */
const keepKnown = (earlier: MachineUsage, latest: MachineUsage): MachineUsage => ({
  cpuUserMs: latest.cpuUserMs ?? earlier.cpuUserMs,
  cpuSystemMs: latest.cpuSystemMs ?? earlier.cpuSystemMs,
  cpuStalledMs: latest.cpuStalledMs ?? earlier.cpuStalledMs,
  memoryPeakBytes: latest.memoryPeakBytes ?? earlier.memoryPeakBytes,
  pidsPeak: latest.pidsPeak ?? earlier.pidsPeak,
});

/** What processes that followed one another used together; a figure one of them lacks is null. */
function totalUsage(usages: readonly MachineUsage[]): MachineUsage {
  if (usages.length === 0) return UNKNOWN_USAGE;
  const whenKnown = (first: number | null, second: number | null, combine: (a: number, b: number) => number) =>
    first === null || second === null ? null : combine(first, second);
  const sum = (a: number, b: number) => a + b;
  return usages.reduce((total, usage) => ({
    cpuUserMs: whenKnown(total.cpuUserMs, usage.cpuUserMs, sum),
    cpuSystemMs: whenKnown(total.cpuSystemMs, usage.cpuSystemMs, sum),
    cpuStalledMs: whenKnown(total.cpuStalledMs, usage.cpuStalledMs, sum),
    memoryPeakBytes: whenKnown(total.memoryPeakBytes, usage.memoryPeakBytes, Math.max),
    pidsPeak: whenKnown(total.pidsPeak, usage.pidsPeak, Math.max),
  }));
}

/** What one process of a thread used; `before` is its first reading when it ran before the launch, else null. */
type ProcessReadings = { before: MachineUsage | null; latest: MachineUsage };

/** What the processes of the followed thread use from `launchedAt` (ISO) on. */
function threadUsage(engine: Pick<Engine, "resourceUsage">, launchedAt: string) {
  let thread: SessionId | null = null;
  /** By the time each process started. */
  const processes = new Map<string, ProcessReadings>();
  const sample = async () => {
    if (thread === null) return;
    try {
      const usage = await engine.resourceUsage(thread);
      // No process runs: the earlier readings stand.
      if (usage === null) return;
      const latest = machineUsageOf(usage);
      const known = processes.get(usage.since);
      if (known === undefined) processes.set(usage.since, { before: usage.since < launchedAt ? latest : null, latest });
      else known.latest = keepKnown(known.latest, latest);
    } catch (error) {
      console.error(`factory: measuring the thread ${thread} failed: ${errorText(error)}`);
    }
  };
  const follow = (followed: SessionId) => {
    thread = followed;
    return sample();
  };
  const soFar = async () => {
    await sample();
    return totalUsage([...processes.values()].map(({ before, latest }) => (before === null ? latest : usageBetween(before, latest))));
  };
  return { follow, sample, soFar, close: () => {} };
}

function placeMarker(session: string): void {
  const marker = runningMarker(session);
  // Renamed into place: a marker read half-written would look like a dead one.
  const unfinishedMarker = join(machineFactsDir(), `${session}.${process.pid}.tmp`);
  try {
    mkdirSync(dirname(marker), { recursive: true });
    writeFileSync(unfinishedMarker, String(process.pid));
    renameSync(unfinishedMarker, marker);
  } catch (error) {
    console.error(`factory: marking the running agent ${session} failed: ${errorText(error)}`);
  }
}

/** Removes the marker unless another process measures a later launch of `session` by now. */
function removeMarker(session: string): void {
  const marker = runningMarker(session);
  try {
    if (readFileSync(marker, "utf8") === String(process.pid)) rmSync(marker);
  } catch {
    // never placed, or removed by a reader
  }
}

/** Measures the launch of `session`, asked for at `launchedAtMs`, with the figures of `source`. */
function measure(session: string, launchedAtMs: number, source: UsageSource): AgentMeasurement {
  let writes = Promise.resolve();
  let hasEnded = false;
  let firstRequestMs: number | null = null;
  const observe = (event: PiEvent) => {
    if (event.type !== "turn_start" || firstRequestMs !== null) return;
    // A thread's events tell their time `at`: they may arrive later.
    const requestedAtMs = typeof event.at === "number" ? event.at : Date.now();
    if (requestedAtMs >= launchedAtMs) firstRequestMs = requestedAtMs - launchedAtMs;
  };
  const read = () => {
    if (hasEnded) return;
    const reading = { at: new Date().toISOString(), session, firstRequestMs };
    const usage = source.soFar();
    writes = writes.then(async () => recordRunFact({ fact: "agent_usage", ...reading, usage: await usage }));
  };
  const end = () => {
    if (!hasEnded) {
      read();
      hasEnded = true;
      source.close();
      removeMarker(session);
    }
    return writes;
  };
  placeMarker(session);
  return { observe, read, end };
}

/** Measures the launch of `session` on Pi, in `group` (null: its processes cannot be told apart from others). */
export function measureAgent(session: string, group: string | null = ownRunnerGroup(), launchedAtMs = Date.now()): AgentMeasurement {
  const source = group === null ? UNKNOWN_GROUP_USAGE : usageFromNow(group);
  return measure(session, launchedAtMs, source);
}

/** Measures the launch of `session` as a thread of `engine`, from now on. */
export function measureThreadAgent(session: string, engine: Pick<Engine, "resourceUsage">): ThreadMeasurement {
  const launchedAtMs = Date.now();
  const source = threadUsage(engine, new Date(launchedAtMs).toISOString());
  const measurement = measure(session, launchedAtMs, source);
  const observe = (event: PiEvent) => {
    measurement.observe(event);
    if (isAssistantEnd(event)) void source.sample();
  };
  return { ...measurement, observe, follow: source.follow };
}
