/**
 * Measures one agent launch: its `agent_usage` readings and the marker by which the machine sampler counts it.
 * - Works on the control group of the process that hosts the agent; `pi-slot-host-runner.ts` starts and ends it
 * - The group outlives a launch, so every figure counts from the launch's start; one that cannot be separated is null
 * - Never throws: an unreadable group gives null figures, a failed write is logged
 */
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import type { MachineUsage } from "../answers.ts";
import { ownControlGroup, readGroupUsage, trackMemoryPeak, usageBetween } from "../base/control-group.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { factoryHome } from "../base/settings.ts";
import { errorText } from "../base/util.ts";

export interface AgentMeasurement {
  /** Records what the launch used so far; the figures are taken before it returns, the write follows. */
  read(): void;
  /** Records the last reading and removes the marker, once; resolves when every reading is written. */
  end(): Promise<void>;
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

interface GroupUsage {
  soFar(): MachineUsage;
  /** Call it once, after the last `soFar`: it closes the open peak file. */
  close(): void;
}

const UNKNOWN_GROUP_USAGE: GroupUsage = { soFar: () => UNKNOWN_USAGE, close: () => {} };

/** What `group` uses from this call on. */
function usageFromNow(group: string): GroupUsage {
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

/** Measures the launch of `session` from now on, in `group` (null: its processes cannot be told apart from others). */
export function measureAgent(session: string, group: string | null = ownRunnerGroup()): AgentMeasurement {
  const groupUsage = group === null ? UNKNOWN_GROUP_USAGE : usageFromNow(group);
  let writes = Promise.resolve();
  let hasEnded = false;
  const read = () => {
    if (hasEnded) return;
    const at = new Date().toISOString();
    const usage = groupUsage.soFar();
    writes = writes.then(() => recordRunFact({ fact: "agent_usage", at, session, usage }));
  };
  const end = () => {
    if (!hasEnded) {
      read();
      hasEnded = true;
      groupUsage.close();
      removeMarker(session);
    }
    return writes;
  };
  placeMarker(session);
  return { read, end };
}
