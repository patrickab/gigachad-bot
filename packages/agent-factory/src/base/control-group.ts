/**
 * The one reader of control groups (cgroup v2) and pressure files, and the one home of the factory's slice names.
 * - A group is named by its absolute directory under `/sys/fs/cgroup`
 * - Nothing throws for a missing, unreadable or malformed file: that figure alone is null
 * - A group is gone as soon as its last process ended: read a command's figures before that
 * - Memory figures are the kernel's charge of the group, page cache included
 * - Records no fact and starts no process: `machine-usage.ts`, the agent measurement and the sampler do
 * - Imports nothing at runtime outside node built-ins: `spawn.ts` imports it, and a task's runner imports that
 */
import { closeSync, openSync, readdirSync, readFileSync, readSync, writeSync } from "node:fs";
import { connect } from "node:net";
import { join } from "node:path";
import type { MachineUsage } from "../answers.ts";

/** Holds every runner `spawn.ts` starts, with the agents in them. */
export const AGENTS_SLICE = "factory-agents.slice";
/** Lies inside the agents' slice and holds its standing runners, which stay up without work of their own. */
export const STANDING_SLICE = "factory-agents-standing.slice";
/** Holds one unit per measured command that runs now, nothing else. */
export const HEAVY_SLICE = "factory-heavy.slice";
/** Holds the scope of every agent-browser command that may start a browser; the browser lives on in it (`spawn.ts`). */
export const BROWSER_SLICE = "factory-browsers.slice";
/** Holds all of the above, as systemd nests a slice by the dashes of its name: its CPU weight is the whole factory's. */
export const FACTORY_SLICE = "factory.slice";

const CONTROL_GROUP_ROOT = "/sys/fs/cgroup";
const MICROSECONDS_PER_MS = 1000;
const BYTES_PER_KIB = 1024;

/** Time since the group (or the machine) began in which at least one process waited for a core, or for memory. */
export type StalledTime = { cpuStalledMs: number | null; memoryStalledMs: number | null };

/** The number `pattern` captures in `file`, null when the file or the number is missing. */
function readNumber(file: string, pattern: RegExp): number | null {
  try {
    const captured = pattern.exec(readFileSync(file, "utf8"))?.[1];
    return captured === undefined ? null : Number(captured);
  } catch {
    return null;
  }
}

/** The one number a file such as `memory.peak` holds. */
const SINGLE_NUMBER = /^(\d+)\s*$/;

function readMicrosecondsAsMs(file: string, pattern: RegExp): number | null {
  const microseconds = readNumber(file, pattern);
  return microseconds === null ? null : Math.round(microseconds / MICROSECONDS_PER_MS);
}

function readStalledMs(pressureFile: string): number | null {
  return readMicrosecondsAsMs(pressureFile, /^some .*\btotal=(\d+)$/m);
}

/** The group of the calling process, null without cgroup v2. */
export function ownControlGroup(processGroupFile = "/proc/self/cgroup"): string | null {
  try {
    const path = /^0::(\/.*)$/m.exec(readFileSync(processGroupFile, "utf8"))?.[1];
    return path === undefined ? null : join(CONTROL_GROUP_ROOT, path);
  } catch {
    return null;
  }
}

/** The group of a factory slice of this user; a unit in it is the subdirectory of the unit's name. */
export function sliceControlGroup(slice: typeof FACTORY_SLICE | typeof AGENTS_SLICE | typeof HEAVY_SLICE | typeof BROWSER_SLICE): string {
  const uid = process.getuid?.();
  const factoryGroup = join(CONTROL_GROUP_ROOT, "user.slice", `user-${uid}.slice`, `user@${uid}.service`, FACTORY_SLICE);
  return slice === FACTORY_SLICE ? factoryGroup : join(factoryGroup, slice);
}

/** The group's share of a busy CPU next to its siblings (default 100). */
export function readCpuWeight(group: string): number | null {
  return readNumber(join(group, "cpu.weight"), SINGLE_NUMBER);
}

/** What the group used since it began, everything that ever ran in it included. */
export function readGroupUsage(group: string): MachineUsage {
  const cpuStatistics = join(group, "cpu.stat");
  return {
    cpuUserMs: readMicrosecondsAsMs(cpuStatistics, /^user_usec (\d+)$/m),
    cpuSystemMs: readMicrosecondsAsMs(cpuStatistics, /^system_usec (\d+)$/m),
    cpuStalledMs: readStalledMs(join(group, "cpu.pressure")),
    memoryPeakBytes: readNumber(join(group, "memory.peak"), SINGLE_NUMBER),
    pidsPeak: readNumber(join(group, "pids.peak"), SINGLE_NUMBER),
  };
}

/** Growth of a counter; null when a side is unknown or it shrank (another group of the same name). */
function growth(first: number | null, last: number | null): number | null {
  if (first === null || last === null || last < first) return null;
  return last - first;
}

/** A peak that rose was reached after the first reading; an unchanged one can date from before it. */
function peakSince(first: number | null, last: number | null): number | null {
  const hasRisen = first !== null && last !== null && last > first;
  return hasRisen ? last : null;
}

/**
 * What one group used between two readings of it.
 * - A peak is known only when the group's peak rose in between, else null: never an overestimate
 * - `trackMemoryPeak` answers the memory peak also when it did not rise; the kernel has no such reset for processes
 */
export function usageBetween(first: MachineUsage, last: MachineUsage): MachineUsage {
  return {
    cpuUserMs: growth(first.cpuUserMs, last.cpuUserMs),
    cpuSystemMs: growth(first.cpuSystemMs, last.cpuSystemMs),
    cpuStalledMs: growth(first.cpuStalledMs, last.cpuStalledMs),
    memoryPeakBytes: peakSince(first.memoryPeakBytes, last.memoryPeakBytes),
    pidsPeak: peakSince(first.pidsPeak, last.pidsPeak),
  };
}

/**
 * Follows the group's memory peak from now on; `end` answers it in bytes, once, and must be called.
 * A write to `memory.peak` (kernel 6.12 on) resets the peak for reads through the same open file only, so trackers and
 * `readGroupUsage` do not disturb each other.
 */
export function trackMemoryPeak(group: string): { end(): number | null } {
  let peakFile: number;
  try {
    peakFile = openSync(join(group, "memory.peak"), "r+");
  } catch {
    return { end: () => null };
  }
  let isReset = false;
  try {
    writeSync(peakFile, "reset");
    isReset = true;
  } catch {
    // an older kernel: the peak would include use from before
  }
  return {
    end() {
      try {
        const content = Buffer.alloc(32);
        const length = readSync(peakFile, content, 0, content.length, 0);
        const peakBytes = SINGLE_NUMBER.exec(content.toString("utf8", 0, length))?.[1];
        return isReset && peakBytes !== undefined ? Number(peakBytes) : null;
      } catch {
        return null;
      } finally {
        closeSync(peakFile);
      }
    },
  };
}

export function readGroupStalled(group: string): StalledTime {
  return {
    cpuStalledMs: readStalledMs(join(group, "cpu.pressure")),
    memoryStalledMs: readStalledMs(join(group, "memory.pressure")),
  };
}

export function readMachineStalled(procDirectory = "/proc"): StalledTime {
  return {
    cpuStalledMs: readStalledMs(join(procDirectory, "pressure", "cpu")),
    memoryStalledMs: readStalledMs(join(procDirectory, "pressure", "memory")),
  };
}

/** The share (0..1) of an interval that was stalled, from the stalled time at its two ends. */
export function stalledShare(firstStalledMs: number | null, lastStalledMs: number | null, intervalMs: number): number | null {
  const stalledMs = growth(firstStalledMs, lastStalledMs);
  if (stalledMs === null || intervalMs <= 0) return null;
  // The counter and the caller's clock are not read at the same instant.
  return Math.min(1, stalledMs / intervalMs);
}

export function readMemoryAvailableBytes(procDirectory = "/proc"): number | null {
  const availableKib = readNumber(join(procDirectory, "meminfo"), /^MemAvailable:\s+(\d+) kB$/m);
  return availableKib === null ? null : availableKib * BYTES_PER_KIB;
}

/**
 * The names of the units directly inside a group, null when it does not exist.
 * systemd removes an empty slice: with the user manager reachable, null for a factory slice means nothing runs in it.
 */
export function unitsInGroup(group: string): string[] | null {
  try {
    const entries = readdirSync(group, { withFileTypes: true });
    return entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name);
  } catch {
    return null;
  }
}

/** How many processes run directly in the group, zombies not counted; null when it does not exist. */
export function countProcesses(group: string): number | null {
  try {
    return readFileSync(join(group, "cgroup.procs"), "utf8").split("\n").filter(Boolean).length;
  } catch {
    return null;
  }
}

/**
 * Where the user manager's socket lies: the `XDG_RUNTIME_DIR` of `env`, else systemd's standard place, as for a command
 * started with a bare environment. An empty value counts as unset, as the XDG specification has it.
 */
export function userRuntimeDirectory(env: Record<string, string | undefined> = process.env): string {
  return env.XDG_RUNTIME_DIR || `/run/user/${process.getuid?.()}`;
}

/** Whether a systemd user manager accepts connections of this process; says nothing about `systemd-run` on PATH. */
export function isUserManagerReachable(runtimeDirectory = userRuntimeDirectory()): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = connect(join(runtimeDirectory, "systemd", "private"));
    socket.once("connect", () => {
      socket.destroy();
      resolve(true);
    });
    socket.once("error", () => resolve(false));
  });
}
