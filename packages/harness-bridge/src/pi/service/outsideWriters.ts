// Decides which Pi process outside the service holds a session, from the processes in Linux's `/proc`. Pi leaves no lock,
// so this is a heuristic:
// - A Pi that names a session holds that one only
// - An rpc Pi holds the session it created
// - Any other Pi holds a session of its working directory that another writer wrote since that Pi started
import { closeSync, openSync, readlinkSync, readSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import { setImmediate as yieldToEventLoop } from "node:timers/promises";

import type { SessionId } from "harness-bridge";

export type ProcessEntry = {
  pid: number;
  parentPid: number;
  argv: string[];
  /** Read only for Pi processes, else `null`. */
  cwd: string | null;
  startedAtMs: number;
};

export type SessionFacts = {
  id: SessionId;
  file: string;
  workspace: string;
  createdAtMs: number;
  fileExists: boolean;
  /** `null` when the service wrote the file last. */
  lastOutsideWriteMs: number | null;
};

export type ServiceIdentity = { pid: number; piCommand: readonly string[] };

export const PROCESS_DIRECTORY = "/proc";
// Start times are counted from boot: a wall clock moved since then shifts them
const START_TIME_TOLERANCE_MS = 1000;
const SESSION_CREATION_WINDOW_MS = 30_000;
// Linux's `USER_HZ`, the unit of a start time in `/proc/<pid>/stat`
const CLOCK_TICKS_PER_SECOND = 100;
const PI_PROGRAM_NAME = "pi";
// 1-based, as `proc(5)` counts them
const STAT_FIELD = { parentPid: 4, startTime: 22 } as const;
const NO_PARENT_PID = 0;
// A process that ended, or one of another user, is skipped
const VANISHED_PROCESS_CODES = new Set(["ENOENT", "ESRCH", "EACCES", "EPERM"]);
// About a millisecond of blocking reads before the event loop gets a turn
const PROCESSES_PER_BATCH = 100;
const INITIAL_READ_BUFFER_BYTES = 4096;
// Reused: each file is decoded before the next one is read
let readBuffer = Buffer.allocUnsafe(INITIAL_READ_BUFFER_BYTES);

/** Pi's own arguments, `null` when `argv` runs no Pi. */
export function piArgumentsOf(argv: readonly string[], piCommand: readonly string[]): string[] | null {
  const isRunByPiCommand = piCommand.length > 0 && piCommand.every((part, index) => argv[index] === part);
  if (isRunByPiCommand) return argv.slice(piCommand.length);
  const isProgramPi = argv.length > 0 && basename(argv[0]!) === PI_PROGRAM_NAME;
  return isProgramPi ? argv.slice(1) : null;
}

export function outsideWriterOf(
  session: SessionFacts,
  processes: readonly ProcessEntry[],
  service: ServiceIdentity,
): ProcessEntry | null {
  if (!session.fileExists) return null;
  const parentOf = new Map(processes.map((process) => [process.pid, process.parentPid]));
  return (
    processes.find((process) => {
      const piArguments = piArgumentsOf(process.argv, service.piCommand);
      if (piArguments === null || isDescendantOf(process.pid, service.pid, parentOf)) return false;
      return holdsSession(process, piArguments, session);
    }) ?? null
  );
}

function holdsSession(process: ProcessEntry, piArguments: string[], session: SessionFacts): boolean {
  if (piArguments.includes("--no-session")) return false;
  const named = namedSessions(piArguments);
  if (named.length > 0) return named.some((name) => isSessionNamed(name, session, process.cwd));
  if (process.cwd !== session.workspace) return false;
  const earliestStartMs = process.startedAtMs - START_TIME_TOLERANCE_MS;
  if (isRpcMode(piArguments)) {
    const latestCreationMs = process.startedAtMs + SESSION_CREATION_WINDOW_MS;
    return session.createdAtMs >= earliestStartMs && session.createdAtMs <= latestCreationMs;
  }
  return session.lastOutsideWriteMs !== null && session.lastOutsideWriteMs >= earliestStartMs;
}

type SessionName = { path: string } | { idPrefix: string } | { id: string };

function namedSessions(piArguments: string[]): SessionName[] {
  const names: SessionName[] = [];
  piArguments.forEach((argument, index) => {
    const value = piArguments[index + 1];
    if (value === undefined) return;
    if (argument === "--session-id") names.push({ id: value });
    if (argument !== "--session") return;
    const isPath = value.includes("/") || value.endsWith(".jsonl");
    names.push(isPath ? { path: value } : { idPrefix: value });
  });
  return names;
}

function isSessionNamed(name: SessionName, session: SessionFacts, processCwd: string | null): boolean {
  if ("id" in name) return name.id === session.id;
  if ("idPrefix" in name) return session.id.startsWith(name.idPrefix);
  return resolve(processCwd ?? "/", name.path) === session.file;
}

function isRpcMode(piArguments: string[]): boolean {
  return piArguments.some((argument, index) => argument === "--mode" && piArguments[index + 1] === "rpc");
}

function isDescendantOf(pid: number, ancestorPid: number, parentOf: Map<number, number>): boolean {
  const seen = new Set<number>();
  for (let current = parentOf.get(pid); current !== undefined && !seen.has(current); current = parentOf.get(current)) {
    if (current === ancestorPid) return true;
    seen.add(current);
  }
  return false;
}

/** The running Pi processes and their ancestors. */
export async function listProcesses(
  piCommand: readonly string[],
  processDirectory = PROCESS_DIRECTORY,
): Promise<ProcessEntry[]> {
  const [directoryNames, uptime] = await Promise.all([
    readdir(processDirectory),
    readFile(join(processDirectory, "uptime"), "utf8"),
  ]);
  const bootedAtMs = Date.now() - Number.parseFloat(uptime) * 1000;
  const pids = directoryNames.filter((name) => /^\d+$/.test(name)).map(Number);
  const read = (pid: number, scope: ReadScope) =>
    readProcess(`${processDirectory}/${pid}`, pid, bootedAtMs, piCommand, scope);

  const piProcesses: ProcessEntry[] = [];
  for (let start = 0; start < pids.length; start += PROCESSES_PER_BATCH) {
    if (start > 0) await yieldToEventLoop();
    for (const pid of pids.slice(start, start + PROCESSES_PER_BATCH)) {
      const process = read(pid, "pi only");
      if (process !== null) piProcesses.push(process);
    }
  }
  return withAncestors(piProcesses, (pid) => read(pid, "any"));
}

function withAncestors(processes: ProcessEntry[], read: (pid: number) => ProcessEntry | null): ProcessEntry[] {
  const known = new Map(processes.map((process) => [process.pid, process]));
  for (const { parentPid } of processes) {
    let ancestorPid = parentPid;
    while (ancestorPid !== NO_PARENT_PID && !known.has(ancestorPid)) {
      const ancestor = read(ancestorPid);
      if (ancestor === null) break;
      known.set(ancestorPid, ancestor);
      ancestorPid = ancestor.parentPid;
    }
  }
  return [...known.values()];
}

type ReadScope = "pi only" | "any";

/** `null` when the process vanished, is not readable or is outside `scope`. */
function readProcess(
  directory: string,
  pid: number,
  bootedAtMs: number,
  piCommand: readonly string[],
  scope: ReadScope,
): ProcessEntry | null {
  try {
    const argv = readProcessFile(`${directory}/cmdline`).split("\0").slice(0, -1);
    const isPi = piArgumentsOf(argv, piCommand) !== null;
    if (!isPi && scope === "pi only") return null;
    const cwd = isPi ? readlinkSync(`${directory}/cwd`) : null;
    const stat = readProcessFile(`${directory}/stat`);
    // The command name in parentheses may hold spaces: fields are counted after its closing parenthesis.
    const fieldsAfterName = stat.slice(stat.lastIndexOf(")") + 2).split(" ");
    const statField = (field: number) => Number(fieldsAfterName[field - 3]);
    const startedAtMs = bootedAtMs + (statField(STAT_FIELD.startTime) / CLOCK_TICKS_PER_SECOND) * 1000;
    return { pid, parentPid: statField(STAT_FIELD.parentPid), argv, cwd, startedAtMs };
  } catch (error) {
    if (VANISHED_PROCESS_CODES.has((error as NodeJS.ErrnoException).code ?? "")) return null;
    throw error;
  }
}

// Read synchronously, which costs less CPU on `/proc`. A file's size is not known ahead: a read that leaves room in
// the buffer reached the end
function readProcessFile(path: string): string {
  const descriptor = openSync(path, "r");
  try {
    let length = readSync(descriptor, readBuffer, 0, readBuffer.length, null);
    while (length === readBuffer.length) {
      readBuffer = Buffer.concat([readBuffer], readBuffer.length * 2);
      length += readSync(descriptor, readBuffer, length, readBuffer.length - length, null);
    }
    return readBuffer.toString("utf8", 0, length);
  } finally {
    closeSync(descriptor);
  }
}
