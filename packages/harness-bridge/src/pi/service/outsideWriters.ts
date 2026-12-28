// Which Pi process outside the service holds a session (contract `pi-open-elsewhere`): the decision behind the
// `conflict` / `open_elsewhere` refusal of every session write. Pi leaves no lock, so this is a heuristic over the
// running processes, read from Linux `/proc` anew for every check and never cached.
// - The decision (`outsideWriterOf`) is pure: a list of processes and a session's facts in, the holding process out
// - Rules, in order: no Pi process -> no; a descendant of the service (its own Pi processes) -> no; `--no-session`
//   -> no; argv naming a session (`--session <path|id>`, `--session-id <id>`) -> that session only; `--mode rpc` ->
//   only the session it created (same cwd, header timestamp at or just after its start); any other Pi (a terminal)
//   -> a session in its cwd whose file another writer wrote after that Pi started
// - A Pi process is one whose argv starts with the service's `piCommand` or whose program is named `pi`; a read-only
//   session's bwrap is none, its child is, and descends from the service through it
// - A session whose file does not exist yet is held by nobody: nothing outside can have written it
// - Trap: start times come from `/proc/<pid>/stat` and `/proc/uptime`; a wall clock moved since boot shifts them,
//   hence `START_TIME_TOLERANCE_MS`
// - Cost: the check runs before every session write, so of most processes only `cmdline` is read; `stat` and `cwd`
//   only of Pi processes, `stat` also of their ancestors. The reads are synchronous, which costs less CPU than
//   asynchronous ones on `/proc`, and yield to the event loop between batches, as every session's events stream on it
// Used by `writerLock.ts`: at the start of every `withWriter` that names a session on disk, and without the lock.
import { closeSync, openSync, readlinkSync, readSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import { setImmediate as yieldToEventLoop } from "node:timers/promises";

import type { SessionId } from "harness-bridge";

/** A running process as the decision needs it; `cwd` is read only for Pi processes, `null` otherwise. */
export type ProcessEntry = {
  pid: number;
  parentPid: number;
  argv: string[];
  cwd: string | null;
  /** Wall-clock time the process started, ms since the epoch. */
  startedAtMs: number;
};

/** What the decision needs to know of a session and its file. */
export type SessionFacts = {
  id: SessionId;
  /** Absolute path of the session file. */
  file: string;
  /** The header's `cwd`. */
  workspace: string;
  /** The header's timestamp, ms since the epoch. */
  createdAtMs: number;
  fileExists: boolean;
  /** When a writer other than the service last wrote the file, ms since the epoch; `null` when the service did. */
  lastOutsideWriteMs: number | null;
};

/** Who is asking: the service's own process and the command it runs Pi with. */
export type ServiceIdentity = { pid: number; piCommand: readonly string[] };

/** Where Linux shows the running processes. */
export const PROCESS_DIRECTORY = "/proc";
/** How far a process start time read from `/proc` may lie off the wall clock. */
const START_TIME_TOLERANCE_MS = 1000;
/** How long after its start an rpc Pi may write the header of the session it created. */
const SESSION_CREATION_WINDOW_MS = 30_000;
/** Linux's `USER_HZ`: the unit of a process start time in `/proc/<pid>/stat`. */
const CLOCK_TICKS_PER_SECOND = 100;
const PI_PROGRAM_NAME = "pi";
/** 1-based field of `/proc/<pid>/stat`, counted as `proc(5)` does. */
const STAT_FIELD = { parentPid: 4, startTime: 22 } as const;
/** The parent pid of a process that has none. */
const NO_PARENT_PID = 0;
/** Errors of a process that ended or is not ours while it is read: it is skipped. */
const VANISHED_PROCESS_CODES = new Set(["ENOENT", "ESRCH", "EACCES", "EPERM"]);
/** How many processes are read before the event loop gets a turn: about a millisecond. */
const PROCESSES_PER_BATCH = 100;
const INITIAL_READ_BUFFER_BYTES = 4096;
/** Reused by every read of a `/proc` file, which is decoded before the next one starts; grows to the longest file. */
let readBuffer = Buffer.allocUnsafe(INITIAL_READ_BUFFER_BYTES);

/** Pi's own arguments when `argv` runs Pi, `null` when it is no Pi process. */
export function piArgumentsOf(argv: readonly string[], piCommand: readonly string[]): string[] | null {
  const isRunByPiCommand = piCommand.length > 0 && piCommand.every((part, index) => argv[index] === part);
  if (isRunByPiCommand) return argv.slice(piCommand.length);
  const isProgramPi = argv.length > 0 && basename(argv[0]!) === PI_PROGRAM_NAME;
  return isProgramPi ? argv.slice(1) : null;
}

/** The Pi process outside the service that holds `session`, `null` when none does. */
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

/** How argv names a session: a file path, a full or partial id (`--session`), or a full id (`--session-id`). */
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

/** The running Pi processes from `/proc` (`processDirectory`), then those of their ancestors that run no Pi. */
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

/** `processes` and every ancestor `read` still finds; a chain ends at an ancestor that vanished. */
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

/** Whether a process that runs no Pi is of interest: only as an ancestor. */
type ReadScope = "pi only" | "any";

/** The process in `directory`; `null` when it vanished, is not readable or is outside `scope`. */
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

/** The whole text of a `/proc` file. Its size is not known ahead: a read that leaves room in the buffer reached the end. */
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
