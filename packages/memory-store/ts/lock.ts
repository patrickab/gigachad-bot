/**
 * Pid locks: a lock file is held by one running process at a time, and the lock a dead process left is taken over by
 * the next taker. Linux only (`/proc`).
 */
import { link, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { ifMissing, isBusy, MemoryStoreError, writeAtomic } from "./util.ts";

const RETRY_INTERVAL_MS = 20;
const LINK_ATTEMPTS = 2;
const TAKEOVER_SUFFIX = ".takeover";

async function lockOwner(pid: number): Promise<string> {
  return `${pid} ${(await procStart(pid)) ?? "0"}\n`;
}

/** States of `/proc/<pid>/stat` in which a process has ended and only waits for its parent to collect it. */
const ENDED_STATES = ["Z", "X"];

/** Start time of the running process `pid`, null when it does not run. */
export async function procStart(pid: number): Promise<string | null> {
  try {
    const stat = await readFile(`/proc/${pid}/stat`, "utf8");
    // The fields after the name in parentheses (which may hold spaces): the state first, start time is the 20th.
    const fields = stat.slice(stat.lastIndexOf(")") + 2).split(" ");
    const hasEnded = ENDED_STATES.includes(fields[0]!);
    return hasEnded ? null : (fields[19] ?? null);
  } catch {
    return null;
  }
}

/** Whether `pid` still is the process that started at `start`: a reused pid is not. */
export async function procAlive(pid: number, start: string): Promise<boolean> {
  return (await procStart(pid)) === start;
}

function parseHolder(text: string): { pid: number; start: string } | null {
  const [pidText = "", start = ""] = text.trim().split(" ");
  const pid = Number(pidText);
  return Number.isInteger(pid) && pid > 0 ? { pid, start } : null;
}

async function isHolderAlive(text: string): Promise<boolean> {
  const holder = parseHolder(text);
  return holder !== null && procAlive(holder.pid, holder.start);
}

/** The pid the lock file names, running or not; null for a missing, unreadable or broken file. */
export async function lockHolderPid(path: string): Promise<number | null> {
  const text = await readFile(path, "utf8").catch(() => "");
  return parseHolder(text)?.pid ?? null;
}

/** Whether the lock file's holder still runs; false for a missing, empty or unreadable file. */
export async function lockHeld(path: string): Promise<boolean> {
  const text = await readFile(path, "utf8").catch(() => "");
  return isHolderAlive(text);
}

async function lockState(path: string): Promise<"missing" | "held" | "stale"> {
  const text = await ifMissing(readFile(path, "utf8"), null);
  if (text === null) return "missing";
  return (await isHolderAlive(text)) ? "held" : "stale";
}

/** Removes a stale lock; false while a live holder has `path` or another taker is removing it. */
async function clearStaleLock(path: string): Promise<boolean> {
  const state = await lockState(path);
  if (state !== "stale") return state === "missing";
  const takeoverPath = `${path}${TAKEOVER_SUFFIX}`;
  try {
    await lockFile(takeoverPath, `${path} is being taken over`);
  } catch (error) {
    if (isBusy(error)) return false;
    throw error;
  }
  try {
    // Read again: another taker may hold it by now, and removing a live lock would give two holders.
    const currentState = await lockState(path);
    if (currentState === "stale") await rm(path, { force: true });
    return currentState !== "held";
  } finally {
    await unlockFile(takeoverPath);
  }
}

/** Takes the lock file `path` for this process; throws MemoryStoreError("busy", busy) while a live process holds it. */
export async function lockFile(path: string, busy: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  // Written in full first, then linked: `link` fails on an existing lock, and no reader sees a half-written one.
  const temp = `${path}.${process.pid}.${crypto.randomUUID()}.tmp`;
  await writeFile(temp, await lockOwner(process.pid), "utf8");
  try {
    for (let attempt = 0; attempt < LINK_ATTEMPTS; attempt += 1) {
      try {
        await link(temp, path);
        return;
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
      }
      if (!(await clearStaleLock(path))) break;
    }
  } finally {
    await rm(temp, { force: true });
  }
  throw new MemoryStoreError("busy", busy);
}

/** Removes the lock file `path`; does nothing unless this process holds it. */
export async function unlockFile(path: string): Promise<void> {
  if ((await lockHolderPid(path)) === process.pid) await rm(path, { force: true });
}

/** Passes the lock file `path` to the running process `pid`; does nothing unless this process holds it. */
export async function handLockFile(path: string, pid: number): Promise<void> {
  if ((await lockHolderPid(path)) === process.pid) await writeAtomic(path, await lockOwner(pid));
}

// A lock file tells processes apart, not callers, so the callers of this process take turns here.
const turnQueues = new Map<string, Promise<void>>();

/** Resolves when `ahead` does; rejects with busy when `signal` aborts first. */
function waitTurn(ahead: Promise<void>, busy: string, signal?: AbortSignal): Promise<void> {
  if (signal === undefined) return ahead;
  if (signal.aborted) return Promise.reject(new MemoryStoreError("busy", busy));
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(new MemoryStoreError("busy", busy));
    signal.addEventListener("abort", onAbort, { once: true });
    ahead.then(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    });
  });
}

/** `lockFile`, retried while busy until `deadline` or an abort of `signal`. */
async function waitForLockFile(path: string, busy: string, deadline: number, signal?: AbortSignal): Promise<void> {
  for (;;) {
    try {
      await lockFile(path, busy);
      return;
    } catch (error) {
      if (!isBusy(error) || Date.now() > deadline || signal?.aborted) throw error;
      await Bun.sleep(RETRY_INTERVAL_MS);
    }
  }
}

/**
 * Runs `act` holding the lock file `path`, after this process's earlier callers on it.
 * - Throws busy when another process still holds it `waitMs` after the caller's turn came
 * - An aborted `signal` ends the wait with busy; it never stops a running `act`
 */
export async function withLock<T>(
  path: string,
  busy: string,
  waitMs: number,
  act: () => Promise<T>,
  signal?: AbortSignal,
): Promise<T> {
  const ahead = turnQueues.get(path);
  let endTurn!: () => void;
  const turnEnded = new Promise<void>((resolve) => { endTurn = resolve; });
  // The callers behind wait for the ones ahead too: an aborted caller ends its turn early but keeps the order.
  const queueEnd = (ahead ?? Promise.resolve()).then(() => turnEnded);
  turnQueues.set(path, queueEnd);
  queueEnd.then(() => {
    if (turnQueues.get(path) === queueEnd) turnQueues.delete(path);
  });
  try {
    if (ahead !== undefined) await waitTurn(ahead, busy, signal);
    await waitForLockFile(path, busy, Date.now() + waitMs, signal);
    try {
      return await act();
    } finally {
      await unlockFile(path);
    }
  } finally {
    endTurn();
  }
}
