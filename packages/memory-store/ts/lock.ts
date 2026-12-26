/**
 * Pid locks of the store and the logs: one writer process at a time per lock file. Linux only (`/proc`).
 * - A lock file holds `<pid> <start time>\n`; a holder that no longer runs leaves a stale lock the next `lockFile` takes over.
 *   Only this module writes and parses that text: others ask `lockHolderPid` and hand a lock over with `handLockFile`
 * - Takers of one stale lock take turns through a second lock file, `<path>.takeover`, held only while the stale one is
 *   removed. It is a lock like any other, so one a crashed taker left behind is taken over the same way
 * - The lock is per process, so `withLock` queues the callers of this process per path, in call order: two callers of
 *   one process would otherwise race, a waiter taking the file for stale in the instant its holder replaces it
 * - `waitMs` bounds only the wait on the lock file from the caller's turn; an abort ends a wait, never a running `act`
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

/** Start time of the running process `pid` (field 22 of /proc/<pid>/stat), null when it does not run. */
export async function procStart(pid: number): Promise<string | null> {
  try {
    const stat = await readFile(`/proc/${pid}/stat`, "utf8");
    // The fields after the name in parentheses (which may hold spaces), start time is the 20th of them.
    return stat.slice(stat.lastIndexOf(")") + 2).split(" ")[19] ?? null;
  } catch {
    return null;
  }
}

/** Liveness from `/proc`: the pid runs and its start time is `start`, which a reused pid never repeats. */
export async function procAlive(pid: number, start: string): Promise<boolean> {
  return (await procStart(pid)) === start;
}

/** The holder the lock text `<pid> <start time>` names; null when it names none. */
function parseHolder(text: string): { pid: number; start: string } | null {
  const [pidText = "", start = ""] = text.trim().split(" ");
  const pid = Number(pidText);
  return Number.isInteger(pid) && pid > 0 ? { pid, start } : null;
}

/** Whether the lock text names a running process. */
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

/**
 * Clears the way for another link attempt after one failed on the existing lock `path`; false while a live holder has
 * it or another taker is removing it.
 * - Only a file that exists and names no live holder is removed, and only under the takeover lock
 * - The file is read again under that lock: another taker may have replaced the stale lock since the first read, and
 *   removing its live one would give two holders. A lock still stale then stays so, as nobody else may remove it
 */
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

/** Removes the lock file `path` if this process's pid is the one written in it; otherwise does nothing. */
export async function unlockFile(path: string): Promise<void> {
  if ((await lockHolderPid(path)) === process.pid) await rm(path, { force: true });
}

/** Passes the lock file `path` to the running process `pid`; only while this process holds it. */
export async function handLockFile(path: string, pid: number): Promise<void> {
  if ((await lockHolderPid(path)) === process.pid) await writeAtomic(path, await lockOwner(pid));
}

/** Per lock path, the end of the turn of this process's last queued caller; dropped once that turn ends. */
const turnQueues = new Map<string, Promise<void>>();

/** Resolves when `ahead` settles; rejects with busy on an abort of `signal` before that. */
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

/** Takes the lock file `path`, retrying while busy until `deadline`, then rethrows busy; an aborted `signal` ends the wait. */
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
 * Runs `act` holding the lock file `path`, after this process's earlier callers on `path`.
 * - Retries a lock file held by another process up to `waitMs` from the caller's turn, then rethrows busy
 * - An aborted `signal` ends the wait in the queue or on the lock file with busy; `act` then never runs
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
