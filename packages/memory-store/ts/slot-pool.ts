/**
 * A slot queue that processes share through a folder: takers wait their turn, priority first, then first in first out,
 * and a slot whose holder died is free again. Releases of different age use one folder at once, so its layout stays
 * compatible.
 */
import { mkdir, readdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { lockFile, lockHeld, procAlive, procStart, unlockFile, withLock } from "./lock.ts";
import { isBusy } from "./util.ts";

/** A taker that waits in the queue. */
export interface Waiter<Owner> {
  name: string;
  owner: Owner;
  pid: number;
  parentPid: number;
  priority: boolean;
  at: number;
}

export interface TakeOptions<Taken> {
  /** Under `pool.lock`: what the taker gets now, null when it must wait. */
  choose: () => Promise<Taken | null>;
  /** Turns true to end the wait: `take` answers null. */
  stop: () => boolean;
  /** The taker's own work instead of sleeping `pollMs` between looks; true ends the wait as `stop` does. */
  wait?: () => Promise<boolean>;
  /** Chooses at once and throws when nothing is free: parents waiting for queued children could deadlock. */
  child?: boolean;
  priority?: boolean;
}

export interface Pool<Owner> {
  dir: string;
  size: number;
  /**
   * What `choose` gave once this taker's turn came; null when `stop` or `wait` ended the wait. The taker shows as
   * waiting only after a first try got nothing.
   */
  take<Taken>(owner: Owner, options: TakeOptions<Taken>): Promise<Taken | null>;
  /** The queue as it is: priority takers first, then oldest first. */
  look(): Promise<Waiter<Owner>[]>;
  withLock<T>(run: () => Promise<T>): Promise<T>;
  /** Holds the first free of the numbered slots in `order` (default 1 to `size`): its number, null when all are held. */
  holdFree(order?: readonly number[]): Promise<number | null>;
  release(slot: number): Promise<void>;
  isHeld(slot: number): Promise<boolean>;
}

/** Longer than any step held under `pool.lock`, the eviction of a folder included. */
const POOL_LOCK_WAIT_MS = 60_000;

/** Takes the pid lock `path` unless a live process holds it; true when taken. */
export async function tryHold(path: string): Promise<boolean> {
  try {
    await lockFile(path, `${path} is held`);
    return true;
  } catch (error) {
    if (isBusy(error)) return false;
    throw error;
  }
}

/** What a marker file holds; its name tells who waits. */
type Marker<Owner> = Pick<Waiter<Owner>, "owner" | "priority" | "at">;

/** A marker still being written, named like it; other temp files of the pool folder do not match. */
const MARKER_DRAFT = /^\d+-.*\.tmp$/;

/** Whether the taker that wrote the marker or draft `name` still runs. */
function isTakerAlive(name: string): Promise<boolean> {
  const [pid = "", start = ""] = name.split("-");
  return procAlive(Number(pid), start);
}

/** Null for a marker not yet whole: older releases write theirs in place. */
function parseMarker<Owner>(text: string): Marker<Owner> | null {
  try {
    return JSON.parse(text) as Marker<Owner>;
  } catch {
    return null;
  }
}

export function pool<Owner>({ dir, size, pollMs }: { dir: string; size: number; pollMs: number }): Pool<Owner> {
  const waitingDir = join(dir, "waiting");
  const holdPath = (slot: number): string => join(dir, String(slot), "hold");
  const withPoolLock = <T>(run: () => Promise<T>): Promise<T> => withLock(join(dir, "pool.lock"), `the pool ${dir} is busy`, POOL_LOCK_WAIT_MS, run);

  const removeDeadDrafts = async (): Promise<void> => {
    for (const name of await readdir(dir).catch(() => [] as string[])) {
      if (MARKER_DRAFT.test(name) && !(await isTakerAlive(name))) await rm(join(dir, name), { force: true });
    }
  };

  const look = async (): Promise<Waiter<Owner>[]> => {
    await removeDeadDrafts();
    const waiters: Waiter<Owner>[] = [];
    for (const name of await readdir(waitingDir).catch(() => [] as string[])) {
      if (!(await isTakerAlive(name))) {
        await rm(join(waitingDir, name), { force: true });
        continue;
      }
      const [pid = "", , parentPid = ""] = name.split("-");
      const marker = parseMarker<Owner>(await readFile(join(waitingDir, name), "utf8").catch(() => ""));
      if (marker === null) continue;
      waiters.push({ name, pid: Number(pid), parentPid: Number(parentPid), ...marker });
    }
    return waiters.sort((a, b) => Number(b.priority) - Number(a.priority) || a.at - b.at || a.name.localeCompare(b.name));
  };

  const writeMarker = async (owner: Owner, priority: boolean): Promise<string> => {
    const start = await procStart(process.pid);
    if (start === null) throw new Error(`cannot read the start time of process ${process.pid}`);
    const name = `${process.pid}-${start}-${process.ppid}-${crypto.randomUUID()}`;
    // Written outside `waiting/` and renamed in: every release parses the files there, so a marker appears whole.
    const draft = join(dir, `${name}.tmp`);
    await writeFile(draft, JSON.stringify({ owner, priority, at: Date.now() }), "utf8");
    await rename(draft, join(waitingDir, name));
    return name;
  };

  const take = async <Taken>(owner: Owner, { choose, stop, wait, child = false, priority = false }: TakeOptions<Taken>): Promise<Taken | null> => {
    await mkdir(waitingDir, { recursive: true });
    if (child) {
      const taken = await withPoolLock(choose);
      if (taken === null) throw new Error(`a child found nothing free in the pool ${dir}`);
      return taken;
    }
    let marker: string | null = null;
    try {
      for (;;) {
        const queue = await look();
        const isOurTurn = queue.length === 0 || queue[0]?.name === marker;
        const taken = isOurTurn ? await withPoolLock(choose) : null;
        if (taken !== null) return taken;
        if (stop()) return null;
        if (marker === null) marker = await writeMarker(owner, priority);
        else if (wait === undefined) await Bun.sleep(pollMs);
        else if (await wait()) return null;
      }
    } finally {
      if (marker !== null) await rm(join(waitingDir, marker), { force: true });
    }
  };

  const holdFree = async (order: readonly number[] = Array.from({ length: size }, (_, index) => index + 1)): Promise<number | null> => {
    for (const slot of order) if (await tryHold(holdPath(slot))) return slot;
    return null;
  };

  return {
    dir,
    size,
    take,
    look,
    withLock: withPoolLock,
    holdFree,
    release: (slot) => unlockFile(holdPath(slot)),
    isHeld: (slot) => lockHeld(holdPath(slot)),
  };
}
