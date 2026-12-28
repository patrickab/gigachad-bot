/**
 * The registry side of the pi-slot pool: which pi-slot folders exist, who holds each, the machine-wide cap and the queue.
 * - Its mechanics serve every `FolderPool`: the pi-slots here and the reading folders of `reading-folders.ts`, each with
 *   its own state, cap and queue, through `leaseFolder` and `lookFolders`. Only pi-slots are pinned
 * - The queue, `pool.lock` and the pid-lock holds are `memory-store/slot-pool`'s; this module keeps the folders, the cap, LRU and eviction
 * - State under `<factory home>/<stateDirName>/` (`pi-slots/`): per slot `<key>/` (`slot.json`, the `lease` pid lock),
 *   besides the pool's `pool.lock` (every choice and eviction) and `waiting/`
 * - Only a missing record or state folder means there is no slot; any other failed read of a record fails the call,
 *   naming the file, so that a slot's folder is never taken for new
 * - A child (an agent its slot-holding parent waits for) never queues and, when every slot is held, gets a new slot
 *   above the cap
 * - The cap is `agentSlots` of the machine file (package `machine-settings`); an invalid file fails every use of the pool
 * - The queue is first come, first served
 * - A pin never consults the queue: it may take a just-freed slot ahead of acquirers already queued
 * - A release that leaves more slots than the cap and nobody queued removes the freed slot, back down to the cap
 * - Before a slot's folder is reset or removed, the work its dead holder left is saved by the acquirer's
 *   `saveDeadHolderWork` (a task's: `saveDeadTaskWork` of `task/prepare-branch.ts`, which commits it on the task's branch, or
 *   keeps it under a ref when the checkout is not ready or the task has no entry), so every acquirer of a pi-slot passes it
 * - A save that fails keeps the folder, its work and its dead holder in `slot.json` and fails the acquire, naming the
 *   folder; the next lease of the slot saves again. A preparation that fails after the save removes the slot
 * - A holder that could not save its own work gives the lease up with `releaseWithUnsavedWork`: the slot is then a dead
 *   holder's, also above the cap
 * - A new slot's state is written before its folder, so the folders never pass the cap; folders are prepared and removed
 *   only by `pi-slots-folder.ts`, preparation runs outside `pool.lock` while the lease is held
 * - A pin (`pinSlot`) holds a slot for its owner without a living process: `pinned` in `slot.json`, its lease lock
 *   freed. A pinned slot counts in the cap but is never chosen, evicted, reset, removed or saved as a dead holder's;
 *   it is written and its lease unlocked under `pool.lock`, since a chooser reads the states before it takes a lease.
 *   `pinned` without an owner is no pin: nobody could unpin it, so the slot is free
 * - Freeing a slot frees the apps its agent claimed (`app-claims.ts`); a failure there is logged, the slot is freed
 */
import { createHash } from "node:crypto";
import { readdir, readFile, rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import { machineSettings } from "machine-settings";
import { releaseApps } from "./app-claims.ts";
import { git, worktreePath } from "../base/git.ts";
import { lockHeld, unlockFile } from "../base/lock.ts";
import { prepareSlotFolder, removeSlotFolder, type SlotCheckout, type SlotDependencies } from "./pi-slots-folder.ts";
import { pool, tryHold, type Pool } from "memory-store/slot-pool";
import { runCommand } from "../base/run.ts";
import { factoryHome, repoDirName } from "../base/home.ts";
import { errorText, FactoryError, ifMissing, writeAtomic } from "../base/util.ts";

export interface PiSlot {
  id: string;
  repo: string;
  dir: string;
}

export interface SlotOwner {
  kind: "task" | "wave" | "plan" | "scout" | "workspace" | "planner";
  id: string;
}

export interface SlotLease {
  slot: PiSlot;
  owner: SlotOwner;
  release(): Promise<void>;
  /**
   * Gives the lease up as a dead holder leaves it: `owner` stays named, so the next lease runs its `saveDeadHolderWork`
   * before it resets the folder, and keeps the folder when that throws.
   */
  releaseWithUnsavedWork(): Promise<void>;
}

/** Saves what `deadHolder`, which gave up `slot` without `release`, left in its folder; throws to keep the folder. */
export type SaveDeadHolderWork = (slot: PiSlot, deadHolder: SlotOwner) => Promise<void>;

export interface PiSlotsLook {
  cap: number;
  slots: { slot: PiSlot; owner: SlotOwner | null; lastUsedAt: string }[];
  waiting: SlotOwner[];
}

/** `slot.json`: the slot and its last owner; the owner holds it while its lease is held or while it is `pinned`. */
interface SlotState {
  id: string;
  repo: string;
  dir: string;
  owner: SlotOwner | null;
  lastUsedAt: string;
  pinned?: boolean;
}

/** What one pool of leased worktree folders has of its own. */
export interface FolderPool {
  /** Its state directory under the factory home. */
  stateDirName: string;
  /** Its folders are the worktrees `<folderPrefix>-<n>` of their repository. */
  folderPrefix: string;
  /** How many folders it keeps on the machine; read at each use, since the machine file or the environment may change between calls. */
  cap: () => number;
  /** Brings a leased folder to its checkout. */
  prepareFolder: typeof prepareSlotFolder;
}

/** What a lease asks for; `acquireSlot` explains the fields. */
export interface FolderRequest {
  repo: string;
  checkout: SlotCheckout;
  dependencies?: SlotDependencies;
  owner: SlotOwner;
  prefer?: string;
  child?: boolean;
  stop: () => boolean;
  saveDeadHolderWork: SaveDeadHolderWork;
}

const SLOT_KEY_LENGTH = 12;
const POLL_MS = 1000;

const PI_SLOTS: FolderPool = {
  stateDirName: "pi-slots",
  folderPrefix: "slot",
  cap: () => machineSettings().agentSlots,
  prepareFolder: prepareSlotFolder,
};

const poolDir = (folders: FolderPool): string => join(factoryHome(), folders.stateDirName);
/** Read at each use: the factory home and the cap may change between calls. */
const queueOf = (folders: FolderPool): Pool<SlotOwner> => pool<SlotOwner>({ dir: poolDir(folders), size: folders.cap(), pollMs: POLL_MS });
const stateDir = (folders: FolderPool, id: string): string =>
  join(poolDir(folders), createHash("sha1").update(id).digest("hex").slice(0, SLOT_KEY_LENGTH));
const stateFile = (folders: FolderPool, id: string): string => join(stateDir(folders, id), "slot.json");
const leaseLock = (folders: FolderPool, id: string): string => join(stateDir(folders, id), "lease");

function piSlot(folders: FolderPool, state: SlotState): PiSlot {
  return { id: state.id, repo: state.repo, dir: state.dir };
}

const isPinned = (state: SlotState): boolean => state.pinned === true && state.owner !== null;
const isPinnedTo = (state: SlotState, owner: SlotOwner): boolean =>
  isPinned(state) && state.owner?.kind === owner.kind && state.owner.id === owner.id;

/** The slot recorded in `file`; null when the record is missing. */
async function readState(file: string): Promise<SlotState | null> {
  try {
    const text = await ifMissing(readFile(file, "utf8"), null);
    return text === null ? null : (JSON.parse(text) as SlotState);
  } catch (error) {
    throw new FactoryError("failed", `the slot record ${file} could not be read: ${errorText(error)}`);
  }
}

async function readStates(folders: FolderPool): Promise<SlotState[]> {
  const dir = poolDir(folders);
  const entries = await ifMissing(readdir(dir, { withFileTypes: true }), []);
  const slotKeys = entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name);
  const states = await Promise.all(slotKeys.map((key) => readState(join(dir, key, "slot.json"))));
  return states.filter((state) => state !== null);
}

/** A slot this process just leased, with the owner that gave it up without `release` (null: it was free). */
interface Leased {
  state: SlotState;
  deadHolder: SlotOwner | null;
}

/** Hands the work of `deadHolder` (null: nothing to save) to `save`; a failure names the folder, which the caller must keep. */
async function saveDeadHolderWork(folders: FolderPool, save: SaveDeadHolderWork, state: SlotState, deadHolder: SlotOwner | null): Promise<void> {
  if (deadHolder === null) return;
  try {
    await save(piSlot(folders, state), deadHolder);
  } catch (error) {
    throw new FactoryError("failed", `the folder ${state.dir} is kept, the work its dead holder left could not be saved: ${errorText(error)}`);
  }
}

const takeLease = (folders: FolderPool, id: string): Promise<boolean> => tryHold(leaseLock(folders, id));

/**
 * A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when
 * `stop()` turned true while queued. A `child` never queues, so it never gets null. `prefer`: the folder of the slot
 * to take while free. `saveDeadHolderWork` runs on every slot whose holder died, also on one evicted for this lease.
 * `dependencies`: the links the folder's `.deps/` holds (absent: none).
 */
export async function acquireSlot(input: FolderRequest): Promise<SlotLease | null> {
  return await leaseFolder(PI_SLOTS, input);
}

/** `acquireSlot` for any pool of folders. */
export async function leaseFolder(folders: FolderPool, input: FolderRequest): Promise<SlotLease | null> {
  const repo = resolve(input.repo);
  const isChild = input.child ?? false;
  const queue = queueOf(folders);
  const choose = (): Promise<Leased | null> => chooseSlot(folders, queue.size, repo, input, isChild);
  const leased = await queue.take(input.owner, { choose, stop: input.stop, child: isChild });
  return leased === null ? null : await prepareLeased(folders, leased, input);
}

/** Leases a slot of `repo` at `checkout` at once and pins it to `owner`; null when no slot is free or evictable within the cap (never queues, never above the cap). */
export async function pinSlot(input: {
  repo: string;
  checkout: SlotCheckout;
  dependencies?: SlotDependencies;
  owner: SlotOwner;
  saveDeadHolderWork: SaveDeadHolderWork;
}): Promise<PiSlot | null> {
  const slots = queueOf(PI_SLOTS);
  const leased = await slots.withLock(() => chooseSlot(PI_SLOTS, slots.size, resolve(input.repo), input, false));
  if (leased === null) return null;
  const { slot } = await prepareLeased(PI_SLOTS, leased, input);
  await slots.withLock(async () => {
    await writeAtomic(stateFile(PI_SLOTS, slot.id), JSON.stringify({ ...leased.state, pinned: true }));
    await unlockFile(leaseLock(PI_SLOTS, slot.id));
  });
  return slot;
}

/** The slot pinned to `owner`; null when none. */
export async function pinnedSlot(owner: SlotOwner): Promise<PiSlot | null> {
  const state = (await readStates(PI_SLOTS)).find((candidate) => isPinnedTo(candidate, owner));
  return state === undefined ? null : piSlot(PI_SLOTS, state);
}

/** Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap); nothing when none is pinned. */
export async function unpinSlot(owner: SlotOwner): Promise<void> {
  const state = (await readStates(PI_SLOTS)).find((candidate) => isPinnedTo(candidate, owner));
  if (state !== undefined) await freeSlot(PI_SLOTS, state);
}

/**
 * Under `pool.lock`: the slot this owner leases now (its lease taken, `slot.json` written), or null when it must queue.
 * A child gets a new slot above the cap instead of null.
 */
async function chooseSlot(
  folders: FolderPool,
  cap: number,
  repo: string,
  { owner, prefer, saveDeadHolderWork: save }: { owner: SlotOwner; prefer?: string; saveDeadHolderWork: SaveDeadHolderWork },
  isChild: boolean,
): Promise<Leased | null> {
  const states = await readStates(folders);
  const ofRepo = states.filter((state) => state.repo === repo);
  const unpinnedOfRepo = ofRepo.filter((state) => !isPinned(state));
  const preferred = unpinnedOfRepo.filter((state) => state.dir === prefer);
  for (const state of [...preferred, ...unpinnedOfRepo]) {
    if (await takeLease(folders, state.id)) return { state: await writeLeased(folders, state, owner), deadHolder: state.owner };
  }
  if (states.length >= cap) {
    const evicted = await evictLeastRecentlyUsed(folders, states, save);
    if (!evicted && !isChild) return null;
  }
  const state = newSlotState(folders, repo, ofRepo);
  if (!(await takeLease(folders, state.id))) throw new Error(`the new folder ${state.id} is leased already`);
  return { state: await writeLeased(folders, state, owner), deadHolder: null };
}

function newSlotState(folders: FolderPool, repo: string, ofRepo: SlotState[]): SlotState {
  const taken = new Set(ofRepo.map((state) => Number(state.id.slice(state.id.lastIndexOf("-") + 1))));
  let number = 1;
  while (taken.has(number)) number += 1;
  const name = `${folders.folderPrefix}-${number}`;
  return { id: `${repoDirName(repo)}/${name}`, repo, dir: worktreePath(repo, name), owner: null, lastUsedAt: new Date().toISOString() };
}

/** Writes the slot as leased by `owner`, without the pin a state may still carry: only `pinSlot` sets one. */
async function writeLeased(folders: FolderPool, state: SlotState, owner: SlotOwner): Promise<SlotState> {
  const leased = { ...state, owner, lastUsedAt: new Date().toISOString(), pinned: false };
  await writeAtomic(stateFile(folders, state.id), JSON.stringify(leased));
  return leased;
}

/** Evicts the least recently used free slot of any repository: whether one was free. */
async function evictLeastRecentlyUsed(folders: FolderPool, states: SlotState[], save: SaveDeadHolderWork): Promise<boolean> {
  const oldestFirst = states.filter((state) => !isPinned(state)).sort((a, b) => a.lastUsedAt.localeCompare(b.lastUsedAt));
  for (const state of oldestFirst) {
    if (!(await takeLease(folders, state.id))) continue;
    try {
      await saveDeadHolderWork(folders, save, state, state.owner);
    } catch (error) {
      await unlockFile(leaseLock(folders, state.id));
      throw error;
    }
    await removeSlot(folders, state);
    return true;
  }
  return false;
}

/** Frees the apps a dead holder left, removes the slot's folder, then its state (and so the lease this process holds). */
async function removeSlot(folders: FolderPool, state: SlotState): Promise<void> {
  await freeApps(state);
  await removeSlotFolder(state.repo, state.dir);
  await rm(stateDir(folders, state.id), { recursive: true, force: true });
}

/** Gives the leased slot up in the name of `deadHolder`, whose work is still in its folder, so that the next lease saves it. */
async function returnToDeadHolder(folders: FolderPool, state: SlotState, deadHolder: SlotOwner | null): Promise<void> {
  // Under `pool.lock`: a chooser reads the states before it takes a lease.
  await queueOf(folders).withLock(async () => {
    await writeAtomic(stateFile(folders, state.id), JSON.stringify({ ...state, owner: deadHolder }));
    await unlockFile(leaseLock(folders, state.id));
  });
}

/**
 * Saves the dead holder's work, then prepares the leased slot's folder. A failed save keeps the slot as the dead holder
 * left it; a failed preparation removes the slot, so the next acquire starts from a new folder.
 */
async function prepareLeased(
  folders: FolderPool,
  { state, deadHolder }: Leased,
  { checkout, dependencies, owner, saveDeadHolderWork: save }: { checkout: SlotCheckout; dependencies?: SlotDependencies; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
): Promise<SlotLease> {
  try {
    await saveDeadHolderWork(folders, save, state, deadHolder);
  } catch (error) {
    await returnToDeadHolder(folders, state, deadHolder);
    throw error;
  }
  try {
    if (deadHolder !== null) await freeApps(state);
    await folders.prepareFolder(state.repo, state.dir, checkout, dependencies);
  } catch (error) {
    await queueOf(folders).withLock(() => removeSlot(folders, state));
    throw error;
  }
  let isReleased = false;
  const releaseOnce = (giveUp: () => Promise<void>) => async (): Promise<void> => {
    if (isReleased) return;
    isReleased = true;
    await giveUp();
  };
  return {
    slot: piSlot(folders, state),
    owner,
    release: releaseOnce(() => freeSlot(folders, state)),
    releaseWithUnsavedWork: releaseOnce(async () => {
      await freeApps(state);
      await returnToDeadHolder(folders, state, owner);
    }),
  };
}

/** Frees the apps claimed from the slot's folder. What stays claimed after a failure, the app pool takes back by itself. */
async function freeApps(state: SlotState): Promise<void> {
  await releaseApps(runCommand, state.dir).catch((error: unknown) => console.error(`folder ${state.id}: releasing its app failed: ${errorText(error)}`));
}

/** Detaches the slot's checkout, clears its owner and pin, unlocks its lease, then shrinks the pool to the cap. */
async function freeSlot(folders: FolderPool, state: SlotState): Promise<void> {
  await freeApps(state);
  try {
    try {
      await git(runCommand, state.dir, ["checkout", "--quiet", "--detach"]);
    } finally {
      try {
        const free: SlotState = { id: state.id, repo: state.repo, dir: state.dir, owner: null, lastUsedAt: new Date().toISOString() };
        await writeAtomic(stateFile(folders, state.id), JSON.stringify(free));
      } finally {
        await unlockFile(leaseLock(folders, state.id));
      }
    }
  } finally {
    const queue = queueOf(folders);
    await queue.withLock(() => shrinkToCap(folders, queue, state));
  }
}

/** Under `pool.lock`: removes the freed slot while the pool holds more slots than the cap and nobody is queued. */
async function shrinkToCap(folders: FolderPool, queue: Pool<SlotOwner>, state: SlotState): Promise<void> {
  const states = await readStates(folders);
  const isAboveCap = states.length > queue.size;
  const isPinnedSince = states.some((current) => current.id === state.id && isPinned(current));
  if (!isAboveCap || isPinnedSince || (await queue.look()).length > 0) return;
  if (await takeLease(folders, state.id)) await removeSlot(folders, state);
}

/** The pool as it is, read without a lock. */
export async function lookPiSlots(): Promise<PiSlotsLook> {
  return await lookFolders(PI_SLOTS);
}

/** `lookPiSlots` for any pool of folders. */
export async function lookFolders(folders: FolderPool): Promise<PiSlotsLook> {
  const states = await readStates(folders);
  const slots = await Promise.all(
    states.map(async (state) => {
      const isHeld = isPinned(state) || (await lockHeld(leaseLock(folders, state.id)));
      return { slot: piSlot(folders, state), owner: isHeld ? state.owner : null, lastUsedAt: state.lastUsedAt };
    }),
  );
  const queue = queueOf(folders);
  const waiting = (await queue.look()).map((waiter) => waiter.owner);
  return { cap: queue.size, slots, waiting };
}
