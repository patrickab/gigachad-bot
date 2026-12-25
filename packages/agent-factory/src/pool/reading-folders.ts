/**
 * The pool of reading folders: where the roles that only read work (orchestrator, architect, scout, reviewer,
 * committer), so that they never wait for or take a coder's pi-slot.
 * - A folder is bare: a detached worktree `read-<n>` at the asked commit with the `.deps/` links, nothing installed
 * - Lease, reuse, eviction and shrinking are those of `pi-slots.ts` (`leaseFolder`), over a state, cap and queue of its
 *   own under `<factory home>/reading-folders/`
 * - Nothing a dead holder left is saved: whatever lies in a folder is discarded at its next lease
 * - The cap follows the machine's memory, unless `FACTORY_READING_FOLDERS` overrides it
 */
import { totalmem } from "node:os";
import { leaseFolder, lookFolders, type FolderPool, type PiSlotsLook, type SlotLease, type SlotOwner } from "./pi-slots.ts";
import { prepareBareFolder, type SlotDependencies } from "./pi-slots-folder.ts";

/** Memory bounds and the size from each on, ascending from 0: a machine gets the size of the last bound it reaches. */
type MemoryLadder = readonly { fromBytes: number; size: number }[];

const GIB = 2 ** 30;
const CAP_BY_MEMORY: MemoryLadder = [
  { fromBytes: 0, size: 4 },
  { fromBytes: 24 * GIB, size: 20 },
  { fromBytes: 48 * GIB, size: 60 },
];

/** `override` (an env value) when a positive integer, else `fallback`. */
function poolSize(override: string | undefined, fallback: number): number {
  const text = override?.trim() ?? "";
  return /^\d+$/.test(text) && Number(text) > 0 ? Number(text) : fallback;
}

function sizeByMemory(memoryBytes: number, ladder: MemoryLadder): number {
  const reached = ladder.filter((step) => memoryBytes >= step.fromBytes).at(-1);
  if (reached === undefined) throw new Error(`the memory ladder ${JSON.stringify(ladder)} has no step for ${memoryBytes} bytes`);
  return reached.size;
}

/** The machine-wide number of reading folders: `FACTORY_READING_FOLDERS` when a positive integer, else by memory. */
export function readingFolderCap(env: Record<string, string | undefined>, memoryBytes: number): number {
  return poolSize(env.FACTORY_READING_FOLDERS, sizeByMemory(memoryBytes, CAP_BY_MEMORY));
}

const READING_FOLDERS: FolderPool = {
  stateDirName: "reading-folders",
  folderPrefix: "read",
  cap: () => readingFolderCap(process.env, totalmem()),
  prepareFolder: prepareBareFolder,
};

const discardDeadHolderWork = async (): Promise<void> => {};

/**
 * A lease on a reading folder of `repo` whose files are exactly `commit`; null when `stop()` turned true while queued.
 * A `child` never queues, so it never gets null. `prefer`: the folder to take while free.
 */
export async function acquireReadingFolder(input: {
  repo: string;
  commit: string;
  dependencies?: SlotDependencies;
  owner: SlotOwner;
  prefer?: string;
  child?: boolean;
  stop: () => boolean;
}): Promise<SlotLease | null> {
  const { commit, ...request } = input;
  return await leaseFolder(READING_FOLDERS, { ...request, checkout: { commit }, saveDeadHolderWork: discardDeadHolderWork });
}

/** The pool as it is, read without a lock: the shape of `lookPiSlots`. */
export async function lookReadingFolders(): Promise<PiSlotsLook> {
  return await lookFolders(READING_FOLDERS);
}
