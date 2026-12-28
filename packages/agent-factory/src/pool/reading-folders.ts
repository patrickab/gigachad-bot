/**
 * The pool of reading folders: where the roles that only read work (planner, orchestrator, architect, scout,
 * reviewer, committer), so that they never wait for or take a coder's pi-slot.
 * - A folder is bare: a detached worktree `read-<n>` at the asked commit with the `.deps/` links, nothing installed
 * - Lease, reuse, eviction and shrinking are those of `pi-slots.ts` (`leaseFolder`), over a state, cap and queue of its
 *   own under `<factory home>/reading-folders/`
 * - Nothing a dead holder left is saved: whatever lies in a folder is discarded at its next lease
 * - The cap follows the machine's memory, unless `FACTORY_READING_FOLDERS` overrides it
 */
import { totalmem } from "node:os";
import { leaseFolder, lookFolders, type FolderPool, type FolderRequest, type PiSlotsLook, type SlotLease } from "./pi-slots.ts";
import { prepareBareFolder } from "./pi-slots-folder.ts";

const GIB = 2 ** 30;
/** Largest first: a machine gets the size of the first memory bound it reaches. */
const CAP_BY_MEMORY = [
  { fromBytes: 48 * GIB, size: 60 },
  { fromBytes: 24 * GIB, size: 20 },
];
const SMALLEST_CAP = 4;

/** The machine-wide number of reading folders: `FACTORY_READING_FOLDERS` when a positive integer, else by memory. */
export function readingFolderCap(env: Record<string, string | undefined>, memoryBytes: number): number {
  const override = env.FACTORY_READING_FOLDERS?.trim() ?? "";
  if (/^\d+$/.test(override) && Number(override) > 0) return Number(override);
  return CAP_BY_MEMORY.find(({ fromBytes }) => memoryBytes >= fromBytes)?.size ?? SMALLEST_CAP;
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
export async function acquireReadingFolder(input: Omit<FolderRequest, "checkout" | "saveDeadHolderWork"> & { commit: string }): Promise<SlotLease | null> {
  const { commit, ...request } = input;
  return await leaseFolder(READING_FOLDERS, { ...request, checkout: { commit }, saveDeadHolderWork: discardDeadHolderWork });
}

/** The pool as it is, read without a lock: the shape of `lookPiSlots`. */
export async function lookReadingFolders(): Promise<PiSlotsLook> {
  return await lookFolders(READING_FOLDERS);
}
