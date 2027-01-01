/**
 * Who works in a workspace right now, so that nothing syncs, lands or releases its worktree under a running agent.
 * - An agent session announces itself (`announceSession`) and holds a turn lock from its run's start to its end
 *   (`beginTurn`, `endTurn`); a lock whose process died counts as none
 * - `beginTurn` takes the record's lock, which every sync holds: a turn starting meanwhile waits for the sync to end
 * - A landing and a release start only while no turn runs (`requireNoTurn` of `workspaces.ts`, under the same lock);
 *   from a landing's start until the folder is freed `beginTurn` refuses, so exactly one of the two comes first
 * - Only an announced workspace is synced from outside its session: of an agent that announces no turns nobody could
 *   tell whether it runs
 * - `workspaces.ts` reads the locks this module writes: its release asks for them
 * - Every agent session in a worktree loads this module while it starts: it imports the records alone (`workspace-records.ts`),
 *   never `workspaces.ts`, which brings most of the factory with it
 */
import { mkdir } from "node:fs/promises";
import { lockFile, unlockFile } from "../base/lock.ts";
import { FactoryError, short } from "../base/util.ts";
import { listFolderHolders, turnLockPath, turnsDir, updateWorkspace, withWorkspace, type WorkspaceRecord } from "./workspace-records.ts";

/**
 * The workspace whose worktree is `root`, also a landed one whose folder is not freed yet; undefined when it is none.
 * A release cut short after the unpin leaves a record on a slot another workspace then gets: one that has not landed comes
 * first, and among those the one the slot is pinned to.
 */
export async function workspaceOfRoot(root: string): Promise<WorkspaceRecord | undefined> {
  const holders = (await listFolderHolders()).filter((record) => record.path === root);
  const unlanded = holders.filter((record) => record.state !== "landed");
  if (unlanded.length <= 1) return unlanded[0] ?? holders[0];
  // Imported only for this rare case: the pool loads much of the factory.
  const { pinnedSlot } = await import("../pool/pi-slots.ts");
  const slots = await Promise.all(unlanded.map(({ id }) => pinnedSlot({ kind: "workspace", id })));
  const pinHolder = unlanded.find((_, index) => slots[index]?.dir === root);
  return pinHolder ?? unlanded[0];
}

/** From now on the sessions working in the workspace announce their turns. */
export async function announceSession(record: WorkspaceRecord): Promise<void> {
  if (record.announcesTurns !== true) await updateWorkspace(record.id, (current) => ({ ...current, announcesTurns: true }));
}

/** Marks `session`'s turn as running, once no sync runs; `refused` from the workspace's landing on until that failed. */
export async function beginTurn(id: string, session: string): Promise<void> {
  await withWorkspace(id, async ({ state, path }) => {
    const isLanding = state === "landing" || state === "landed";
    if (isLanding || path === null) throw new FactoryError("refused", `workspace ${short(id)} is ${state}: no turn begins in its worktree`);
    await mkdir(turnsDir(id), { recursive: true });
    await lockFile(turnLockPath(id, session), `session ${session} already works in the workspace`);
  });
}

export async function endTurn(id: string, session: string): Promise<void> {
  await unlockFile(turnLockPath(id, session));
}
