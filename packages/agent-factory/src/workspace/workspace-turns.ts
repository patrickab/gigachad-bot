/**
 * Who works in a workspace right now, so that nothing syncs, lands or releases its worktree under a running agent.
 * - An agent session announces itself (`announceSession`) and holds a turn lock from its run's start to its end
 *   (`beginTurn`, `endTurn`); a lock whose process died counts as none
 * - `beginTurn` takes the record's lock, which every sync holds: a turn starting meanwhile waits for the sync to end
 * - A landing and a release start only while no turn runs (`requireNoTurn`, under the same lock); from a landing's start
 *   until the folder is freed `beginTurn` refuses, so exactly one of the two comes first
 * - Only an announced workspace is synced from outside its session: of an agent that announces no turns nobody could
 *   tell whether it runs
 * - `workspaces.ts` imports `requireNoTurn` from here and this module its record store: neither calls the other on load
 */
import { mkdir, readdir } from "node:fs/promises";
import { join } from "node:path";
import { lockFile, lockHeld, unlockFile } from "../base/lock.ts";
import { FactoryError, ifMissing, short } from "../base/util.ts";
import { listFolderHolders, updateWorkspace, withWorkspace, workspacesDir, type WorkspaceRecord } from "./workspaces.ts";

const turnsDir = (id: string): string => join(workspacesDir(), `${id}.turns`);
const turnLockPath = (id: string, session: string): string => join(turnsDir(id), `${encodeURIComponent(session)}.lock`);

/** The workspace whose worktree is `root`, also a landed one whose folder is not freed yet; undefined when it is none. */
export async function workspaceOfRoot(root: string): Promise<WorkspaceRecord | undefined> {
  return (await listFolderHolders()).find((record) => record.path === root);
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

/** Whether a session other than `session` (null: any) is in a turn; read under the record's lock. */
export async function isTurnRunning(id: string, session: string | null): Promise<boolean> {
  const names = (await ifMissing(readdir(turnsDir(id)), [])).filter((name) => name.endsWith(".lock"));
  const own = session === null ? null : `${encodeURIComponent(session)}.lock`;
  const held = await Promise.all(names.filter((name) => name !== own).map((name) => lockHeld(join(turnsDir(id), name))));
  return held.includes(true);
}

/** Refuses as `busy` while any session, the caller's own included, is in a turn; called under the record's lock. */
export async function requireNoTurn(id: string): Promise<void> {
  if (await isTurnRunning(id, null)) throw new FactoryError("busy", `an agent works in workspace ${short(id)}: try again once its turn ended`);
}
