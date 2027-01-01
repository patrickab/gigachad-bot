/**
 * The records of the workspaces on disk and where their locks lie: read all or one, change one under its lock.
 * - One JSON record per workspace under `<factory home>/workspaces/`
 * - It loads nothing beyond `base/`: every agent session in a worktree loads it while it starts
 */
import type { FindingToSettle } from "agent-definitions/contracts";
import { mkdir, readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { WorkspaceState, WorkspaceView } from "../answers.ts";
import { factoryHome } from "../base/home.ts";
import { withLock } from "../base/lock.ts";
import { ifMissing, short, writeAtomic } from "../base/util.ts";

export type FullRun = NonNullable<WorkspaceView["fullRun"]>;

export interface WorkspaceRecord {
  id: string;
  /** The primary checkout. */
  repo: string;
  title: string;
  owner: string | null;
  branch: string;
  target: string;
  path: string | null;
  state: WorkspaceState;
  conflict: WorkspaceView["conflict"];
  /** Every file the set conflict held so far, resolved ones included. */
  conflictFiles?: string[];
  lastLand: WorkspaceView["lastLand"];
  review: WorkspaceView["review"];
  /** What `review` judges: the worktree's tree, open work included, the target's commit and their merge base; absent in a record of an older release. */
  reviewed?: { tree: string; target: string; base: string };
  /** The earlier findings the running review is given, kept for its resume; absent without any and once it ended. */
  earlierFindings?: FindingToSettle[];
  commitMessage?: WorkspaceView["commitMessage"];
  /** The changelog entry the workspace's agent wrote for its landing (`workspaces.changelog`). */
  changelog?: string;
  /** The engine thread that did the work: its landing asks it for the commit message (`workspaces.changelog`). */
  thread?: string;
  /** The last landing started runs no gates (`workspaces.land`); absent before one and in a record of an older release. */
  skipsGates?: boolean;
  /** Set from the start of a landing on; absent before and in a record of an older release. */
  fullRun?: FullRun | null;
  /** Its agents hold a lock while a turn runs (`workspace-turns.ts`); absent: nobody can tell, so only they sync it. */
  announcesTurns?: true;
  /** The commit the branch started on, taken over from the workspace it goes on with; absent in a record of an older release. */
  startCommit?: string;
  /** The branch's tip at the release: where its work is found once the branch was renamed; absent before. */
  releasedTip?: string;
  createdAt: string;
  /** What each agent the workspace caused cost, USD: `thread` for its answer to the landing's question; a record of an older release may name `committer`. */
  costs: { role: "thread" | "reviewer" | "committer"; usd: number; at: string }[];
}

export const workspacesDir = (): string => join(factoryHome(), "workspaces");
export const recordPath = (id: string): string => join(workspacesDir(), `${id}.json`);
const lockPath = (id: string): string => join(workspacesDir(), `${id}.lock`);
/** Holds one lock per session whose turn runs in the workspace. */
export const turnsDir = (id: string): string => join(workspacesDir(), `${id}.turns`);
export const turnLockPath = (id: string, session: string): string => join(turnsDir(id), `${encodeURIComponent(session)}.lock`);

/** The record `id` (exact) as it is now. */
export async function readRecord(id: string): Promise<WorkspaceRecord> {
  return JSON.parse(await readFile(recordPath(id), "utf8")) as WorkspaceRecord;
}

export async function withRecordLock<T>(id: string, act: () => Promise<T>): Promise<T> {
  await mkdir(workspacesDir(), { recursive: true });
  return withLock(lockPath(id), `workspace ${short(id)} is busy`, Infinity, act);
}

export async function readAllRecords(): Promise<WorkspaceRecord[]> {
  const names = (await ifMissing(readdir(workspacesDir()), [])).filter((name) => name.endsWith(".json"));
  return Promise.all(names.map((name) => readRecord(name.slice(0, -".json".length))));
}

/** The workspaces whose folder is not freed: the unended ones and a landed one until its release. */
export async function listFolderHolders(): Promise<WorkspaceRecord[]> {
  return (await readAllRecords()).filter((record) => record.path !== null);
}

/** `act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record. */
export async function withWorkspace<T>(
  id: string,
  act: (record: WorkspaceRecord, save: (changed: WorkspaceRecord) => Promise<WorkspaceRecord>) => Promise<T>,
): Promise<T> {
  const save = async (changed: WorkspaceRecord): Promise<WorkspaceRecord> => {
    await writeAtomic(recordPath(id), JSON.stringify(changed));
    return changed;
  };
  return withRecordLock(id, async () => act(await readRecord(id), save));
}

/** `change` applied to the record `id` (exact) under its lock, and written. */
export function updateWorkspace(id: string, change: (record: WorkspaceRecord) => WorkspaceRecord): Promise<WorkspaceRecord> {
  return withWorkspace(id, (record, save) => save(change(record)));
}
