/**
 * Brings the target's green tip into a workspace's worktree (contract `workspaces`, section Sync of
 * `workspace-internals`), never while a tool of its agent runs: when the target moved and all agents rest
 * (`syncRestingWorkspace`), between two steps of a turn (`syncAtStep`), or when the host asks (`syncWorkspace`,
 * `workspaces.sync`). As a task outside a wave syncs: `syncWorktree` merges, only a
 * green tip (`targetGate`) does, and a tip that is not green merges nothing.
 * - `conflict` lists the files of the worktree holding markers (the sync's and those left from before); with none, the
 *   files where the branch's own commits conflict with a green tip (`syncWorktree` merges nothing there, no markers).
 *   A conflict with a tip that is not green is told to nobody: its commit may never be worth merging
 * - While the worktree holds markers no further commit is merged: it would change files under the agent resolving them,
 *   whose resolution of the older text would then drop that commit's change
 * - Neither found clears `conflict`; the state follows it unless a review runs
 * - The slot's packages are refreshed after every sync, a merge or not: the agent may have edited a lockfile
 * - A target branch deleted since the open has nothing to merge: the answer has no base, so the work can go on
 * - What a busy workspace missed it catches up once it rests (`catchUp`): after a turn, after a review
 * - The whole sync holds the record's lock, so a land or release cannot start while the worktree is merged into
 */
import type { WorkspaceState, WorkspaceSync } from "../answers.ts";
import { conflictMarkerFiles, git, isAncestor, mergeTrees, snapshotTree } from "../base/git.ts";
import { isSandboxCall, runCommand } from "../base/run.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { errorText, FactoryError, short } from "../base/util.ts";
import { affectedFiles, changedFiles, recordedTargetGate, syncMessage, targetGate, touchedFiles } from "../plan/sync-facts.ts";
import { refreshSlotPackages } from "../pool/pi-slots-folder.ts";
import { localBranchExists } from "../task/launch.ts";
import { pokeDependents } from "../task/target-moved.ts";
import { syncWorktree, type WorktreeSync } from "../task/worktree-sync.ts";
import { isTurnRunning } from "./workspace-turns.ts";
import { findWorkspace, restingState, withWorkspace, type WorkspaceRecord } from "./workspaces.ts";

/** States whose worktree the sync may change. */
const SYNCABLE_STATES: readonly WorkspaceState[] = ["open", "conflict", "reviewing"];
/** States in which the factory syncs without being asked: a reviewer reads a worktree that holds still. */
const RESTING_STATES: readonly WorkspaceState[] = ["open", "conflict"];

/** What a sync between two steps tells the agent; a conflict must be resolved, the rest is for information. */
export interface StepSync {
  isConflict: boolean;
  text: string;
}

export async function syncWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceSync> {
  const { id: exactId } = await findWorkspace(id);
  // Under the record's lock: a land cannot start while the worktree is merged into.
  return withWorkspace(exactId, async (record, save) => {
    // A session of the same worktree is in a turn: its own step syncs, here nothing changes under its tools.
    if (record.path !== null && SYNCABLE_STATES.includes(record.state) && (await isTurnRunning(exactId, null))) return unsynced(record, record.path);
    return (await syncRecord(record, save, env)).sync;
  });
}

/** The answer of a sync that changed nothing. */
async function unsynced({ repo, target, conflict }: WorkspaceRecord, path: string): Promise<WorkspaceSync> {
  const base = (await localBranchExists(repo, target)) ? await git(runCommand, path, ["merge-base", "HEAD", `refs/heads/${target}`]) : "";
  return { merged: 0, base, conflict, reinstalled: [] };
}

/** Starts the sync of a workspace that came to rest behind its target: a move while it was busy passed it by. */
export async function catchUp(id: string, env: RunnerEnv): Promise<void> {
  const record = await findWorkspace(id);
  if (RESTING_STATES.includes(record.state) && (await needsSync(record))) await pokeDependents(record.repo, record.target, env);
}

/** Syncs a workspace whose agents all rest (`workspace-turns.ts`) and that lacks commits of its target; any other is left alone. */
export async function syncRestingWorkspace(id: string, env: RunnerEnv): Promise<void> {
  await withWorkspace(id, async (record, save) => {
    if (record.announcesTurns !== true || !RESTING_STATES.includes(record.state) || (await isTurnRunning(id, null))) return;
    if (await needsSync(record)) await syncRecord(record, save, env);
  });
}

/**
 * The sync between two steps of `session`'s running turn; what its agent must read of it, null when nothing. Left alone
 * while another session of the same worktree is in a turn (its tool may run) and while the index holds staged changes:
 * a sync resets it, and the agent's next step may commit them.
 */
export async function syncAtStep(id: string, session: string, env: RunnerEnv): Promise<StepSync | null> {
  if (!(await needsSync(await findWorkspace(id)))) return null;
  return withWorkspace(id, async (record, save) => {
    if (record.path === null || !RESTING_STATES.includes(record.state) || (await isTurnRunning(id, session))) return null;
    if (await hasStagedChanges(record.path)) return null;
    const from = await git(runCommand, record.path, ["merge-base", "HEAD", `refs/heads/${record.target}`]);
    const { sync: { merged, base, conflict }, isNewConflict } = await syncRecord(record, save, env, true);
    const texts = conflict !== null && isNewConflict ? [conflictText(conflict)] : [];
    if (merged > 0) {
      const affected = await affectedText(record.path, from, base, conflict?.files ?? []).catch(affectedFailed);
      if (affected !== null) texts.push(affected);
    }
    return texts.length === 0 ? null : { isConflict: conflict !== null, text: texts.join("\n\n") };
  });
}

/** What the merged commits changed in files the agent's work touches, without the `conflicting` ones; null when nothing. */
async function affectedText(path: string, from: string, to: string, conflicting: string[]): Promise<string | null> {
  const affected = await affectedFiles(path, null, await changedFiles(path, from, to), await touchedFiles(path, to));
  const files = affected.filter((file) => !conflicting.includes(file));
  return files.length === 0 ? null : syncMessage({ cwd: path, from, to, files, conflicts: [] });
}

/** The conflict text still has to reach the agent: the record already says it was told. */
function affectedFailed(error: unknown): null {
  console.error(`factory: finding the files a sync affects: ${errorText(error)}`);
  return null;
}

async function hasStagedChanges(path: string): Promise<boolean> {
  const { exitCode } = await runCommand(["git", "diff", "--cached", "--quiet"], { cwd: path });
  return exitCode !== 0;
}

function conflictText({ files, target }: NonNullable<WorkspaceRecord["conflict"]>): string {
  return `\`${target}\` moved, and this worktree conflicts with it in ${files.map((file) => `\`${file}\``).join(", ")}. Resolve this first, keeping what both sides intended, and commit, then go on with your work. Without conflict markers in these files: commit your work, run \`git merge ${target}\` and resolve what it reports. If the two sides contradict each other, ask the user.`;
}

/** The target has commits the branch lacks, or a recorded conflict may be resolved; false without the target branch. */
async function needsSync({ repo, branch, target, conflict }: WorkspaceRecord): Promise<boolean> {
  if (!(await localBranchExists(repo, target))) return false;
  return conflict !== null || !(await isAncestor(runCommand, repo, `refs/heads/${target}`, `refs/heads/${branch}`));
}

interface RecordSync {
  sync: WorkspaceSync;
  /** The conflict holds files it did not hold before, or this sync wrote its markers: the rest was told when it was found. */
  isNewConflict: boolean;
}

/** `isAtStep`: the caller tells the running agent the new conflict files, which the record notes for the host. */
async function syncRecord(record: WorkspaceRecord, save: (changed: WorkspaceRecord) => Promise<WorkspaceRecord>, env: RunnerEnv, isAtStep = false): Promise<RecordSync> {
  if (record.state === "landing") throw new FactoryError("refused", `workspace ${short(record.id)} is landing: sync it once the land ended (tasks.wait)`);
  if (!SYNCABLE_STATES.includes(record.state) || record.path === null) {
    throw new FactoryError("refused", `workspace ${short(record.id)} is ${record.state} and holds no worktree: open a new one with workspaces.open`);
  }
  const path = record.path;
  if (!(await localBranchExists(record.repo, record.target))) return { sync: { merged: 0, base: "", conflict: record.conflict, reinstalled: await refreshSlotPackages(path) }, isNewConflict: false };
  const tip = await git(runCommand, record.repo, ["rev-parse", `refs/heads/${record.target}`]);
  const standing = await standingConflict(record, path);
  const isMergeable = (await markedFiles(path)).length === 0 && (await isGreenTip(record, tip, env));
  const sync = isMergeable ? await syncWorktree(runCommand, path, { branch: record.branch, mainBranch: record.target }, tip) : null;
  // Behind a tip that is not merged now a conflict stands until the commit it was found with is merged.
  const comparedCommit = isMergeable ? tip : standing?.commit ?? null;
  const files = await worktreeConflict(path, comparedCommit, sync);
  const newConflictFiles = files.filter((file) => !standing?.files.includes(file));
  const isNewConflict = newConflictFiles.length > 0 || (sync?.conflicts ?? []).length > 0;
  // The text for the agent names every file of the conflict, not only the new ones.
  const toldFiles = [...new Set([...(standing?.toldFiles ?? []), ...(isAtStep && isNewConflict ? files : [])])];
  const since = standing === null || isNewConflict ? comparedCommit : standing.commit;
  const conflict = files.length === 0 ? null : { files, target: record.target, ...(since === null ? {} : { since }), ...(toldFiles.length > 0 ? { toldFiles } : {}) };
  const conflictFiles = conflict === null ? [] : [...(standing?.files ?? []), ...newConflictFiles];
  const merged = sync === null ? 0 : Number(await git(runCommand, path, ["rev-list", "--count", `${sync.from}..${sync.to}`]));
  const base = await git(runCommand, path, ["merge-base", "HEAD", tip]);
  await save({ ...record, conflict, conflictFiles, state: stateAfterSync(record.state, conflict) });
  // At a step the record says the agent was told: nothing after it may keep the text from the agent.
  const reinstalled = await (isAtStep ? refreshSlotPackages(path).catch(refreshFailed) : refreshSlotPackages(path));
  return { sync: { merged, base, conflict, reinstalled }, isNewConflict };
}

/** The next gate run refreshes again and reports what still fails. */
function refreshFailed(error: unknown): string[] {
  console.error(`factory: refreshing the packages after a sync: ${errorText(error)}`);
  return [];
}

/** The recorded conflict while it is unresolved: markers are left, or HEAD lacks the commit it was found with. */
async function standingConflict({ conflict, conflictFiles }: WorkspaceRecord, path: string): Promise<{ commit: string | null; files: string[]; toldFiles: string[] } | null> {
  if (conflict === null) return null;
  const commit = conflict.since ?? null;
  const isMerged = commit === null || (await isAncestor(runCommand, path, commit, "HEAD"));
  if (isMerged && (await markedFiles(path)).length === 0) return null;
  return { commit, files: conflictFiles ?? conflict.files, toldFiles: conflict.toldFiles ?? [] };
}

const markedFiles = async (path: string): Promise<string[]> => conflictMarkerFiles(runCommand, path, "HEAD", await snapshotTree(runCommand, path));

/** Whether `tip` may be merged. A sandbox's call starts no proof. */
async function isGreenTip(record: WorkspaceRecord, tip: string, env: RunnerEnv): Promise<boolean> {
  const gate = isSandboxCall() ? await recordedTargetGate(record.repo, tip) : await targetGate(record.repo, record.target, tip, null, env);
  return gate?.state === "green";
}

/** The files with markers in the worktree, sorted; with none, the files where HEAD conflicts with the proven commit `tip` (null: there is none). */
async function worktreeConflict(path: string, tip: string | null, sync: WorktreeSync | null): Promise<string[]> {
  const markerFiles = await markedFiles(path);
  const syncConflicts = sync?.conflicts ?? [];
  if (markerFiles.length > 0 || syncConflicts.length > 0) return [...new Set([...syncConflicts, ...markerFiles])].sort();
  if (tip === null) return [];
  const mergeBase = await git(runCommand, path, ["merge-base", "HEAD", tip]);
  return (await mergeTrees(runCommand, path, mergeBase, "HEAD", tip)).conflicts.sort();
}

/** A review keeps its state; an open workspace's state follows its conflict. */
function stateAfterSync(state: WorkspaceState, conflict: WorkspaceRecord["conflict"]): WorkspaceState {
  return state === "open" || state === "conflict" ? restingState(conflict) : state;
}
