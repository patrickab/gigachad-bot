/**
 * Workspaces (contract `workspaces`): the record of an outside agent's long-lived worktree, its store and its open
 * and release. A workspace is set up as a task outside a wave is: its branch forked from the repository's default
 * branch, its folder a pi-slot prepared by the pool and pinned to `{kind: "workspace", id}`, no `.deps` links.
 * - One JSON record per workspace under `<factory home>/workspaces/`, written only under its lock (`withWorkspace`,
 *   `updateWorkspace`); a step that must not meet a land or review starting (a release, a sync) holds the lock all along.
 *   A released one stays on disk, so a second release answers the same
 * - Every release first commits the worktree's open work onto the branch (a snapshot commit: also mid rebase nothing is
 *   lost), after a landing what was edited meanwhile, then unpins the slot; the branch goes only when the target holds it
 *   all. A landed one's `lastLand.detail` names a branch that stays, written with `landed` (`releaseLanded`)
 * - A slot no longer pinned to the workspace is another's: a release cut short after the unpin commits nothing from it
 * - No release while an agent's turn runs in the worktree (`requireNoTurn`): it fails as `busy`. The turn locks are read
 *   here and written by `workspace-turns.ts`
 * - A released record keeps `landed` when it landed; `listWorkspaces` leaves out both, they hold no worktree
 * - `commitMessage` is what the user agreed to for the landing (`workspace-land.ts` commits it); it never changes while
 *   the workspace lands
 * - `fullRun` (contract `workspace-full-run`) is written by `workspace-full-run.ts`, whose runner holds `fullRunLockPath`;
 *   the view shows it once `landed`, as `error` when that runner died. A record of an older release has none
 * - Only a landing or `workspaces.release` ends a workspace, never the factory by its age: its host decides when it is idle
 * - A released workspace is gone on with by a new one opened `from` it, on the same branch
 */
import { mkdir, readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { defaultBranch } from "harness-bridge";
import { machineSettings } from "machine-settings";
import type { WorkspaceState, WorkspaceView } from "../answers.ts";
import { git, snapshotTree } from "../base/git.ts";
import { lockHeld, withLock } from "../base/lock.ts";
import { runCommand } from "../base/run.ts";
import { factoryHome, registeredRepos, repoDirName } from "../base/settings.ts";
import { byId, FactoryError, ifMissing, short, writeAtomic } from "../base/util.ts";
import { pinnedSlot, pinSlot, unpinSlot, type SlotOwner } from "../pool/pi-slots.ts";
import { ENTRY_MAX_CHARS, entryText } from "memory-store/changelog";
import { agreedCommitMessage, commitText } from "../task/commitmsg.ts";
import { localBranchExists, requireTarget } from "../task/launch.ts";
import { saveDeadTaskWork } from "../task/merge.ts";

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
  /** The branch's tip at the release: where its work is found once the branch was renamed; absent before. */
  releasedTip?: string;
  createdAt: string;
  lastActiveAt: string;
  /** What each agent the workspace caused cost, USD. */
  costs: { role: "committer" | "reviewer"; usd: number; at: string }[];
}

const COMMIT_MAX_CHARS = 100;
const OPEN_WORK_MESSAGE = "chore: the workspace's open work at its release";
/** States whose workspace holds no worktree any more. */
const ENDED_STATES: readonly WorkspaceState[] = ["landed", "released"];

export const workspacesDir = (): string => join(factoryHome(), "workspaces");
const recordPath = (id: string): string => join(workspacesDir(), `${id}.json`);
const lockPath = (id: string): string => join(workspacesDir(), `${id}.lock`);
/** Held by the runner that follows the workspace's full run. */
export const fullRunLockPath = (id: string): string => join(workspacesDir(), `${id}.full-run.lock`);
/** Held while a full run of `repo` looks for its unfinished fix task or starts one. */
export const fixTaskLockPath = (repo: string): string => join(workspacesDir(), `${repoDirName(repo)}.fix-task.lock`);
/** Holds one lock per session whose turn runs in the workspace. */
export const turnsDir = (id: string): string => join(workspacesDir(), `${id}.turns`);
export const turnLockPath = (id: string, session: string): string => join(turnsDir(id), `${encodeURIComponent(session)}.lock`);
const slotOwner = (id: string): SlotOwner => ({ kind: "workspace", id });
const isEnded = (record: WorkspaceRecord): boolean => ENDED_STATES.includes(record.state);

async function readRecord(id: string): Promise<WorkspaceRecord> {
  return JSON.parse(await readFile(recordPath(id), "utf8")) as WorkspaceRecord;
}

async function withRecordLock<T>(id: string, act: () => Promise<T>): Promise<T> {
  await mkdir(workspacesDir(), { recursive: true });
  return withLock(lockPath(id), `workspace ${short(id)} is busy`, Infinity, act);
}

async function readAllRecords(): Promise<WorkspaceRecord[]> {
  const names = (await ifMissing(readdir(workspacesDir()), [])).filter((name) => name.endsWith(".json"));
  return Promise.all(names.map((name) => readRecord(name.slice(0, -".json".length))));
}

/** Whether a session other than `session` (null: any) is in a turn; read under the record's lock. */
export async function isTurnRunning(id: string, session: string | null): Promise<boolean> {
  const names = (await ifMissing(readdir(turnsDir(id)), [])).filter((name) => name.endsWith(".lock"));
  const locks = names.map((name) => join(turnsDir(id), name));
  const own = session === null ? null : turnLockPath(id, session);
  const held = await Promise.all(locks.filter((lock) => lock !== own).map((lock) => lockHeld(lock)));
  return held.includes(true);
}

/** Refuses as `busy` while any session, the caller's own included, is in a turn; called under the record's lock. */
export async function requireNoTurn(id: string): Promise<void> {
  if (await isTurnRunning(id, null)) throw new FactoryError("busy", `an agent works in workspace ${short(id)}: try again once its turn ended`);
}

/** The state of a workspace no job holds: `conflict` while markers remain, else `open`. */
export const restingState = (conflict: WorkspaceRecord["conflict"]): WorkspaceRecord["state"] => (conflict === null ? "open" : "conflict");

/** By id or a unique prefix; `not_found` else. */
export async function findWorkspace(id: string): Promise<WorkspaceRecord> {
  return byId(await readAllRecords(), (record) => record.id, id, "workspace");
}

/** The workspaces that hold a worktree, oldest first; `repo` a primary checkout. */
export async function listWorkspaces(filter: { repo?: string; owner?: string } = {}): Promise<WorkspaceRecord[]> {
  const isListed = (record: WorkspaceRecord): boolean =>
    !isEnded(record) && (filter.repo === undefined || record.repo === filter.repo) && (filter.owner === undefined || record.owner === filter.owner);
  const records = (await readAllRecords()).filter(isListed);
  return records.sort((a, b) => a.createdAt.localeCompare(b.createdAt));
}

/** The workspaces whose folder is not freed: the listed ones and a landed one until its release. */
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

/** The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as `repos.list` names it. */
export async function workspaceView(record: WorkspaceRecord): Promise<WorkspaceView> {
  const { costs, announcesTurns: _, conflictFiles: __, reviewed: ___, releasedTip: ____, ...fields } = record;
  const cost = costs.reduce((sum, each) => sum + each.usd, 0);
  return { ...fields, ...(await branchPosition(record)), fullRun: await fullRunView(record), releasesAt: null, cost };
}

/** The full run of a landed workspace; `error` when its runner died before it wrote the end. */
async function fullRunView({ id, state, fullRun }: WorkspaceRecord): Promise<FullRun | null> {
  if (state !== "landed" || !fullRun) return null;
  if (fullRun.state !== "running" || (await lockHeld(fullRunLockPath(id)))) return fullRun;
  // The runner writes the end before it gives the lock up: only a record read after the lock tells.
  const { fullRun: current } = await readRecord(id);
  if (current?.state !== "running") return current ?? null;
  return { ...current, state: "error", failing: "the full run's runner was interrupted" };
}

/**
 * Where the branch stands on its target. Without one of the two it has no base and is behind by nothing: a release deletes
 * a branch its target holds, and anyone may delete a picked target.
 */
async function branchPosition({ repo, branch, target }: WorkspaceRecord): Promise<{ base: string; behind: number }> {
  // The tip read once: a release may delete the branch between two reads.
  const tip = await runCommand(["git", "rev-parse", "--verify", "--quiet", `refs/heads/${branch}`], { cwd: repo, maxStdoutChars: COMMIT_MAX_CHARS });
  if (tip.exitCode !== 0 || !(await localBranchExists(repo, target))) return { base: "", behind: 0 };
  const base = await git(runCommand, repo, ["merge-base", tip.stdout.trim(), `refs/heads/${target}`]);
  const behind = Number(await git(runCommand, repo, ["rev-list", "--count", `${base}..refs/heads/${target}`]));
  return { base, behind };
}

/** The branches a workspace can fork from and land on; `current` is the one it takes when none is named. */
export interface WorkspaceTargets {
  current: string | null;
  branches: string[];
}

/** The folder name of a pi-slot's worktree (`pi-slots.ts`). */
const SLOT_FOLDER = /\/slot-\d+$/;

/**
 * The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked
 * out: they belong to a running task or workspace. `current` is the primary checkout's branch, else the default branch.
 */
export async function workspaceTargets(repo: string): Promise<WorkspaceTargets> {
  await requireRegistered(repo);
  const format = "--format=%(refname:lstrip=2)%09%(worktreepath)";
  const listed = await git(runCommand, repo, ["for-each-ref", "--sort=-committerdate", format, "refs/heads"]);
  const names = listed.split("\n").map((line) => line.split("\t")).filter(([name, worktree]) => name && !SLOT_FOLDER.test(worktree ?? "")).map(([name]) => name!);
  const landable = await Promise.all(names.map((name) => requireTarget(repo, name).then(() => true, () => false)));
  const branches = names.filter((_, index) => landable[index]);
  const candidates = [await git(runCommand, repo, ["branch", "--show-current"]), (await defaultBranch(repo))?.branch];
  return { current: candidates.find((name) => name !== undefined && branches.includes(name)) ?? null, branches };
}

/** Whether landing on `target` publishes the work (push, `hooks.after_land`): only the default branch does, any other one stays local. */
export async function isPublishedTarget({ repo, target }: Pick<WorkspaceRecord, "repo" | "target">): Promise<boolean> {
  return (await defaultBranch(repo))?.branch === target;
}

/** Refuses a workspace whose target branch was deleted since it opened: nothing to review against or land on. */
export async function requireTargetBranch({ id, repo, branch, target }: WorkspaceRecord): Promise<void> {
  if (await localBranchExists(repo, target)) return;
  throw new FactoryError("refused", `the target branch ${target} of workspace ${short(id)} is gone from ${repo}: create it again (git branch ${target} <commit>), the work stays on ${branch}`);
}

async function requireRegistered(repo: string): Promise<void> {
  if (!(await registeredRepos()).includes(repo)) throw new FactoryError("not_found", `${repo} is not registered, add it with repos.add first`);
}

/**
 * A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks from and lands on.
 * `from`, a released workspace, is gone on with: see `continuedBranch`.
 */
export async function openWorkspace(input: { repo: string; title: string; owner?: string; target?: string; from?: string }): Promise<WorkspaceRecord> {
  const { repo } = input;
  await requireRegistered(repo);
  const target = input.target ?? (await defaultBranch(repo))?.branch;
  if (target === undefined) throw new FactoryError("refused", `${repo} has no default branch to fork a workspace from`);
  await requireTarget(repo, target);
  const earlier = input.from === undefined ? null : await releasedWorkspace(input.from, repo);
  const id = crypto.randomUUID();
  const { branch, start } = await continuedBranch(earlier, { branch: `workspace-${short(id)}`, start: `refs/heads/${target}` });
  if (start !== null) await git(runCommand, repo, ["branch", branch, start]);
  try {
    const slot = await pinSlot({ repo, checkout: { branch }, owner: slotOwner(id), saveDeadHolderWork: saveDeadTaskWork });
    if (slot === null) {
      const { agentSlots } = machineSettings();
      throw new FactoryError("busy", `no free pi-slot within the machine's cap of ${agentSlots}: open the workspace again once a task, wave or workspace frees one`);
    }
    const now = new Date().toISOString();
    const record: WorkspaceRecord = {
      id,
      repo,
      title: input.title,
      owner: input.owner ?? null,
      branch,
      target,
      path: slot.dir,
      state: "open",
      conflict: null,
      lastLand: null,
      review: null,
      ...(earlier?.commitMessage ? { commitMessage: earlier.commitMessage } : {}),
      ...(earlier?.changelog ? { changelog: earlier.changelog } : {}),
      createdAt: now,
      lastActiveAt: now,
      costs: [],
    };
    await withRecordLock(id, () => writeAtomic(recordPath(id), JSON.stringify(record)));
    return record;
  } catch (error) {
    await unpinSlot(slotOwner(id));
    if (start !== null) await git(runCommand, repo, ["branch", "-D", branch]);
    throw error;
  }
}

async function releasedWorkspace(id: string, repo: string): Promise<WorkspaceRecord> {
  const record = await findWorkspace(id);
  if (record.repo !== repo) throw new FactoryError("invalid", `workspace ${short(record.id)} belongs to ${record.repo}`);
  if (record.state !== "released") throw new FactoryError("refused", `workspace ${short(record.id)} is ${record.state}: only a released one is gone on with`);
  return record;
}

/**
 * The branch a new workspace works on and the branch it is created from, null for one that exists.
 * - The branch of the `earlier` workspace itself, so its name stays and none is left over
 * - `fresh` from that branch when a worktree has it checked out, as another workspace that went on with it does
 * - `fresh` from the tip it had at its release when it is gone but the target lacks some of it: another workspace that
 *   went on with it renamed it
 * - `fresh` as it is otherwise: its release deleted it, since the target held all of it
 */
async function continuedBranch(earlier: WorkspaceRecord | null, fresh: { branch: string; start: string }): Promise<{ branch: string; start: string | null }> {
  if (earlier === null) return fresh;
  if (!(await localBranchExists(earlier.repo, earlier.branch))) {
    const { repo, target, releasedTip } = earlier;
    const isKept = releasedTip !== undefined && (await runCommand(["git", "cat-file", "-e", `${releasedTip}^{commit}`], { cwd: repo })).exitCode === 0;
    return isKept && !(await isHeldByTarget({ repo, target, tip: releasedTip })) ? { branch: fresh.branch, start: releasedTip } : fresh;
  }
  const worktree = await git(runCommand, earlier.repo, ["for-each-ref", "--format=%(worktreepath)", `refs/heads/${earlier.branch}`]);
  return worktree === "" ? { branch: earlier.branch, start: null } : { branch: fresh.branch, start: `refs/heads/${earlier.branch}` };
}

/**
 * Frees the workspace's slot; its open work committed onto its branch first. The branch stays while it holds commits its
 * target lacks. Idempotent; refused while it lands, `busy` while an agent's turn runs in it.
 * Under the record's lock: no land and no turn starts meanwhile.
 */
export async function releaseWorkspace(id: string): Promise<WorkspaceRecord> {
  const { id: exactId } = await findWorkspace(id);
  return withWorkspace(exactId, async (record, save) => {
    if (record.state === "landing") throw new FactoryError("refused", `workspace ${short(record.id)} is landing: release it once the land ended (tasks.wait)`);
    return freeFolder(record, save);
  });
}

/** Records the landing of `commit` and releases the workspace: whoever reads `landed` also reads what its branch still holds. */
export async function releaseLanded(id: string, commit: string): Promise<WorkspaceRecord> {
  return withWorkspace(id, async (record, save) => {
    const landed: WorkspaceRecord = { ...record, state: "landed", conflict: null, lastLand: { ok: true, commit } };
    try {
      await save(await keepOpenWork(landed));
    } catch (error) {
      // The target holds the commit: the workspace landed, its folder stays its own.
      await save(landed);
      throw error;
    }
    return freeFolder(landed, save);
  });
}

async function freeFolder(record: WorkspaceRecord, save: (changed: WorkspaceRecord) => Promise<WorkspaceRecord>): Promise<WorkspaceRecord> {
  if (record.path === null) return record;
  await requireNoTurn(record.id);
  const kept = await keepOpenWork(record);
  await unpinSlot(slotOwner(record.id));
  const releasedTip = await branchTip(record);
  if (await isHeldByTarget({ ...record, tip: releasedTip })) await git(runCommand, record.repo, ["branch", "-D", record.branch]);
  return save({ ...kept, releasedTip, path: null, state: record.state === "landed" ? "landed" : "released" });
}

/** Commits the folder's open work onto the branch; a landed record answers with `lastLand.detail` when its target lacks some of the branch. */
async function keepOpenWork(record: WorkspaceRecord): Promise<WorkspaceRecord> {
  const { id, repo, path, branch, target, lastLand } = record;
  const isFolderHeld = path !== null && (await pinnedSlot(slotOwner(id))) !== null;
  if (isFolderHeld) await commitOpenWork(repo, path, branch);
  if (record.state !== "landed" || !lastLand?.ok) return record;
  if (await isHeldByTarget({ repo, target, tip: await branchTip(record) })) return record;
  const detail = `the branch ${branch} stays: it holds work that did not land on ${target}, such as edits made during the landing`;
  return { ...record, lastLand: { ...lastLand, detail } };
}

const branchTip = ({ repo, branch }: WorkspaceRecord): Promise<string> => git(runCommand, repo, ["rev-parse", `refs/heads/${branch}`]);

/**
 * Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both
 * jobs read the branch), once it ended, for a name git refuses and for a branch that exists. Under the record's lock.
 */
export async function renameWorkspaceBranch(id: string, branch: string): Promise<WorkspaceRecord> {
  const { id: exactId } = await findWorkspace(id);
  return withWorkspace(exactId, async (record, save) => {
    if (branch === record.branch) return record;
    if (record.state === "landing" || record.state === "reviewing") {
      throw new FactoryError("refused", `workspace ${short(record.id)} is ${record.state}: rename it once that ended (tasks.wait)`);
    }
    if (isEnded(record)) throw new FactoryError("refused", `workspace ${short(record.id)} is ${record.state}: only an open workspace is renamed`);
    // `--branch` would expand `@{-N}` to another branch while the record keeps the literal text: check the full ref
    const valid = await runCommand(["git", "check-ref-format", `refs/heads/${branch}`], { cwd: record.repo });
    if (valid.exitCode !== 0 || branch.startsWith("-")) throw new FactoryError("invalid", `${JSON.stringify(branch)} is no valid branch name`);
    if (await localBranchExists(record.repo, branch)) throw new FactoryError("refused", `branch ${branch} exists already`);
    await git(runCommand, record.repo, ["branch", "-m", record.branch, branch]);
    return save({ ...record, branch });
  });
}

/** Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended. */
export async function storeCommitMessage(id: string, message: string): Promise<WorkspaceRecord> {
  const { id: exactId } = await findWorkspace(id);
  const commitMessage = commitText(agreedCommitMessage(message));
  return updateWorkspace(exactId, (record) => {
    if (record.state === "landing" || isEnded(record)) {
      throw new FactoryError("refused", `workspace ${short(record.id)} is ${record.state}: its commit message is set before it lands`);
    }
    return { ...record, commitMessage };
  });
}

/**
 * Stores who words the workspace's landing: the changelog entry `text`, `thread` to ask for what is not written yet. Each
 * replaces an earlier one. Refused while it lands and once it ended.
 */
export async function storeChangelog(id: string, { text, thread }: { text?: string; thread?: string }): Promise<WorkspaceRecord> {
  const { id: exactId } = await findWorkspace(id);
  const changelog = text === undefined ? undefined : entryText(text);
  if (changelog === undefined && thread === undefined) throw new FactoryError("invalid", "pass `text`, `thread` or both");
  if (changelog === "") throw new FactoryError("invalid", `a changelog entry holds 1 to ${ENTRY_MAX_CHARS} characters`);
  return updateWorkspace(exactId, (record) => {
    if (record.state === "landing" || isEnded(record)) {
      throw new FactoryError("refused", `workspace ${short(record.id)} is ${record.state}: its changelog entry is set before it lands`);
    }
    return { ...record, ...(changelog === undefined ? {} : { changelog }), ...(thread === undefined ? {} : { thread }) };
  });
}

/** The working tree as a commit on the branch's tip, without touching index or files; nothing when it matches the tip. */
async function commitOpenWork(repo: string, path: string, branch: string): Promise<void> {
  const branchRef = `refs/heads/${branch}`;
  const tip = await git(runCommand, repo, ["rev-parse", branchRef]);
  const tree = await snapshotTree(runCommand, path);
  if (tree === (await git(runCommand, repo, ["rev-parse", `${tip}^{tree}`]))) return;
  const commit = await git(runCommand, repo, ["commit-tree", "--no-gpg-sign", tree, "-p", tip, "-m", OPEN_WORK_MESSAGE]);
  await git(runCommand, repo, ["update-ref", "-m", "factory: workspace release", branchRef, commit, tip]);
}

/** Whether the target holds `tip` and every commit before it; a deleted target holds none. */
async function isHeldByTarget({ repo, target, tip }: { repo: string; target: string; tip: string }): Promise<boolean> {
  if (!(await localBranchExists(repo, target))) return false;
  return (await git(runCommand, repo, ["rev-list", "--count", `refs/heads/${target}..${tip}`])) === "0";
}
