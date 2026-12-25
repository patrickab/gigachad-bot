/**
 * How a central branch follows its target (contracts central-branch and target-sync), deterministic and without a model.
 * - One rule for which commit is merged: a look that starts at a branch merges that branch's tip only when it is green;
 *   from there down the tips of the central branches merge as they are
 * - `targetMoved`: a branch moved or turned green, the one way to say so; starts a detached run of `syncDependents` with
 *   the hooks of all kinds. Called once the new commit is recorded as mergeable, else the run would prove it again
 * - `syncDependents`: the one run: brings what lands on a branch up to its green tip, then what lands on those, under one
 *   lock per start branch
 * - `syncCentral`: merges the target into one branch, where `rules.syncMergesIn` says. A conflict is answered, never thrown
 * - `syncWorktree`: the merge into a checkout someone works in, also a coder's (`task/worktree-sync.ts`)
 * - `affectedFiles`, `syncMessage`: which of the commits that came in matter to a branch's work, and what its agent reads
 *   of them. Affected: the changed files it touched, plus those a touched file imports directly (repo-map)
 *
 * What only a kind knows (its open branches, its record's lock, whom a new tip is told to) comes as `SyncHooks`.
 *
 * On the landing path: a plan's landing syncs its central branch here first (`syncCentral`), and a published landing
 * tells the branches below its target (`targetMoved`). Consumes the guarded move of the package `merge-queue`
 * (`moveBranch`, `MERGE_ATTEMPTS`) and the gate proof of `proof.ts`; takes no turn in the merge queue.
 */
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { noteStates } from "memory-store/repo-map";
import { MERGE_ATTEMPTS, moveBranch } from "merge-queue";
import { assertCheckoutReady, commitSubjects, conflictMarkerFiles, git, isAncestor, mergeCommit, mergeTrees, nulList, primaryCheckout, snapshotCommit, snapshotTree, worktreeChangedPaths } from "../base/git.ts";
import { withLock } from "../base/lock.ts";
import { isSandboxCall, runCommand, runnerEnv, timedOut, type Exec } from "../base/run.ts";
import { factoryHome } from "../base/settings.ts";
import { onPath, spawnDetached, type RunnerEnv } from "../base/spawn.ts";
import { errorText, FactoryError, outputTail } from "../base/util.ts";
import { localBranchExists } from "../task/launch.ts";
import { type Task } from "../task/state.ts";
import type { CentralBranch, CentralSync } from "./central.ts";
import { recordedTargetGate, targetGate, type LandedCommits } from "./proof.ts";

/** Lines of diff one sync message shows at most, over all its files. */
export const SYNC_DIFF_LINES = 400;

const RUNNER_PATH = join(import.meta.dirname, "..", "workspace", "target-moved-runner.ts");

/** The commit `branch` of `repo` points at. */
export function tipOf(repo: string, branch: string): Promise<string> {
  return git(runCommand, repo, ["rev-parse", "--verify", `refs/heads/${branch}^{commit}`]);
}

// ---- one branch ----

/** What a look that starts at the target needs to tell whether its tip is green. */
export interface SyncProof {
  landed: LandedCommits;
  /** The environment a new proof starts in. */
  env: RunnerEnv;
  /** The session told of the end of a new proof. */
  origin?: string | null;
}

/**
 * Merges the target's tip, or `sourceCommit` of it, into the central branch.
 * - With `proof` only a green commit is merged, else `deferred: "unproven"`; without, the commit as it is
 * - The caller holds what keeps its agents from writing meanwhile
 */
export async function syncCentral(central: CentralBranch, sourceCommit?: string, proof?: SyncProof): Promise<CentralSync> {
  return central.rules.syncMergesIn === "worktree" ? syncCheckedOut(central, sourceCommit, proof) : syncBranch(central, sourceCommit, proof);
}

export function syncMoveError({ branch, target }: CentralBranch, output: string): FactoryError {
  return new FactoryError("failed", `moving ${branch} to ${target} merged into it failed: ${outputTail(output)}`);
}

/**
 * A fast-forward when the branch has no commits of its own, else one merge commit (first parent the branch, second the
 * source), built without a worktree.
 * - The branch moves through `merge-queue`'s guarded move (`moveBranch`): a checkout of it follows
 * - One that moved meanwhile is read again, `MERGE_ATTEMPTS` times at most
 */
async function syncBranch(central: CentralBranch, sourceCommit?: string, proof?: SyncProof): Promise<CentralSync> {
  const { repo, branch, target } = central;
  for (let attempt = 1; ; attempt++) {
    const [tip, source] = await Promise.all([tipOf(repo, branch), sourceCommit ?? tipOf(repo, target)]);
    const unmerged: CentralSync = { tip, merged: 0, conflicts: [], deferred: null };
    if (await isAncestor(runCommand, repo, source, tip)) return unmerged;
    if (proof !== undefined && !(await isGreen(repo, target, source, proof))) return { ...unmerged, deferred: "unproven" };
    let synced = source;
    if (!(await isAncestor(runCommand, repo, tip, source))) {
      const merge = await mergeCommit(runCommand, repo, tip, source, `Merge ${target} into ${branch}`);
      if (merge.commit === null) return { ...unmerged, conflicts: merge.conflicts };
      synced = merge.commit;
    }
    const moved = await moveBranch({ exec: runCommand, cleanup: runCommand, timedOut, cwd: repo, branch, commit: synced, before: tip, name: synced });
    if (moved.kind === "target_moved" && attempt < MERGE_ATTEMPTS) continue;
    if (moved.kind === "checkout_collides") {
      return { ...unmerged, deferred: "checkout-reset", refusedMove: { files: moved.files, output: moved.output } };
    }
    if (moved.kind !== "moved") throw syncMoveError(central, moved.output);
    return { ...unmerged, tip: synced, merged: await commitCount(repo, tip, source) };
  }
}

/** Merges into the central worktree with its uncommitted changes, unless markers of an earlier merge are left there. */
async function syncCheckedOut(central: CentralBranch, sourceCommit?: string, proof?: SyncProof): Promise<CentralSync> {
  const { repo, branch, target, worktree } = central;
  if (worktree === null) throw new Error(`${branch} has no central worktree to merge ${target} into`);
  const source = sourceCommit ?? (await tipOf(repo, target));
  const tip = await git(runCommand, worktree, ["rev-parse", "HEAD"]);
  const unmerged: CentralSync = { tip, merged: 0, conflicts: [], deferred: null };
  if (await isAncestor(runCommand, worktree, source, tip)) return unmerged;
  if ((await markedFiles(worktree)).length > 0) return { ...unmerged, deferred: "busy" };
  if (proof !== undefined && !(await isGreen(repo, target, source, proof))) return { ...unmerged, deferred: "unproven" };
  const sync = await syncWorktree(runCommand, worktree, { branch, mainBranch: target }, source);
  if (sync !== null) {
    return { tip: await git(runCommand, worktree, ["rev-parse", "HEAD"]), merged: await commitCount(repo, sync.from, sync.to), conflicts: sync.conflicts, deferred: null };
  }
  const conflicts = await commitConflicts(worktree, source);
  // Nothing in the way but a git operation of the agent's own.
  return conflicts.length > 0 ? { ...unmerged, conflicts } : { ...unmerged, deferred: "busy" };
}

/** Whether a look that starts at `branch` may merge its `commit`. A sandbox's call starts no proof. */
async function isGreen(repo: string, branch: string, commit: string, { landed, env, origin = null }: SyncProof): Promise<boolean> {
  const gate = isSandboxCall() ? await recordedTargetGate(repo, commit, landed) : await targetGate(repo, branch, commit, origin, env, landed);
  return gate?.state === "green";
}

/** The files of the worktree that hold conflict markers HEAD does not, sorted. */
export async function markedFiles(worktree: string): Promise<string[]> {
  return conflictMarkerFiles(runCommand, worktree, "HEAD", await snapshotTree(runCommand, worktree));
}

/** The files in which the commits of the worktree's HEAD conflict with `commit`, sorted. */
export async function commitConflicts(worktree: string, commit: string): Promise<string[]> {
  const mergeBase = await git(runCommand, worktree, ["merge-base", "HEAD", commit]);
  return (await mergeTrees(runCommand, worktree, mergeBase, "HEAD", commit)).conflicts.sort();
}

async function commitCount(cwd: string, from: string, to: string): Promise<number> {
  return Number(await git(runCommand, cwd, ["rev-list", "--count", `${from}..${to}`]));
}

// ---- a checkout someone works in ----

export interface WorktreeSync {
  /** The branch's base before the sync: the merge-base of HEAD and the synced commit. */
  from: string;
  /** The synced commit: the branch's base now. */
  to: string;
  /** Files of the working tree left with conflict markers, sorted. */
  conflicts: string[];
}

/**
 * Merges `commit` into the worktree `root`; null when HEAD holds it already, conflicts with it or a git operation is in
 * progress. A merge, never a rebase: the branch's base becomes the synced commit, so its squash stays its own work.
 * - HEAD becomes a merge commit built without the worktree. A commit never holds markers: when HEAD itself conflicts
 *   with `commit`, nothing is synced
 * - The working tree gets `commit` merged into its snapshot (tracked and untracked files; ignored ones untouched):
 *   uncommitted work is kept, a file both sides changed holds conflict markers. The index is HEAD's afterwards
 * - All or nothing: a failing step puts back the snapshot and the HEAD before
 */
export async function syncWorktree(exec: Exec, root: string, { branch, mainBranch }: Pick<Task, "branch" | "mainBranch">, commit: string): Promise<WorktreeSync | null> {
  if (await isAncestor(exec, root, commit, "HEAD")) return null;
  const isCheckoutReady = await assertCheckoutReady(exec, root, branch).then(() => true, () => false);
  if (!isCheckoutReady) return null;
  const head = await git(exec, root, ["rev-parse", "HEAD"]);
  const from = await git(exec, root, ["merge-base", head, commit]);
  const headMerge = await mergeTrees(exec, root, from, head, commit);
  if (headMerge.conflicts.length > 0) return null;
  const work = await snapshotCommit(exec, root, "chore: the coder's working tree before the sync");
  const workMerge = await mergeTrees(exec, root, from, work, commit);
  const message = `Merge ${mainBranch} into ${branch}`;
  const merged = await git(exec, root, ["commit-tree", "--no-gpg-sign", headMerge.tree, "-p", head, "-p", commit, "-m", message]);
  try {
    await placeTree(exec, root, merged, workMerge.tree);
  } catch (error) {
    await placeTree(exec, root, head, `${work}^{tree}`);
    throw error;
  }
  return { from, to: commit, conflicts: workMerge.conflicts.sort() };
}

/** Makes `tree` the working tree and moves the checked-out branch to `commit`, whose tree becomes the index. */
async function placeTree(exec: Exec, root: string, commit: string, tree: string): Promise<void> {
  await git(exec, root, ["read-tree", "-u", "--reset", tree]);
  await git(exec, root, ["update-ref", "HEAD", commit]);
  await git(exec, root, ["reset", "-q", commit]);
}

// ---- every branch below a target ----

/** What a kind hands in for its central branches. */
export interface SyncHooks {
  /** Its central branches of `repo` that may take a merge now. */
  openBranches(repo: string): Promise<CentralBranch[]>;
  /**
   * Offers `central` its target's tip `commit` in the kind's own way, for one that must look at its record again
   * first. Default: `syncCentral`.
   * - `commit` merges as it is: the run judged it
   * - null: the run started at the target and its tip was not green. The kind may still settle what its record says, and
   *   merges nothing but a green tip
   */
  syncOwn?(central: CentralBranch, commit: string | null, env: RunnerEnv): Promise<void>;
  /** Called after each look at `central`, also when nothing merged: its own work may have moved its tip. */
  afterSync?(central: CentralBranch, env: RunnerEnv): Promise<void>;
}

export interface SyncRun {
  /** The kinds the run reaches; within one target in this order. */
  kinds: readonly SyncHooks[];
  landed: LandedCommits;
  /** The session told of the end of a proof the run starts. */
  origin?: string | null;
}

/**
 * Offers what lands on `target` its green tip, then what lands on those whatever tip that leaves, recursively.
 * - One run per start branch at a time: a held lock is waited for, never skipped. A wave's runner of an older release
 *   holds it for a run that reaches no workspace and may have read the tip before this move
 * - A branch that fails is logged and holds back no other; a failure before any is reached is thrown
 */
export async function syncDependents(repo: string, target: string, env: RunnerEnv, run: SyncRun): Promise<void> {
  const { primary, gitDir } = await primaryCheckout(runCommand, repo);
  if (!(await localBranchExists(primary, target))) return;
  const lock = join(gitDir, `factory-sync-${encodeURIComponent(target)}.lock`);
  await withLock(lock, `a sync of ${target} runs`, Infinity, async () => {
    const branches = await openBranches(primary, run.kinds);
    const commit = await greenTip(primary, target, branches, env, run);
    await syncBranchesOn(target, commit, branches, env);
  });
}

type OpenBranch = { central: CentralBranch; hooks: SyncHooks };

async function openBranches(repo: string, kinds: readonly SyncHooks[]): Promise<OpenBranch[]> {
  const perKind = await Promise.all(kinds.map(async (hooks) => (await hooks.openBranches(repo)).map((central) => ({ central, hooks }))));
  return perKind.flat();
}

/** The tip of `target` when every branch on it holds it already or its gate is green; null: nothing of it is merged. */
async function greenTip(repo: string, target: string, branches: readonly OpenBranch[], env: RunnerEnv, { landed, origin }: SyncRun): Promise<string | null> {
  const tip = await tipOf(repo, target);
  const direct = branches.filter(({ central }) => central.target === target);
  // A branch that cannot be read counts as behind: its own sync logs why.
  const holdsTip = await Promise.all(direct.map(({ central }) => isAncestor(runCommand, repo, tip, `refs/heads/${central.branch}`).catch(() => false)));
  if (holdsTip.every(Boolean)) return tip;
  return (await isGreen(repo, target, tip, { landed, env, origin })) ? tip : null;
}

/** Offers `sourceCommit` (null: none is green) to the branches on `source`, and to those below them whatever tip that leaves. */
async function syncBranchesOn(source: string, sourceCommit: string | null, branches: readonly OpenBranch[], env: RunnerEnv): Promise<void> {
  for (const branch of branches.filter(({ central }) => central.target === source)) {
    const { central, hooks } = branch;
    try {
      // A conflict or refused move is met again, and handled, by the branch's landing; so is a failed one.
      await offerCommit(branch, sourceCommit, env).catch((error: unknown) => logFailure(central, error));
      await syncBranchesOn(central.branch, await tipOf(central.repo, central.branch), branches, env);
      await hooks.afterSync?.(central, env);
    } catch (error) {
      logFailure(central, error);
    }
  }
}

async function offerCommit({ central, hooks }: OpenBranch, commit: string | null, env: RunnerEnv): Promise<void> {
  if (hooks.syncOwn !== undefined) return hooks.syncOwn(central, commit, env);
  if (commit !== null) await syncCentral(central, commit);
}

function logFailure({ branch, target }: CentralBranch, error: unknown): void {
  console.error(`factory: syncing ${branch} with ${target}: ${errorText(error)}`);
}

/**
 * Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.
 * Session `origin` is told of the end of a proof the run starts.
 */
export async function targetMoved(cwd: string, target: string, env: RunnerEnv = process.env, origin: string | null = null): Promise<void> {
  try {
    const { primary: repo } = await primaryCheckout(runCommand, cwd);
    const bun = onPath("bun");
    if (bun === null) throw new Error("bun is not on PATH");
    const logs = join(factoryHome(), "target-syncs");
    await mkdir(logs, { recursive: true });
    const runner = [bun, RUNNER_PATH, repo, target, ...(origin === null ? [] : [origin])];
    await spawnDetached(runner, runnerEnv(env), join(logs, "runner.log"), import.meta.dirname);
  } catch (error) {
    console.error(`factory: the branches on ${target} were not synced: ${errorText(error)}`);
  }
}

// ---- what came in ----

/** What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in. */
export interface SyncRecords {
  landed: LandedCommits;
  /** One line per specification a wave merged in `from..to` served. */
  servedSpecifications(cwd: string, from: string, to: string): Promise<string[]>;
}

/** Files `from..to` changes, sorted. */
export async function changedFiles(cwd: string, from: string, to: string): Promise<string[]> {
  return nulList(await git(runCommand, cwd, ["diff", "--no-renames", "--name-only", "-z", from, to])).sort();
}

/** Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted. */
export async function touchedFiles(root: string, base: string): Promise<string[]> {
  return (await worktreeChangedPaths(runCommand, root, base)).sort();
}

/**
 * The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file
 * imports (repo-map's imports, read at `commit` of `repo`, null = its working tree). Empty = unaffected.
 */
export async function affectedFiles(repo: string, commit: string | null, changed: readonly string[], touched: readonly string[]): Promise<string[]> {
  if (changed.length === 0 || touched.length === 0) return [];
  const changedSet = new Set(changed);
  const touchedEntries = await noteStates(repo, touched, commit === null ? {} : { commit });
  const overlap = touched.filter((path) => changedSet.has(path));
  const importedChanges = touchedEntries.flatMap((entry) => entry.imports).filter((path) => changedSet.has(path));
  return [...new Set([...overlap, ...importedChanges])].sort();
}

export interface SyncMessageInput {
  cwd: string;
  from: string;
  to: string;
  files: string[];
  conflicts: string[];
}

/**
 * The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged
 * in `from..to` with the specifications they served, the subjects of the commits touching `files`, then each file's
 * diff, cut at `SYNC_DIFF_LINES` in total; a file cut or left out is named with the `git diff` that shows it.
 */
export async function syncMessage({ cwd, from, to, files, conflicts }: SyncMessageInput, { servedSpecifications }: Pick<SyncRecords, "servedSpecifications">): Promise<string> {
  const range = `${from.slice(0, 8)}..${to.slice(0, 8)}`;
  const sections = [`The commits ${range} of your source branch were merged into your branch; they change files your work touches or imports.`];
  if (conflicts.length > 0) {
    sections.push(`Conflicts: these files hold conflict markers. Resolving them is the first work, before your own:\n${bulletList(conflicts)}`);
  }
  const served = await servedSpecifications(cwd, from, to);
  if (served.length > 0) sections.push(`Specifications the merged waves served:\n${bulletList(served)}`);
  sections.push(`Changed files that matter to your work:\n${bulletList(files)}`);
  sections.push(`Commits on them:\n${await commitSubjects(runCommand, cwd, from, to, files)}`);
  sections.push(await cappedDiffs(cwd, from, to, files));
  return sections.join("\n\n");
}

function bulletList(lines: readonly string[]): string {
  return lines.map((line) => `- ${line}`).join("\n");
}

/** Each file's `from..to` diff until `SYNC_DIFF_LINES` are shown; the rest named with its command. */
async function cappedDiffs(cwd: string, from: string, to: string, files: readonly string[]): Promise<string> {
  const shown: string[] = [];
  const named: string[] = [];
  let budget = SYNC_DIFF_LINES;
  for (const file of files) {
    const command = `git diff ${from} ${to} -- ${file}`;
    const diffLines = (await git(runCommand, cwd, ["diff", "--no-color", "--no-ext-diff", from, to, "--", file])).split("\n");
    const kept = diffLines.slice(0, budget);
    budget -= kept.length;
    if (kept.length > 0) shown.push(kept.join("\n"));
    if (kept.length < diffLines.length) named.push(command);
  }
  const diff = shown.length === 0 ? "" : `Diff:\n${shown.join("\n")}`;
  const rest = named.length === 0 ? "" : `Diff cut at ${SYNC_DIFF_LINES} lines; the rest:\n${bulletList(named)}`;
  return [diff, rest].filter((part) => part !== "").join("\n\n");
}
