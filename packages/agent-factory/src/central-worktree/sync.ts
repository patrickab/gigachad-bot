/**
 * How a central branch follows its target and its sources (contracts central-branch, central-sources and target-sync),
 * deterministic and without a model.
 * - One rule for which commit is merged: of a target the run starts at, or that is no open central branch, only a green
 *   tip; the tips of the other targets and of all sources merge as they are
 * - `targetMoved`: a branch moved or turned green, the one way to say so; starts a detached run of `syncDependents` with
 *   the hooks of all kinds. Called once the new commit is recorded as mergeable, else the run would prove it again
 * - `syncDependents`: the one run: syncs what has a branch as target or source, then what builds on those, each branch
 *   once and after all it builds on, under one lock per start branch. Announcements during a run end in one further run
 * - `syncCentral`: merges target and sources into one branch, where `rules.syncMergesIn` says. Each is tried on its own;
 *   a conflict is answered, never thrown
 * - `ownChangeBase`: the commit from which a branch's diff is its own change, without what target and sources brought;
 *   `ownChangeBaseSince`: the same for its change after one of its commits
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
import { assertCheckoutReady, commitSubjects, conflictMarkerFiles, git, isAncestor, mergeCommit, mergeTrees, nulList, primaryCheckout, snapshotCommit, snapshotTree, stackBase, taskBase, treeWithPathsOf, worktreeChangedPaths } from "../base/git.ts";
import { lockFile, unlockFile, withLock } from "../base/lock.ts";
import { isSandboxCall, runCommand, runnerEnv, timedOut, type Exec } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import { onPath, spawnDetached, type RunnerEnv } from "../base/spawn.ts";
import { errorText, FactoryError, isBusy, outputTail } from "../base/util.ts";
import { localBranchExists } from "../task/launch.ts";
import { type Task } from "../task/state.ts";
import type { CentralBranch, CentralSync, SyncConflict } from "./central.ts";
import { recordedTargetGate, targetGate, type LandedCommits } from "./proof.ts";

/** Lines of diff one sync message shows at most, over all its files. */
export const SYNC_DIFF_LINES = 400;

const RUNNER_PATH = join(import.meta.dirname, "..", "workspace", "target-moved-runner.ts");

/** The commit `branch` of `repo` points at. */
export function tipOf(repo: string, branch: string): Promise<string> {
  return commitOf(repo, branchRef(branch));
}

function commitOf(repo: string, ref: string): Promise<string> {
  return git(runCommand, repo, ["rev-parse", "--verify", `${ref}^{commit}`]);
}

function branchRef(branch: string): string {
  return `refs/heads/${branch}`;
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
 * Merges the target and the tip of every source into the central branch.
 * - With `proof` only a green commit of the target is merged, else `deferred: "unproven"`; without, the commit as it is
 * - The caller holds what keeps its agents from writing meanwhile
 *
 * Parameters
 * ----------
 * targetCommit : string | null | undefined
 *     string -> this commit of the target
 *     null -> nothing of the target, only the sources
 *     undefined -> the target's tip
 */
export async function syncCentral(central: CentralBranch, targetCommit?: string | null, proof?: SyncProof): Promise<CentralSync> {
  return central.rules.syncMergesIn === "worktree" ? syncCheckedOut(central, targetCommit, proof) : syncBranch(central, targetCommit, proof);
}

export function syncMoveError({ branch, target }: CentralBranch, output: string): FactoryError {
  return new FactoryError("failed", `moving ${branch} to ${target} merged into it failed: ${outputTail(output)}`);
}

/**
 * Builds the merges without a worktree, then moves the branch once.
 * - The branch moves through `merge-queue`'s guarded move (`moveBranch`): a checkout of it follows
 * - One that moved meanwhile is read again, `MERGE_ATTEMPTS` times at most
 */
async function syncBranch(central: CentralBranch, targetCommit?: string | null, proof?: SyncProof): Promise<CentralSync> {
  const { repo, branch, target } = central;
  for (let attempt = 1; ; attempt++) {
    const [tip, ofTarget] = await Promise.all([tipOf(repo, branch), targetCommit === undefined ? tipOf(repo, target) : targetCommit]);
    const needsGreenTip = ofTarget !== null && proof !== undefined && !(await isAncestor(runCommand, repo, ofTarget, tip));
    const isUnproven = needsGreenTip && !(await isGreen(repo, target, ofTarget, proof));
    const offers = await offersTo(central, isUnproven ? null : ofTarget);
    const { commit: synced, taken, conflicts } = await mergeOffers(central, tip, offers);
    const unmerged: CentralSync = { tip, merged: 0, conflicts, deferred: isUnproven ? "unproven" : null };
    if (synced === tip) return unmerged;
    const moved = await moveBranch({ exec: runCommand, cleanup: runCommand, timedOut, cwd: repo, branch, commit: synced, before: tip, name: synced });
    // Refused though the branch moved: another sync made the same merge in the same second, so the same commit.
    const isOvertaken = moved.kind === "target_moved" || (moved.kind === "refused" && (await tipOf(repo, branch)) !== tip);
    if (isOvertaken && attempt < MERGE_ATTEMPTS) continue;
    if (moved.kind === "checkout_collides") {
      return { ...unmerged, deferred: "checkout-reset", refusedMove: { files: moved.files, output: moved.output } };
    }
    if (moved.kind !== "moved") throw syncMoveError(central, moved.output);
    return { ...unmerged, tip: synced, merged: await commitCount(repo, tip, taken) };
  }
}

/** A commit a central branch is to take in. */
interface Offer {
  from: SyncConflict["from"];
  /** What the merge commit calls it. */
  label: string;
  commit: string;
}

async function offersTo({ repo, target, sources }: CentralBranch, targetCommit: string | null): Promise<Offer[]> {
  const ofTarget: Offer[] = targetCommit === null ? [] : [{ from: { kind: "target" }, label: target, commit: targetCommit }];
  const ofSources = sources.map(async ({ id, label, ref }): Promise<Offer> => ({ from: { kind: "source", id }, label, commit: await commitOf(repo, ref) }));
  return [...ofTarget, ...(await Promise.all(ofSources))];
}

interface MergedOffers {
  /** `tip` with every offer merged that does not conflict. */
  commit: string;
  /** The offered commits that were merged. */
  taken: string[];
  /** As they are against `commit`. */
  conflicts: SyncConflict[];
}

/** Merges one offer after the other onto `tip`, moving no branch; a conflicting one is left out. */
async function mergeOffers({ repo, branch }: CentralBranch, tip: string, offers: readonly Offer[]): Promise<MergedOffers> {
  const taken: string[] = [];
  let commit = tip;
  let open = offers;
  for (;;) {
    const takenBefore = taken.length;
    const refused: { offer: Offer; files: string[] }[] = [];
    for (const offer of open) {
      if (await isAncestor(runCommand, repo, offer.commit, commit)) continue;
      const merge = await mergeOffer(repo, branch, commit, offer);
      if (merge.commit === null) {
        refused.push({ offer, files: merge.conflicts.sort() });
        continue;
      }
      commit = merge.commit;
      taken.push(offer.commit);
    }
    const isUnchanged = taken.length === takenBefore;
    if (refused.length === 0 || isUnchanged) {
      return { commit, taken, conflicts: refused.map(({ offer, files }) => ({ from: offer.from, commit: offer.commit, files })) };
    }
    // What merged after a refused commit may hold it, or change the files it conflicts on.
    open = refused.map(({ offer }) => offer);
  }
}

/** A fast-forward when `tip` has no commits of its own, else a merge commit: first parent `tip`, second the offer. */
async function mergeOffer(repo: string, branch: string, tip: string, { label, commit }: Offer): Promise<{ commit: string | null; conflicts: string[] }> {
  if (await isAncestor(runCommand, repo, tip, commit)) return { commit, conflicts: [] };
  return mergeCommit(runCommand, repo, tip, commit, `Merge ${label} into ${branch}`);
}

/**
 * Merges the target into the central worktree with its uncommitted changes, unless markers of an earlier merge are left
 * there. Only a chat's branch is synced so, and it has no sources.
 */
async function syncCheckedOut(central: CentralBranch, targetCommit?: string | null, proof?: SyncProof): Promise<CentralSync> {
  const { repo, branch, target, worktree } = central;
  if (worktree === null) throw new Error(`${branch} has no central worktree to merge ${target} into`);
  const tip = await git(runCommand, worktree, ["rev-parse", "HEAD"]);
  const unmerged: CentralSync = { tip, merged: 0, conflicts: [], deferred: null };
  if (targetCommit === null) return unmerged;
  const source = targetCommit ?? (await tipOf(repo, target));
  if (await isAncestor(runCommand, worktree, source, tip)) return unmerged;
  if ((await markedFiles(worktree)).length > 0) return { ...unmerged, deferred: "busy" };
  if (proof !== undefined && !(await isGreen(repo, target, source, proof))) return { ...unmerged, deferred: "unproven" };
  const sync = await syncWorktree(runCommand, worktree, { branch, mainBranch: target }, source);
  if (sync?.isSynced) {
    const synced = await git(runCommand, worktree, ["rev-parse", "HEAD"]);
    return { tip: synced, merged: await commitCount(repo, sync.from, [sync.to]), conflicts: targetConflicts(source, sync.conflicts), deferred: null };
  }
  const conflicts = await commitConflicts(worktree, source);
  // Nothing in the way but a git operation of the agent's own.
  return conflicts.length > 0 ? { ...unmerged, conflicts: targetConflicts(source, conflicts) } : { ...unmerged, deferred: "busy" };
}

function targetConflicts(commit: string, files: string[]): SyncConflict[] {
  return files.length === 0 ? [] : [{ from: { kind: "target" }, commit, files }];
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

/** How many commits `tips` together hold that `from` does not. */
async function commitCount(cwd: string, from: string, tips: readonly string[]): Promise<number> {
  return Number(await git(runCommand, cwd, ["rev-list", "--count", ...tips, `^${from}`]));
}

// ---- a branch's own change ----

/**
 * A commit whose diff to the branch's tip is only what the branch itself changed: `taskBase`, with the commits of the
 * target and the sources the branch holds merged in. With sources it starts on the target's own line
 * (`heldFirstParentCommit`): a source that also landed there is a second merge base, whose lines must not win.
 * - The target's lines where those conflict, so what the branch resolved between them counts as its own change
 * - Creates commits without a ref, moves nothing
 */
export async function ownChangeBase({ repo, branch, target, sources, startedOn }: CentralBranch): Promise<string> {
  const tip = `refs/heads/${branch}`;
  const started = { mainBranch: target, baseSha: startedOn ?? "" };
  if (sources.length === 0) return taskBase(runCommand, repo, started, tip);
  let base = (await stackBase(runCommand, repo, started, tip)) ?? (await heldFirstParentCommit(repo, target, tip));
  for (const commit of await heldCommits({ repo, branch, target, sources })) base = await withCommit(repo, base, commit);
  return base;
}

/**
 * A commit whose diff to the branch's tip is only what the branch itself changed after `since`, a commit of its history:
 * `since` with the commits of the target and the sources the branch holds merged in.
 * - Conflict markers stay where those conflict with `since`, so every resolution of the branch is in the diff
 * - Null when such a conflict leaves a file without markers (one side deleted it, or it is binary): no base shows how the
 *   branch resolved it
 * - Creates commits without a ref, moves nothing
 */
export async function ownChangeBaseSince(central: CentralBranch, since: string): Promise<string | null> {
  let base = since;
  for (const commit of await heldCommits(central)) {
    const merged = await withMarkedCommit(central.repo, base, commit);
    if (merged === null) return null;
    base = merged;
  }
  return base;
}

/** The latest commits of the target and the sources the branch holds, the target's first. */
async function heldCommits({ repo, branch, target, sources }: Pick<CentralBranch, "repo" | "branch" | "target" | "sources">): Promise<string[]> {
  const held: string[] = [];
  for (const ref of [`refs/heads/${target}`, ...sources.map((source) => source.ref)]) {
    // All merge bases: a source that reached the target too leaves the branch with more than one.
    const mergeBases = await git(runCommand, repo, ["merge-base", "--all", `refs/heads/${branch}`, ref]);
    held.push(...mergeBases.split("\n"));
  }
  return held;
}

/** The newest commit of the target's first-parent history that `tip` holds. */
async function heldFirstParentCommit(repo: string, target: string, tip: string): Promise<string> {
  const ahead = await git(runCommand, repo, ["rev-list", "--first-parent", `refs/heads/${target}`, `^${tip}`]);
  const oldestAhead = ahead.split("\n").at(-1);
  return commitOf(repo, oldestAhead ? `${oldestAhead}^` : `refs/heads/${target}`);
}

/** `base` with `commit` merged in, `base`'s lines where both conflict; `base` itself when it holds `commit`. */
async function withCommit(repo: string, base: string, commit: string): Promise<string> {
  if (await isAncestor(runCommand, repo, commit, base)) return base;
  const mergeBase = await git(runCommand, repo, ["merge-base", base, commit]);
  const merged = await mergeTrees(runCommand, repo, mergeBase, base, commit, { prefersOurs: true });
  // Preferring lines settles no file that one side deleted: those are taken from `base` whole.
  const tree = merged.conflicts.length === 0 ? merged.tree : await treeWithPathsOf(runCommand, repo, merged.tree, base, merged.conflicts);
  return commitMerged(repo, tree, base, commit);
}

/** `base` with `commit` merged in, conflict markers left; `base` itself when it holds `commit`, null when a conflict leaves no markers. */
async function withMarkedCommit(repo: string, base: string, commit: string): Promise<string | null> {
  if (await isAncestor(runCommand, repo, commit, base)) return base;
  // The merge bases git finds, as for the branch's own merges: one alone shows conflicts those did not have.
  const merged = await mergeTrees(runCommand, repo, null, base, commit);
  const marked = merged.conflicts.length === 0 ? [] : await conflictMarkerFiles(runCommand, repo, base, merged.tree);
  const isEveryConflictMarked = merged.conflicts.every((path) => marked.includes(path));
  return isEveryConflictMarked ? commitMerged(repo, merged.tree, base, commit) : null;
}

/** A commit of `tree` without a ref: `commit` merged into `base`. */
function commitMerged(repo: string, tree: string, base: string, commit: string): Promise<string> {
  return git(runCommand, repo, ["commit-tree", "--no-gpg-sign", tree, "-p", base, "-p", commit, "-m", "factory: what a central branch builds on"]);
}

// ---- a checkout someone works in ----

export interface WorktreeSync {
  /** The branch's base before the sync: the merge-base of HEAD and the synced commit. */
  from: string;
  /** The synced commit: the branch's base now. */
  to: string;
  /** False when HEAD itself conflicts with `to`: nothing was synced. */
  isSynced: boolean;
  /** Files of the working tree left with conflict markers, or those HEAD conflicts in when not synced; sorted. */
  conflicts: string[];
}

/**
 * Merges `commit` into the worktree `root`; null when HEAD holds it already or a git operation is in
 * progress. A merge, never a rebase: the branch's base becomes the synced commit, so its squash stays its own work.
 * - HEAD becomes a merge commit built without the worktree. A commit never holds markers: when HEAD itself conflicts
 *   with `commit`, nothing is synced and the conflict is answered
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
  if (headMerge.conflicts.length > 0) return { from, to: commit, isSynced: false, conflicts: headMerge.conflicts.sort() };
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
  return { from, to: commit, isSynced: true, conflicts: workMerge.conflicts.sort() };
}

/** Makes `tree` the working tree and moves the checked-out branch to `commit`, whose tree becomes the index. */
async function placeTree(exec: Exec, root: string, commit: string, tree: string): Promise<void> {
  await git(exec, root, ["read-tree", "-u", "--reset", tree]);
  await git(exec, root, ["update-ref", "HEAD", commit]);
  await git(exec, root, ["reset", "-q", commit]);
}

// ---- every branch that builds on another ----

/** What a kind hands in for its central branches. */
export interface SyncHooks {
  /** Its central branches of `repo` that may take a merge now, with their sources. */
  openBranches(repo: string): Promise<CentralBranch[]>;
  /**
   * Syncs `central` with its target's `commit` and its sources in the kind's own way, for one that must look at its
   * record again first; answers what the sync did, null when there was none. Default: `syncCentral`.
   * - `commit` merges as it is: the run judged it
   * - null: the target's tip is not green. The sources still merge, and the kind may settle what its record says
   */
  syncOwn?(central: CentralBranch, commit: string | null, env: RunnerEnv): Promise<CentralSync | null>;
  /**
   * Called after a sync that left conflicts, before `afterSync`; makes them work of the kind. May be called again for
   * the same conflict: it does nothing when its work exists.
   */
  settle?(central: CentralBranch, conflicts: readonly SyncConflict[], env: RunnerEnv): Promise<void>;
  /** Called after each look at `central`, also when nothing merged: its own work may have moved its tip. */
  afterSync?(central: CentralBranch, env: RunnerEnv): Promise<void>;
}

export interface SyncRun {
  /** The kinds the run reaches; branches that do not build on each other in this order. */
  kinds: readonly SyncHooks[];
  landed: LandedCommits;
  /** The session told of the end of a proof the run starts. */
  origin?: string | null;
}

/**
 * Syncs every open branch that has `start` as target or source, then those that build on these, each once and after
 * everything it builds on.
 * - One run per start branch at a time, and at most one that waits for it: a call that finds one waiting returns at once,
 *   since that one reads all tips after this move
 * - A branch that fails is logged and holds back no other; a failure before any is reached is thrown
 */
export async function syncDependents(repo: string, start: string, env: RunnerEnv, run: SyncRun): Promise<void> {
  const { primary, gitDir } = await primaryCheckout(runCommand, repo);
  if (!(await localBranchExists(primary, start))) return;
  const lock = join(gitDir, `factory-sync-${encodeURIComponent(start)}.lock`);
  const waitingLock = `${lock}.waiting`;
  // A process that dies while it waits leaves a stale lock, which the next call takes over.
  const isOnlyWaiting = await takeFreeLock(waitingLock, `a sync of ${start} waits`);
  if (!isOnlyWaiting) return;
  await withLock(lock, `a sync of ${start} runs`, Infinity, async () => {
    // Before the first tip is read: a move from here on needs a further run.
    await unlockFile(waitingLock);
    await syncOpenBranches(primary, start, env, run);
  });
}

/** Takes the lock file for this process; false when a live process holds it. */
async function takeFreeLock(path: string, busy: string): Promise<boolean> {
  try {
    await lockFile(path, busy);
    return true;
  } catch (error) {
    if (isBusy(error)) return false;
    throw error;
  }
}

async function syncOpenBranches(repo: string, start: string, env: RunnerEnv, run: SyncRun): Promise<void> {
  const open = await openBranches(repo, run.kinds);
  const { ordered, unplaceable } = dependentsInOrder(start, open);
  for (const { central } of unplaceable) logFailure(central, new Error("skipped, it is part of a loop of branches or builds on one"));

  const openNames = new Set(open.map(({ central }) => central.branch));
  const greenTips = new Map([[start, await greenTip(repo, start, ordered, env, run)]]);
  const targetCommit = async (target: string): Promise<string | null> => {
    const judged = greenTips.get(target);
    if (judged !== undefined) return judged;
    if (openNames.has(target)) return tipOf(repo, target);
    const tip = await greenTip(repo, target, ordered, env, run);
    greenTips.set(target, tip);
    return tip;
  };
  for (const branch of ordered) await syncOpenBranch(branch, () => targetCommit(branch.central.target), env);
}

/** Syncs one branch and lets its kind follow up; every failure is only logged. */
async function syncOpenBranch({ central, hooks }: OpenBranch, targetCommit: () => Promise<string | null>, env: RunnerEnv): Promise<void> {
  try {
    const commit = await targetCommit();
    const sync = hooks.syncOwn === undefined ? await syncCentral(central, commit) : await hooks.syncOwn(central, commit, env);
    const conflicts = sync?.conflicts ?? [];
    if (conflicts.length > 0) await hooks.settle?.(central, conflicts, env);
  } catch (error) {
    logFailure(central, error);
  }
  try {
    await hooks.afterSync?.(central, env);
  } catch (error) {
    logFailure(central, error);
  }
}

type OpenBranch = { central: CentralBranch; hooks: SyncHooks };

async function openBranches(repo: string, kinds: readonly SyncHooks[]): Promise<OpenBranch[]> {
  const perKind = await Promise.all(kinds.map(async (hooks) => (await hooks.openBranches(repo)).map((central) => ({ central, hooks }))));
  return perKind.flat();
}

interface SyncOrder {
  /** Each after everything of the run it builds on. */
  ordered: OpenBranch[];
  /** Those in a loop, and those that build on one. */
  unplaceable: OpenBranch[];
}

/** The branches that build on `start`, directly or through others. */
function dependentsInOrder(start: string, branches: readonly OpenBranch[]): SyncOrder {
  const ordered: OpenBranch[] = [];
  let unplaced = dependentsOf(start, branches);
  for (;;) {
    const unplacedRefs = refsOf(unplaced);
    const placeable = unplaced.filter((branch) => !buildsOnAny(branch, unplacedRefs));
    if (placeable.length === 0) return { ordered, unplaceable: unplaced };
    ordered.push(...placeable);
    unplaced = unplaced.filter((branch) => !placeable.includes(branch));
  }
}

function dependentsOf(start: string, branches: readonly OpenBranch[]): OpenBranch[] {
  let dependents: OpenBranch[] = [];
  for (;;) {
    const reachedRefs = refsOf(dependents).add(branchRef(start));
    const reached = branches.filter((branch) => buildsOnAny(branch, reachedRefs));
    if (reached.length === dependents.length) return dependents;
    dependents = reached;
  }
}

function refsOf(branches: readonly OpenBranch[]): Set<string> {
  return new Set(branches.map(({ central }) => branchRef(central.branch)));
}

function buildsOnAny({ central: { target, sources } }: OpenBranch, refs: ReadonlySet<string>): boolean {
  return refs.has(branchRef(target)) || sources.some(({ ref }) => refs.has(ref));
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

function logFailure({ branch }: CentralBranch, error: unknown): void {
  console.error(`factory: syncing ${branch}: ${errorText(error)}`);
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
  /** Whether the wave's task resolves a conflict of the wave. */
  isWaveConflictTask(waveId: string, taskId: string): Promise<boolean>;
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
  /** False: in place of the diff, the command that shows it. */
  isDiffIncluded?: boolean;
}

/**
 * The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged
 * in `from..to` with the specifications they served, the subjects of the commits touching `files`, then each file's
 * diff, cut at `SYNC_DIFF_LINES` in total; a file cut or left out is named with the `git diff` that shows it.
 * Without `isDiffIncluded`, one `git diff` of all `files` stands in place of the diffs.
 */
export async function syncMessage({ cwd, from, to, files, conflicts, isDiffIncluded = true }: SyncMessageInput, { servedSpecifications }: Pick<SyncRecords, "servedSpecifications">): Promise<string> {
  const range = `${from.slice(0, 8)}..${to.slice(0, 8)}`;
  const sections = [`The commits ${range} of your source branch were merged into your branch; they change files your work touches or imports.`];
  if (conflicts.length > 0) {
    sections.push(`Conflicts: these files hold conflict markers. Resolving them is the first work, before your own:\n${bulletList(conflicts)}`);
  }
  const served = await servedSpecifications(cwd, from, to);
  if (served.length > 0) sections.push(`Specifications the merged waves served:\n${bulletList(served)}`);
  sections.push(`Changed files that matter to your work:\n${bulletList(files)}`);
  sections.push(`Commits on them:\n${await commitSubjects(runCommand, cwd, from, to, files)}`);
  sections.push(isDiffIncluded ? await cappedDiffs(cwd, from, to, files) : `Their diff:\ngit diff ${from} ${to} -- ${files.map(shellWord).join(" ")}`);
  return sections.join("\n\n");
}

/** `path` as one word of a shell command, quoted where the shell would read it otherwise. */
function shellWord(path: string): string {
  return /^[\w./-]+$/.test(path) ? path : `'${path.replaceAll("'", "'\\''")}'`;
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
