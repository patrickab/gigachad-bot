/**
 * Creates and removes central branches (contract central-branch): `forkCentral` and `cleanUpCentral`, for every kind.
 * - The kinds keep their records and locks, and the refusals only they know: a caller holds its record's lock or claim
 *   around both calls, nothing here locks
 * - A fork leaves all or nothing: the kind writes its record in the `record` step, whose failure undoes the fork. What
 *   the undo cannot remove is named in the thrown error
 * - A fork never takes over a branch by itself, it may be another process's: what a cut-off fork left goes first,
 *   through `removeLeftover`
 * - A clean-up drops no work: a branch its target may lack commits of stays (`isBranchKept`), uncommitted changes are
 *   committed or refused (`rules.openWorkAtCleanUp`). Only the undo of a fork made in the same call does not look:
 *   nobody worked there yet
 * - `git branch -D` refuses a branch a worktree has checked out, so the checkout is always freed before the branch
 * - A central branch without a worktree of its own can still be checked out in the pi-slot of a runner that died
 *   (`detachOrphanedBranch`)
 */
import { existsSync } from "node:fs";
import { realpath } from "node:fs/promises";
import { machineSettings } from "machine-settings";
import { git, isAncestor, removeWorktree, snapshotTree, worktreeChanges } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { attemptUndo, errorText, FactoryError, withLeftovers } from "../base/util.ts";
import { lookPiSlots, pinnedSlot, pinSlot, unpinSlot, type SlotOwner } from "../pool/pi-slots.ts";
import { createWorktree, localBranchExists } from "../task/launch.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import type { CentralBranch } from "./central.ts";

/** The central branch to create; whether it gets a worktree says `rules.checkout`. */
export interface CentralFork extends Omit<CentralBranch, "worktree" | "sources" | "startedOn"> {
  /**
   * string -> the commit-ish the new branch starts at
   * null -> the branch exists and is gone on with; a failed fork keeps it
   */
  base: string | null;
}

export interface CentralCleanUp {
  /** The branch's last commit, open work included; null when the branch was gone already. */
  tip: string | null;
  /** The branch stays, since the target lacks commits of it. */
  isBranchKept: boolean;
}

export interface CleanUpOptions {
  /** The branch landed. Open work left by then was edited during the landing. */
  isLanded?: boolean;
  /** The message open work is committed with, for a kind that commits it. */
  openWorkMessage?: string;
}

/** The pool names the holder of every pinned slot a workspace. */
const pinOwner = (id: string): SlotOwner => ({ kind: "workspace", id });

/**
 * Creates the branch at `base`, with its worktree, and runs `record` on it; answers what `record` does, else the branch.
 * - `refused` for a branch that exists, `not_found` for an unknown base, `busy` without a free pi-slot
 * - A failure, also one of `record`, leaves neither branch nor worktree, or its error names what is left
 */
export async function forkCentral(fork: CentralFork): Promise<CentralBranch>;
export async function forkCentral<Recorded>(fork: CentralFork, record: (central: CentralBranch) => Promise<Recorded>): Promise<Recorded>;
export async function forkCentral<Recorded>(
  fork: CentralFork,
  record?: (central: CentralBranch) => Promise<Recorded>,
): Promise<CentralBranch | Recorded> {
  await requireForkable(fork);
  const { base, ...identity } = fork;
  const { repo, branch, rules } = fork;
  // An own worktree is created together with its branch.
  if (base !== null && rules.checkout !== "own-worktree") await git(runCommand, repo, ["branch", branch, base]);
  try {
    // A branch just forked builds on its target alone.
    const central: CentralBranch = { ...identity, sources: [], startedOn: null, worktree: await createCheckout(fork) };
    return record === undefined ? central : await record(central);
  } catch (error) {
    throw withLeftovers(error, await undoFork(fork));
  }
}

async function requireForkable({ repo, branch, base }: CentralFork): Promise<void> {
  const isExisting = await localBranchExists(repo, branch);
  if (base === null) {
    if (!isExisting) throw new FactoryError("not_found", `${repo} has no local branch ${branch} to go on with`);
    return;
  }
  if (isExisting) throw new FactoryError("refused", `${repo} has a branch ${branch} already`);
  const resolved = await runCommand(["git", "rev-parse", "--verify", "--quiet", `${base}^{commit}`], { cwd: repo });
  if (resolved.exitCode !== 0) throw new FactoryError("not_found", `${repo} has no commit ${base} to fork ${branch} from`);
}

/** The path of the central worktree; null for a kind without one. */
async function createCheckout({ id, repo, branch, base, rules }: CentralFork): Promise<string | null> {
  switch (rules.checkout) {
    case "none":
      return null;
    case "own-worktree":
      if (base === null) throw new FactoryError("invalid", `${branch}: a worktree outside the pool is only created with a new branch`);
      return createWorktree(runCommand, repo, branch, base);
    case "pinned-slot": {
      const slot = await pinSlot({ repo, checkout: { branch }, owner: pinOwner(id), saveDeadHolderWork: saveDeadTaskWork });
      if (slot !== null) return slot.dir;
      const { agentSlots } = machineSettings();
      throw new FactoryError("busy", `no free pi-slot within the machine's cap of ${agentSlots}: try again once a task, wave or workspace frees one`);
    }
  }
}

/** Never throws: resolves with what it could not undo. */
async function undoFork(fork: CentralFork): Promise<string[]> {
  const { repo, branch, base } = fork;
  const leftovers: string[] = [];
  await attemptUndo(leftovers, `the checkout of ${branch} in ${repo}`, () => freeCheckout(fork));
  // A branch that was gone on with stays.
  if (base === null) return leftovers;
  await attemptUndo(leftovers, `the branch ${branch} in ${repo}`, async () => {
    if (await localBranchExists(repo, branch)) await deleteBranch(fork);
  });
  return leftovers;
}

/**
 * Frees the central worktree and deletes the branch, unless the target lacks commits of it (`isBranchKept`).
 * - Idempotent: what is gone already is no failure
 * - Uncommitted changes that git does not ignore are committed first, or `refused` with everything left as it was
 * - A worktree outside the pool stays with a branch that is kept
 * - Finds the worktree itself, so `central.worktree` may be null for what a cut-off fork left
 */
export async function cleanUpCentral(central: CentralBranch, options: CleanUpOptions = {}): Promise<CentralCleanUp> {
  const { repo, branch, rules } = central;
  const isLanded = options.isLanded ?? false;
  if (rules.openWorkAtCleanUp === "commit") await commitOpenWork(central, options.openWorkMessage ?? `chore: open work of ${branch}`);
  if (rules.openWorkAtCleanUp === "refuse") await requireNoOpenWork(central);
  if (!(await localBranchExists(repo, branch))) {
    await freeCheckout(central);
    return { tip: null, isBranchKept: false };
  }

  const tip = await git(runCommand, repo, ["rev-parse", `refs/heads/${branch}`]);
  // Only merges move a branch without a checkout, and its landing keeps them under a ref: the target lacks them after
  // the squashed landing of an earlier release.
  const isTakenByLanding = isLanded && rules.checkout === "none";
  const isBranchKept = !isTakenByLanding && !(await isHeldByTarget(central, tip));
  const isWorktreeKept = isBranchKept && rules.checkout === "own-worktree";
  if (!isWorktreeKept) await freeCheckout(central);
  if (!isBranchKept) await deleteBranch(central);
  return { tip, isBranchKept };
}

async function requireNoOpenWork({ repo, branch }: CentralBranch): Promise<void> {
  const worktree = await ownWorktree({ repo, branch });
  // A folder that is gone holds nothing to lose.
  if (worktree === null || !existsSync(worktree) || !(await worktreeChanges(runCommand, worktree, true))) return;
  throw new FactoryError("refused", `the worktree ${worktree} of ${branch} holds uncommitted changes: move them elsewhere or discard them, then try again`);
}

/** Cleans up what a cut-off fork left under the name of a new central branch; `refused` when it holds work its target lacks. */
export async function removeLeftover(leftover: Omit<CentralBranch, "sources" | "startedOn">): Promise<void> {
  const { isBranchKept } = await cleanUpCentral({ ...leftover, sources: [], startedOn: null });
  const { repo, branch, target } = leftover;
  if (isBranchKept) throw new FactoryError("refused", `${repo} has a branch ${branch} already, with commits ${target} lacks`);
}

/** Whether the target holds `commit` and every commit before it; a deleted target holds none. */
export async function isHeldByTarget({ repo, target }: Pick<CentralBranch, "repo" | "target">, commit: string): Promise<boolean> {
  return (await localBranchExists(repo, target)) && (await isAncestor(runCommand, repo, commit, `refs/heads/${target}`));
}

/** The worktree outside the pool that has the branch checked out; null when none has. */
async function ownWorktree({ repo, branch }: Pick<CentralBranch, "repo" | "branch">): Promise<string | null> {
  const path = await git(runCommand, repo, ["for-each-ref", "--format=%(worktreepath)", `refs/heads/${branch}`]);
  return path === "" ? null : path;
}

async function freeCheckout({ id, repo, branch, rules }: Pick<CentralBranch, "id" | "repo" | "branch" | "rules">): Promise<void> {
  switch (rules.checkout) {
    case "none":
      return detachOrphanedBranch(repo, branch);
    case "own-worktree": {
      const worktree = await ownWorktree({ repo, branch });
      if (worktree !== null) await removeWorktree(runCommand, repo, worktree);
      return;
    }
    case "pinned-slot":
      return unpinSlot(pinOwner(id));
  }
}

async function deleteBranch({ repo, branch }: Pick<CentralBranch, "repo" | "branch">): Promise<void> {
  try {
    await git(runCommand, repo, ["branch", "-D", branch]);
  } catch (error) {
    throw new FactoryError("failed", `deleting the branch ${branch} failed: ${errorText(error)}`);
  }
}

/** The pinned slot's files as a commit on the branch's tip, without touching index or files; nothing when they match the tip. */
async function commitOpenWork({ id, repo, branch }: CentralBranch, message: string): Promise<void> {
  // Once unpinned, the folder may hold another owner's files.
  const slot = await pinnedSlot(pinOwner(id));
  if (slot === null) return;
  const branchRef = `refs/heads/${branch}`;
  const tip = await git(runCommand, repo, ["rev-parse", branchRef]);
  const tree = await snapshotTree(runCommand, slot.dir);
  if (tree === (await git(runCommand, repo, ["rev-parse", `${tip}^{tree}`]))) return;
  const commit = await git(runCommand, repo, ["commit-tree", "--no-gpg-sign", tree, "-p", tip, "-m", message]);
  await git(runCommand, repo, ["update-ref", "-m", "factory: open work at clean-up", branchRef, commit, tip]);
}

/** A slot folder that is gone (half removed) matches nothing. */
function missingFolderAsNull(error: NodeJS.ErrnoException): null {
  if (error.code !== "ENOENT") throw error;
  return null;
}

/**
 * Detaches HEAD in the pi-slot folder that has `branch` checked out while no live process holds its lease (a wave
 * runner died holding its review folder), so `git branch -D` may delete the branch.
 */
export async function detachOrphanedBranch(repo: string, branch: string): Promise<void> {
  const list = await git(runCommand, repo, ["worktree", "list", "--porcelain"]);
  const holder = list.split("\n\n").find((block) => block.split("\n").includes(`branch refs/heads/${branch}`));
  if (holder === undefined) return;
  const folder = holder.split("\n")[0].replace(/^worktree /, "");
  const { slots } = await lookPiSlots();
  const resolvedFolder = await realpath(folder);
  const isOrphanedSlot = (
    await Promise.all(
      slots.map(async ({ slot, owner }) => owner === null && (await realpath(slot.dir).catch(missingFolderAsNull)) === resolvedFolder),
    )
  ).some(Boolean);
  if (!isOrphanedSlot) return;
  await git(runCommand, folder, ["checkout", "--quiet", "--detach"]);
}
