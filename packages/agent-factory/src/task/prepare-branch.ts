/**
 * Prepares a branch for landing in its worktree: commits it, squashes it onto its base, brings the target in, drops
 * acceptance tests. Saves the work of a stopped or dead task (`saveDeadTaskWork`, which the pi-slot pool runs).
 * - A wave's or plan's branch, and one with merge commits of its own, gets the target merged in, never rebased: other
 *   branches hold its commits, and resolved conflicts would return
 * - No git step leaves a checkout half merged: uncommitted changes that do not apply back reset it to before, restored.
 *   A rebase that cannot be aborted throws, naming the folder it is open in
 * - A coder's scratch files (`createScratchFolder`) are ignored by git: no commit, diff or list of changed files holds them
 * - Work not to be committed is kept under `refs/factory/tasks/<task id>/unsaved/`; a failed save throws: keep the folder
 */
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { loadTaskFiles } from "../base/config.ts";
import {
  abortLeftoverRebase,
  addAllArgs,
  assertCheckoutReady,
  git,
  heldTargetCommit,
  mergeCommit,
  mergeTrees,
  nulList,
  rebaseInProgress,
  snapshotCommit,
  stackInHistory,
  targetMergeBase,
  targetMoved,
  taskBase,
  treeWithPathsOf,
  worktreeChanges,
} from "../base/git.ts";
import { isRegisteredWorktree } from "../pool/pi-slots-folder.ts";
import type { PiSlot, SlotOwner } from "../pool/pi-slots.ts";
import { runCommand, type CommandResult, type Exec } from "../base/run.ts";
import { sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { SCRATCH_FOLDER } from "../agents/prompts.ts";
import { SCOUT_SNAPSHOT_REFS } from "../agents/scouts.ts";
import { passed, rebuild, type Task } from "./state.ts";
import { readTask } from "./tasks.ts";
import { attemptUndo, errorText, FactoryError, outputTail, withLeftovers } from "../base/util.ts";

/** A task as a merge takes it, also a wave or a plan landing: its agents play no part in a merge. */
export type MergedTask = Omit<Task, "agents">;

/** Creates the worktree's scratch folder; its own `.gitignore` ignores everything in it, so no shared git setting changes. */
export async function createScratchFolder(worktree: string): Promise<void> {
  const folder = join(worktree, SCRATCH_FOLDER);
  await mkdir(folder, { recursive: true });
  await writeFile(join(folder, ".gitignore"), "*\n");
}

/** Commits the task worktree (`commitWorktree`) and squashes its branch onto its base (`squashOntoBase`). */
export async function prepareTaskBranch(exec: Exec, root: string, task: MergedTask, protectedGlobs: string[], message = task.title): Promise<void> {
  await commitWorktree(exec, root, message, protectedGlobs);
  await squashOntoBase(exec, root, task, message);
}

/**
 * Commits a stopped task's work in `root` on its branch, but its protected paths. Null when committed or nothing to
 * commit; the reason, and no commit, when the checkout is not ready: what becomes of its work is the caller's to say.
 */
export async function commitRestingWork(exec: Exec, root: string, task: MergedTask): Promise<string | null> {
  try {
    await assertCheckoutReady(exec, root, task.branch);
  } catch (error) {
    return errorText(error);
  }
  const { config } = await loadTaskFiles(exec, root, await taskBase(exec, root, task));
  await commitWorktree(exec, root, "chore: the task's work at rest", config.protected);
  return null;
}

/** `commitRestingWork` for the task `taskId` as its session records it; why nothing was committed, else null. */
async function commitDeadTaskWork(root: string, taskId: string): Promise<string | null> {
  const record = await readTask(taskId).catch(() => undefined);
  const session = record === undefined ? null : await sessionFile({ dir: record.sessionDir, id: record.sessionId });
  const task = rebuild(await sessionEntries(session, "factory-task"))?.task;
  if (task === undefined) return `no factory-task entry of task ${taskId}`;
  return await commitRestingWork(runCommand, root, task);
}

/** Where a rebase or merge holds the uncommitted changes it stashed, under the git dir. */
const AUTOSTASH_PATHS = ["rebase-merge/autostash", "rebase-apply/autostash", "MERGE_AUTOSTASH"];

/**
 * Keeps what a reset of `root` would lose (uncommitted changes, autostashes, commits only HEAD holds) as commits under
 * refs of the task's own, without touching branch, index or files; the refs, none when nothing would be lost.
 */
async function keepUnsavedWork(exec: Exec, root: string, taskId: string): Promise<string[]> {
  const gitPathArgs = AUTOSTASH_PATHS.flatMap((path) => ["--git-path", path]);
  const autostashFiles = (await git(exec, root, ["rev-parse", "--path-format=absolute", ...gitPathArgs])).split("\n").filter(existsSync);
  const commits = await Promise.all(autostashFiles.map(async (file) => (await readFile(file, "utf8")).trim()));
  const hasUncommittedChanges = await worktreeChanges(exec, root, true);
  const refsHoldingHead = (await git(exec, root, ["for-each-ref", "--format=%(refname)", "--contains", "HEAD"])).split("\n");
  // A scout's ref does not count: it goes when the scout ends.
  const isHeadKept = refsHoldingHead.some((ref) => ref !== "" && !ref.startsWith(SCOUT_SNAPSHOT_REFS));
  if (hasUncommittedChanges || !isHeadKept) commits.push(await snapshotCommit(exec, root, `chore: the unsaved work of task ${taskId}`));

  const refs: string[] = [];
  for (const commit of commits) {
    // Named by its commit, so no later save overwrites it.
    const ref = `refs/factory/tasks/${taskId}/unsaved/${commit}`;
    await git(exec, root, ["update-ref", "-m", "factory: the unsaved work of a dead task", ref, commit]);
    refs.push(ref);
  }
  return refs;
}

/**
 * Saves a dead task holder's work before the pool resets or removes its folder: committed on its branch (contract
 * task-branch), or kept under a ref (`keepUnsavedWork`) when there is a reason not to commit. Throws, so the folder is
 * kept, when the commit or the keeping fails.
 */
export async function saveDeadTaskWork(slot: PiSlot, deadHolder: SlotOwner): Promise<void> {
  if (deadHolder.kind !== "task") return;
  // A holder that died while its folder was prepared left no worktree, and so no work.
  const isWorktree = existsSync(join(slot.dir, ".git")) && (await isRegisteredWorktree(slot.repo, slot.dir));
  if (!isWorktree) return;
  try {
    const reason = await commitDeadTaskWork(slot.dir, deadHolder.id);
    if (reason === null) return;
    const refs = await keepUnsavedWork(runCommand, slot.dir, deadHolder.id);
    if (refs.length > 0) console.error(`pi-slot ${slot.id}: the work of task ${deadHolder.id} is kept under ${refs.join(", ")}, not on its branch: ${reason}`);
  } catch (error) {
    throw new FactoryError("failed", `pi-slot folder, save the dead task holder's work: ${errorText(error)}`);
  }
}

/**
 * Rebases the branch of `root` onto `mainBranch`. A conflicting rebase is aborted with `cleanup` and its conflicting
 * files returned, else null. Any other failure throws. `--autostash` carries what is not committed (protected paths)
 * over the rebase; when it does not apply back, the branch is reset to its commit before with them restored, and throws.
 */
export async function rebaseWorktree(exec: Exec, cleanup: Exec, root: string, mainBranch: string, stack: string | null = null): Promise<string[] | null> {
  // From a stack commit only the task's own commits are replayed: the predecessors' land on the target in their own form.
  const ontoArgs = stack === null ? [`refs/heads/${mainBranch}`] : ["--onto", `refs/heads/${mainBranch}`, stack];
  const headBefore = await git(exec, root, ["rev-parse", "HEAD"]);
  const started = await exec(["git", "rebase", "--autostash", ...ontoArgs], { cwd: root });
  const rebase = await continueResolved(exec, cleanup, root, stack ?? `refs/heads/${mainBranch}`, mainBranch, started);
  if (passed(rebase)) {
    // An autostash that did not apply cleanly leaves conflict markers and the stash: on the commit before it applies.
    const unmerged = nulList(await git(exec, root, ["diff", "--name-only", "--diff-filter=U", "-z"]));
    if (unmerged.length === 0) return null;
    await git(cleanup, root, ["reset", "-q", "--hard", headBefore]);
    await git(cleanup, root, ["stash", "pop", "-q", "--index"]);
    const branch = await git(cleanup, root, ["branch", "--show-current"]);
    throw new Error(
      `the autostash did not apply after the rebase onto ${mainBranch}: ${branch} in ${root} was reset to ${headBefore} with its uncommitted changes restored, they conflict on ${unmerged.join(", ")}`,
    );
  }
  const conflicts = (await rebaseInProgress(cleanup, root)) ?? [];
  const leftovers: string[] = [];
  await attemptUndo(leftovers, `a rebase still open in ${root}`, () => abortLeftoverRebase(cleanup, root));
  if (conflicts.length > 0 && !rebase.killed && leftovers.length === 0) return conflicts;
  throw withLeftovers(new Error(`rebase onto ${mainBranch} failed: ${outputTail(rebase.output)}`), leftovers);
}

/**
 * Brings the target into the branch of `root`; the conflicting files, else null.
 * - A branch holding the target stays as it is
 * - One whose commits others hold (`keepCommits`: a wave, a plan) or with merge commits of its own gets the target merged in
 * - Any other is rebased; from a stack commit only its own commits replay
 * - A stacked branch with merge commits holds the predecessors' changes as they were when it started, not as they
 *   landed: its merge takes out what the target does not hold of them, also when the branch holds the target already
 *   (`withoutStackLeftovers`)
 */
export async function integrateTarget(exec: Exec, cleanup: Exec, root: string, task: MergedTask, keepCommits = false): Promise<string[] | null> {
  const holdsTarget = !(await targetMoved(exec, root, task));
  const stack = await stackInHistory(exec, root, task);
  if (holdsTarget && stack === null) return null;

  const target = `refs/heads/${task.mainBranch}`;
  const hasMergeCommits = Number(await git(exec, root, ["rev-list", "--merges", "--count", `${target}..HEAD`])) > 0;
  if (!keepCommits && !hasMergeCommits) return rebaseWorktree(exec, cleanup, root, task.mainBranch, stack);

  const head = await git(exec, root, ["rev-parse", "HEAD"]);
  const message = `Merge ${task.mainBranch} into ${task.branch}`;
  // Without a stack commit git finds the merge bases: there are several once an upstream's commits came in both ways.
  const mergeBase = stack === null ? undefined : await targetMergeBase(exec, root, task);
  const { commit, conflicts } = holdsTarget && mergeBase !== undefined
    ? { commit: await withoutStackLeftovers(exec, root, mergeBase, head, target, message), conflicts: [] }
    : await mergeCommit(exec, root, head, target, message, mergeBase);
  if (commit === null) return conflicts;
  if (commit !== head) await git(exec, root, ["merge", "--ff-only", "--quiet", commit]);
  return null;
}

/**
 * `head`, which holds `target`, without what `target` lacks of its stack's changes: a merge commit on `head`, `head`
 * itself when nothing goes. What the branch changed of them stays as the branch has it: no conflict is left to solve.
 */
async function withoutStackLeftovers(exec: Exec, root: string, mergeBase: string, head: string, target: string, message: string): Promise<string> {
  const merged = await mergeTrees(exec, root, mergeBase, head, target, { prefersOurs: true });
  // Preferring lines settles no file that one side deleted: those are taken from `head` whole.
  const tree = merged.conflicts.length === 0 ? merged.tree : await treeWithPathsOf(exec, root, merged.tree, head, merged.conflicts);
  if (tree === (await git(exec, root, ["rev-parse", `${head}^{tree}`]))) return head;
  return git(exec, root, ["commit-tree", "--no-gpg-sign", tree, "-p", head, "-p", target, "-m", message]);
}

/**
 * A rebase that stopped although git's rerere staged a recorded resolution for every conflict: no unmerged path, no
 * conflict marker in what is staged. Continues it, once per commit of the branch at most, while it stops that way, and
 * logs the files so resolved. Answers the last rebase command's result; any other state is left as it is for the
 * caller (a stop on unmerged paths, a killed command, a failure), which aborts the rebase as before.
 */
async function continueResolved(exec: Exec, cleanup: Exec, root: string, upstream: string, mainBranch: string, rebase: CommandResult): Promise<CommandResult> {
  try {
    let left: number | null = null;
    while (!passed(rebase) && !rebase.killed) {
      const open = await rebaseInProgress(cleanup, root);
      if (open === null || open.length > 0) return rebase;
      const staged = nulList(await git(cleanup, root, ["diff", "--cached", "--name-only", "-z"]));
      if (staged.length === 0) return rebase;
      const check = await cleanup(["git", "diff", "--cached", "--check"], { cwd: root });
      if (check.output.includes("leftover conflict marker")) return rebase;
      left ??= Number(await git(cleanup, root, ["rev-list", "--count", `${upstream}..ORIG_HEAD`]));
      if (!(left > 0)) return rebase;
      left--;
      console.error(`merge: the rebase onto ${mainBranch} in ${root} stopped on conflicts git's rerere resolved, continuing: ${staged.join(", ")}`);
      // Committed here: `--continue` would clean the message up and drop its lines starting with `#`.
      await git(exec, root, ["commit", "--quiet", "--no-verify", "--no-gpg-sign", "--cleanup=verbatim", "-C", "REBASE_HEAD"]);
      rebase = await exec(["git", "rebase", "--continue"], { cwd: root, env: { GIT_EDITOR: "true" } });
    }
  } catch (error) {
    console.error(`merge: looking at the stopped rebase onto ${mainBranch} in ${root}: ${errorText(error)}`);
  }
  return rebase;
}

/**
 * Makes the task branch one commit on top of its base (`taskBase`), of the tree it holds now. A rebase then conflicts
 * only on what the task changes in net, and a merge of the main branch the coder made is folded in. A stack commit stays
 * the base also after such a merge: the rebase off it is what leaves the stack's changes behind. A conflict task's
 * commit sits on the target commit its branch holds: on the one with the markers, it would conflict with every target.
 */
export async function squashOntoBase(exec: Exec, root: string, task: MergedTask, message: string): Promise<void> {
  const head = await git(exec, root, ["rev-parse", "HEAD"]);
  const isConflictTask = task.mergesIn !== undefined;
  const base = isConflictTask ? await heldTargetCommit(exec, root, task) : ((await stackInHistory(exec, root, task)) ?? (await taskBase(exec, root, task)));
  if (head === base) return;
  const oneCommit = (await git(exec, root, ["rev-list", "--parents", "-n", "1", "HEAD"])) === `${head} ${base}`;
  if (oneCommit && (await git(exec, root, ["show", "-s", "--format=%B", "HEAD"])) === message) return;
  const commit = await git(exec, root, ["commit-tree", "--no-gpg-sign", `${head}^{tree}`, "-p", base, "-m", message]);
  await git(exec, root, ["update-ref", "-m", `factory: squash ${task.branch}`, "HEAD", commit, head]);
}

/** 0 means nothing staged, 1 something. Any other exit is a git failure, never "nothing to commit". */
async function hasStagedChanges(exec: Exec, root: string): Promise<boolean> {
  const staged = await exec(["git", "diff", "--cached", "--quiet"], { cwd: root });
  if (staged.killed || (staged.exitCode !== 0 && staged.exitCode !== 1)) throw new Error(`git diff --cached: ${outputTail(staged.output)}`);
  return staged.exitCode === 1;
}

/** Commits everything in the task worktree but protected paths with `message`. Returns HEAD, also when there was nothing to commit. */
async function commitWorktree(exec: Exec, root: string, message: string, protectedGlobs: string[]): Promise<string> {
  await git(exec, root, [...(await addAllArgs(exec, root)), ...protectedGlobs.map((glob) => `:(exclude,glob)${glob}`)]);
  if (await hasStagedChanges(exec, root)) await git(exec, root, ["commit", "--quiet", "--no-verify", "--no-gpg-sign", "-m", message]);
  return git(exec, root, ["rev-parse", "HEAD"]);
}

/** Commit the removal of those `acceptanceTests` that `onto..HEAD` added (they prove the wave, they do not stay); the new HEAD. */
export async function deleteAcceptanceTests(exec: Exec, root: string, onto: string, acceptanceTests: readonly string[]): Promise<string> {
  const added = await git(exec, root, ["diff", "--name-only", "--diff-filter=A", onto, "HEAD"]);
  const files = added.split("\n").filter((path) => acceptanceTests.includes(path));
  if (files.length > 0) {
    await git(exec, root, ["rm", "-q", "--", ...files]);
    await git(exec, root, ["commit", "-q", "--no-gpg-sign", "-m", "chore: remove the acceptance tests"]);
  }
  return git(exec, root, ["rev-parse", "HEAD"]);
}
