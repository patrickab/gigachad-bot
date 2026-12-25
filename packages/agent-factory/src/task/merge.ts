/**
 * The merge step of a passed task or wave: commit, bring the target in, merge gates, then the target's guarded move
 * (`moveBranch`: under the merge lock, the fast-forward where the target is checked out, else a compare-and-swap
 * `update-ref`). A sync of a central branch (`central/sync.ts`) moves that branch the same way.
 * - `integrateTarget` brings the target in, here and before a wave's review: a branch holding the target lands as it is;
 *   one with merge commits of its own gets a moved target merged in (`mergeCommit`, as the plan's sync), never rebased:
 *   a rebase drops the merges and their resolved conflicts return. Any other branch is rebased
 * - On a stack commit the same holds, but a merge also takes out what the branch still holds of the stack and the target
 *   does not: one commit on top even of a branch holding the target, when there is any
 * - `keepCommits` (a plan's landing) always merges a moved target in: other repositories pin the branch's commits
 * - A cancel ends the wait for the merge lock or the merge queue, never the update
 * - The merge queue is a one-slot pool (`pool.ts`) per target branch under the git common dir: one merge at a time runs
 *   its gates, moves that target and runs its hooks; merges into different targets do not wait for each other
 * - With `merge_batch` above 1 the merge whose turn it is may test those behind it too (`merge-batch.ts`)
 * - Two locks for the whole repository: `factory-merge.lock` (`flock`) for a move alone, `factory-after-merge.pid` for
 *   the `after_merge` hooks, so a long install holds up no move
 * - The commit that lands is the gated one, or its render or squash, never the merged branch's newest: that branch may
 *   be a target itself and move meanwhile. One that moved during its gates is gated again, in one of the same
 *   `MERGE_ATTEMPTS`; a commit that arrives after the last look stays on the branch
 * - `skipsQueue` moves the target without a turn in it: a merge at its gates finds the target moved and brings it in again
 * - `mergeTask` never throws: a failure is a `failed` result; a conflict, a failing gate or a stale note is a result of its own
 * - A move refused by the target checkout's colliding uncommitted changes (`CHECKOUT_RESET_EXIT`) is a `failed` result
 *   naming them (`checkoutCollides`): a plan's landing waits on it, other callers fail as on any refused move; a target
 *   that moved on each of the `MERGE_ATTEMPTS` is a `failed` result marked `movedEveryAttempt`
 * - Stale notes are checked after each rebase, before the merge gates (contract map-notes), unless `ignoreStaleNotes`
 *   (a central branch's landing, `central/land.ts`); a throw of that check fails the merge
 * - No change whose added lines hold a merge's conflict markers lands (`conflict_markers`), whoever made the merge
 * - No git step leaves a checkout half merged: uncommitted changes that do not apply back after a move or a rebase
 *   reset the checkout to its commit before the step, the changes restored, no stash entry left; the step fails
 * - Reports the step that cannot be undone (`intent`) right before it, so a resume can tell whether it happened
 * - `saveDeadTaskWork` is what the pi-slot pool runs (`acquireSlot`) on the folder of a task that died holding it. Work
 *   not to be committed (checkout not ready, no task entry) is kept under `refs/factory/tasks/<task id>/unsaved/<commit>`;
 *   a commit or a keeping that throws keeps the folder
 * - The factory's own commits run no commit hooks and are not signed (`--no-verify --no-gpg-sign`)
 * - Its gate runs are recorded for `recordAs`; a landed merge of a task (`recordAs.taskId` set) records one merge fact
 *   (contract run-facts) with the per-file lines of the one numstat its changed files come from
 * - A landing on the repository's target (`renderFailed` set: a plan's landing, a wave's or workspace's on the
 *   default branch, a task outside a wave) gets the module map rendered into its commit (`renderInto`) after its merge
 *   gates passed, before the target fast-forwards; it adds only rendered pages, so no gate runs again. The
 *   merged branch follows its render only once that landed (`followRender`), a failed render lands without it.
 * - A landing given `changelog` gets it into its commit's `CHANGELOG.md` the same way where `factory.yaml` says `changelog: true`,
 *   and always into the repository's changelog log once it landed (a process that dies in between leaves it out of the log)
 *   With `keepCommits` the render is a child commit, so the pinned tip stays reachable; else it replaces the tip
 */
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { defaultBranch } from "harness-bridge";
import { recordLandings, withLandings, type Landing } from "memory-store/changelog";
import { isRenderedPath, renderMap, repoStoreName } from "memory-store/repo-map";
import { commitMessageFallback, commitText, type CommitMessage } from "./commitmsg.ts";
import { hookTimeoutMs, loadTaskFiles, type FactoryConfig } from "../base/config.ts";
import { gateStep, runGates, type GateRecord, type GateRun, type GateTree } from "./gates.ts";
import { recordRunFact, type MergeFact } from "../base/run-facts.ts";
import { staleNotes } from "./map-gaps.ts";
import { isTestedInBatch, testBatch, type QueuedMerge } from "./merge-batch.ts";
import { linkedDependencies } from "../base/dependency-checkouts.ts";
import {
  addAllArgs,
  assertCheckoutReady,
  CHANGELOG_FILE,
  conflictMarkerFiles,
  git,
  LOCKFILES,
  mergeCommit,
  mergeTrees,
  nulList,
  primaryCheckout,
  rebaseInProgress,
  snapshotCommit,
  targetMoved,
  stackBase,
  stackInHistory,
  taskBase,
  targetMergeBase,
  worktreeChanges,
} from "../base/git.ts";
import { STACK_SUBJECT } from "./launch.ts";
import { pool } from "../pool/pool.ts";
import { withBorrowedFolder } from "../pool/borrowed-folder.ts";
import { isRegisteredWorktree } from "../pool/pi-slots-folder.ts";
import type { PiSlot, SlotOwner } from "../pool/pi-slots.ts";
import { withLock } from "../base/lock.ts";
import { runCommand, timedOut, type CommandResult, type Exec } from "../base/run.ts";
import type { MergeData } from "../answers.ts";
import { sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { SCOUT_SNAPSHOT_REFS } from "../agents/scouts.ts";
import { passed, rebuild, type GateData, type MergeIntentData, type Task } from "./state.ts";
import { readTask } from "./tasks.ts";
import { ERROR_TAIL_CHARS, errorText, FactoryError, outputTail } from "../base/util.ts";

/** A task as `mergeTask` takes it, also a wave or a plan landing: its agents play no part in a merge. */
export type MergedTask = Omit<Task, "agents">;

/** How long a merge waits for the merge lock, polling once a second. */
const LOCK_WAIT_MS = 60_000;
/** `flock -n -E` exit code of a lock someone else holds. */
const LOCK_BUSY_EXIT = 75;
/** How often a queued merge looks whether it is its turn, or the target moved. */
const QUEUE_POLL_MS = 2_000;
/** The merge queues' directory under the git common dir; `targets` keeps them apart from the one queue older releases have in it. */
const MERGE_QUEUES_DIR = join("factory-merge-pool", "targets");
/** Held in the git common dir while a branch moves. */
const MERGE_LOCK = "factory-merge.lock";
/** Held in the git common dir while the `after_merge` hooks run in the primary checkout. */
const AFTER_MERGE_LOCK = "factory-after-merge.pid";
/** There from the start of `hooks.after_merge` until all of them passed: the primary checkout's packages may lag behind its lockfiles. */
const AFTER_MERGE_OWED = "factory-after-merge.owed";
/** A merge queue's one slot. */
const MERGE_SLOT = 1;
/** Exit code of `move-target.sh` when the branch moved past the base of the commit it was to move to: read again and retry. */
export const TARGET_MOVED_EXIT = 4;
/** Exit code of `move-target.sh` when the checkout's uncommitted changes did not apply back: it was reset, nothing moved. */
export const CHECKOUT_RESET_EXIT = 5;
/** How often a merge brings the main branch in and runs its gates, again when that or the merged branch moved meanwhile. */
export const MERGE_ATTEMPTS = 3;
/** The shell program that moves the main branch (arguments and exit codes in its header); a release holds it beside this file. */
const MOVE_TARGET_SCRIPT = join(import.meta.dirname, "move-target.sh");
/**
 * Replaces HEAD's commit $1 by $2 as `git reset --keep` does, but only while HEAD is still at $1: a commit that arrived
 * since is not thrown away. Uncommitted changes in the way refuse it, HEAD back at $1.
 */
const REPLACE_HEAD_SCRIPT = `
git update-ref -m "factory: render" HEAD "$2" "$1" || exit
git read-tree -m -u "$1" "$2" && exit
git update-ref HEAD "$1" "$2"
exit 1`;

/** Whose merge it is: its gate runs' record, and the task's id for its merge fact (null: no merge fact, a wave or plan landing). */
export type MergeRecord = GateRecord & { taskId: string | null };

export interface MergeInput {
  recordAs: MergeRecord;
  exec: Exec;
  /** Runs what a cancel must not stop or prevent. */
  cleanup: Exec;
  root: string;
  round: number;
  /** What a merge reads of a task: its agents play no part. */
  task: MergedTask;
  config: FactoryConfig;
  /** Called with the intent right before the merge's irreversible step, which waits for it. */
  intent: (data: MergeIntentData) => void | Promise<void>;
  /** Land whatever the map's notes say (a central branch's landing, `central/land.ts` says why). */
  ignoreStaleNotes?: boolean;
  /** Brings in what other hosts landed on the target (`upstream.ts`), for a landing that is pushed. A failure is its own to report. */
  refreshTarget?: () => Promise<void>;
  /** Called with what the merge does next. */
  status?: (text: string) => void;
  /** The merge commit's message. Default: the task title. */
  message?: CommitMessage;
  /** Merge the branch's commits as they are: no commit, no squash, the worktree must be clean (a wave's central branch). */
  asIs?: boolean;
  /** Merge a moved target in, never rebase: every commit of the branch stays reachable from the target (a plan's landing). */
  keepCommits?: boolean;
  /** Removed in a commit of their own before the merge gates, those of them the branch added: a wave's acceptance tests. */
  acceptanceTests?: readonly string[];
  /** The gates of the merge queue. Default `config.merge_gates` (a task: its `gates` and `task_gates`; a wave task's merge may run `task_gates` alone). */
  gates?: string[][];
  /** The gates the task's rounds ran: merge gates equal to them on an unmoved base would only repeat them. Default `config.gates`. */
  roundGates?: string[][];
  /** Run the gates as task gates: `FACTORY_BASE` = the commit the rebased branch sits on, and `FACTORY_CHANGED` (contract task-gate-env). */
  baseEnv?: boolean;
  /** With `baseEnv`: the steps are asked for the change's own tests only (`GateTree.ownTests`). */
  ownTests?: boolean;
  /** A commit these gates already passed on (a wave's review): they are skipped when the rebased HEAD is that commit. */
  gated?: string | null;
  /** Move the target at once, whichever merge has its turn: for a merge without gates, which must not wait for theirs. */
  skipsQueue?: boolean;
  /** Ends a gate's wait for cores (a cancel, a stopping runner). */
  stop?: () => boolean;
  /**
   * Land an `asIs` branch as one commit (every wave's landing): `ref` is set to the gated tip first, `message` gets
   * the subjects of its commits in order (called on every landing attempt, only for two or more commits).
   */
  squash?: SquashLanding;
  /**
   * Set for a landing on the repository's target: the module map is rendered into the landing commit (`render_map`).
   * Called with why a render failed; that attempt lands without it.
   */
  renderFailed?: (reason: string) => void;
  /** Set for a landing on the repository's target: its changelog entries, oldest first. Dropped unless that is its default branch. */
  changelog?: readonly ChangelogEntry[];
}

/** A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit. */
export type ChangelogEntry = Landing & { commit?: string };

export interface SquashLanding {
  ref: string;
  message: (subjects: string[]) => string;
  /** Earlier tips of the branch whose commits a conflict task replaced: the ref keeps them beside the head. */
  replaced: string[];
}

/** The gate run of a failed merge gate: its `failing` step is set. */
export type FailedGateRun = GateRun & { failing: NonNullable<GateRun["failing"]> };

/**
 * How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the
 * `factory-merge` data says why. `conflict`: bringing the main branch in (`integrateTarget`) conflicted on `files` and was aborted.
 * `gate_failed`: a merge gate failed on the rebased branch. `stale_notes`: files of the rebased change whose note is
 * stale (`staleNotes`), never for an `asIs` branch. `dirty`: an `asIs` worktree held more than HEAD's
 * tree before its merge, or its tracked files differ from HEAD after its merge gates, which then passed on a tree the
 * target would not get. Nothing was merged after any of these. A `failed` move that collided with the target checkout's
 * uncommitted changes names their files (`checkoutCollides`); that checkout is as it was. One whose target moved on each
 * attempt is marked `movedEveryAttempt`. `conflict_markers`: the
 * change's added lines hold a merge's conflict markers in `files`.
 */
export type MergeResult =
  | { kind: "merged"; merge: MergeData }
  | { kind: "failed"; merge: MergeData; checkoutCollides?: string[]; movedEveryAttempt?: true }
  | { kind: "conflict"; files: string[]; stack: string | null }
  | { kind: "gate_failed"; run: FailedGateRun }
  | { kind: "dirty" }
  | { kind: "stale_notes"; files: string[] }
  | { kind: "conflict_markers"; files: string[] };

export interface MergeOutcome {
  gates: GateData[];
  result: MergeResult;
}

/** The files `onto..head` changed whose note is stale at `head`: a rebase can change a file's content. */
async function staleNotesOfChange(exec: Exec, root: string, onto: string, head: string): Promise<string[]> {
  const changed = nulList(await git(exec, root, ["diff", "--no-renames", "--name-only", "-z", onto, head]));
  return staleNotes(root, changed, { store: await repoStoreName(root), commit: head });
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
  const open = await rebaseInProgress(cleanup, root);
  const conflicts = open ?? [];
  if (open !== null || rebase.killed) await cleanup(["git", "rebase", "--abort"], { cwd: root });
  if (conflicts.length > 0 && !rebase.killed) return conflicts;
  throw new Error(`rebase onto ${mainBranch} failed: ${outputTail(rebase.output)}`);
}

/**
 * Brings the target into the branch of `root`; the conflicting files, else null.
 * - A branch holding the target stays as it is
 * - One to keep (`keepCommits`) or with merge commits of its own gets the target merged in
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
  const mergeBase = await targetMergeBase(exec, root, task);
  const message = `Merge ${task.mainBranch} into ${task.branch}`;
  const { commit, conflicts } = holdsTarget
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

/** `tree` with `paths` as `commit` has them, deleted ones included; built on a scratch index. */
async function treeWithPathsOf(exec: Exec, root: string, tree: string, commit: string, paths: readonly string[]): Promise<string> {
  const scratch = await mkdtemp(join(tmpdir(), "factory-merge-index-"));
  const env = { GIT_INDEX_FILE: join(scratch, "index") };
  try {
    await git(exec, root, ["read-tree", tree], env);
    await git(exec, root, ["--literal-pathspecs", "reset", "--quiet", commit, "--", ...paths], env);
    return await git(exec, root, ["write-tree"], env);
  } finally {
    await rm(scratch, { recursive: true, force: true });
  }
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
 * the base also after such a merge: the rebase off it is what leaves the stack's changes behind.
 */
async function squashOntoBase(exec: Exec, root: string, task: MergedTask, message: string): Promise<void> {
  const head = await git(exec, root, ["rev-parse", "HEAD"]);
  const base = (await stackInHistory(exec, root, task)) ?? (await taskBase(exec, root, task));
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

/** The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced head sits on one). */
export async function squashSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]> {
  const log = await git(exec, root, ["log", "--reverse", "--no-merges", "--format=%s", `${onto}..${head}`]);
  return log.split("\n").filter((subject) => subject !== "" && !subject.startsWith(STACK_SUBJECT));
}

/**
 * The commit a squash lands for the gated `head` on `onto` (`MergeInput.squash`): `ref` set to `head`, then
 * one commit of `head`'s tree on `onto`. `head` itself when it is one commit on `onto` or `onto` (then no ref is set).
 * Never on the target's tip of now: a target that moved during the gates fails the move (`TARGET_MOVED_EXIT`).
 */
export async function squashCommit(exec: Exec, root: string, head: string, onto: string, squash: SquashLanding): Promise<string> {
  if (head === onto) return head;
  // A conflict task's one commit replaced the task commits: a merge of every tip keeps them all under the ref.
  const parents = [...squash.replaced, head].flatMap((tip) => ["-p", tip]);
  const kept = squash.replaced.length === 0 ? head : await git(exec, root, ["commit-tree", "--no-gpg-sign", `${head}^{tree}`, ...parents, "-m", `factory: the commits of ${squash.ref}`]);
  await git(exec, root, ["update-ref", "-m", "factory: the wave's commits", squash.ref, kept]);
  const subjects = await squashSubjects(exec, root, onto, kept);
  // A merge of the target into the branch is no single commit on `onto`: it is squashed too.
  const isOneCommitOnOnto = (await git(exec, root, ["rev-list", "--parents", "-n", "1", head])) === `${head} ${onto}`;
  if (kept === head && subjects.length === 1 && isOneCommitOnOnto) return head;
  const commit = await git(exec, root, ["commit-tree", "--no-gpg-sign", `${head}^{tree}`, "-p", onto, "-m", squash.message(subjects)]);
  const [landing, gated] = await Promise.all([git(exec, root, ["rev-parse", `${commit}^{tree}`]), git(exec, root, ["rev-parse", `${head}^{tree}`])]);
  if (landing !== gated) throw new Error(`the squash commit ${commit} has the tree ${landing}, not the gated ${gated}`);
  return commit;
}

/** Commit the removal of those `acceptanceTests` that `onto..HEAD` added (they prove the wave, they do not stay); the new HEAD. */
async function deleteAcceptanceTests(exec: Exec, root: string, onto: string, acceptanceTests: readonly string[]): Promise<string> {
  const added = await git(exec, root, ["diff", "--name-only", "--diff-filter=A", onto, "HEAD"]);
  const files = added.split("\n").filter((path) => acceptanceTests.includes(path));
  if (files.length > 0) {
    await git(exec, root, ["rm", "-q", "--", ...files]);
    await git(exec, root, ["commit", "-q", "--no-gpg-sign", "-m", "chore: remove the acceptance tests"]);
  }
  return git(exec, root, ["rev-parse", "HEAD"]);
}

const RENDERED_DIR = ".docs";
/** The message of a plan landing's render commit on top of its central tip. */
const RENDER_COMMIT_MESSAGE = "docs: render the module map and changelog";

/** The tree of `commit` with its rendered paths replaced by `renderedFiles` (relative to `.docs`) under `worktree`, built on a scratch index. */
async function renderedTree(exec: Exec, root: string, commit: string, worktree: string, renderedFiles: string[]): Promise<string> {
  const scratch = await mkdtemp(join(tmpdir(), "factory-render-index-"));
  const env = { GIT_INDEX_FILE: join(scratch, "index") };
  try {
    await git(exec, root, ["read-tree", commit], env);
    const committedPaths = (await git(exec, root, ["ls-files"], env)).split("\n").filter(isRenderedPath);
    const rendered = renderedFiles.map((file) => `${RENDERED_DIR}/${file}`);
    // Committed pages the render no longer writes are absent from the worktree, so `add -A` removes them.
    const pathspecs = [...new Set([...committedPaths, ...rendered])];
    if (pathspecs.length > 0) await git(exec, root, [`--work-tree=${worktree}`, "add", "-A", "-f", "--", ...pathspecs], env);
    return await git(exec, root, ["write-tree"], env);
  } finally {
    await rm(scratch, { recursive: true, force: true });
  }
}

/** A commit of `tree` with `head`'s parents, author and message. */
async function foldedCommit(exec: Exec, root: string, head: string, tree: string): Promise<string> {
  const fields = await git(exec, root, ["show", "-s", "--date=raw", "--format=%P%x00%an%x00%ae%x00%ad%x00%B", head]);
  const [parents, name, email, date, message] = fields.split("\0");
  const parentArgs = parents.split(" ").flatMap((parent) => ["-p", parent]);
  const author = { GIT_AUTHOR_NAME: name, GIT_AUTHOR_EMAIL: email, GIT_AUTHOR_DATE: date };
  return git(exec, root, ["commit-tree", "--no-gpg-sign", tree, ...parentArgs, "-m", message], author);
}

/** The tree of `commit` with its rendered module map brought up to date. */
async function mapTree(exec: Exec, root: string, commit: string): Promise<string> {
  const worktree = await mkdtemp(join(tmpdir(), "factory-render-"));
  try {
    const render = await renderMap(root, { store: await repoStoreName(root), commit, out: join(worktree, RENDERED_DIR) });
    return await renderedTree(exec, root, commit, worktree, render.files);
  } finally {
    await rm(worktree, { recursive: true, force: true });
  }
}

/** `tree` with `entries` added to its `CHANGELOG.md`; throws for a changelog the factory did not start. */
async function changelogTree(exec: Exec, root: string, tree: string, entries: readonly ChangelogEntry[]): Promise<string> {
  const isThere = (await git(exec, root, ["ls-tree", "--name-only", tree, "--", CHANGELOG_FILE])) !== "";
  const file = withLandings(isThere ? await git(exec, root, ["show", `${tree}:${CHANGELOG_FILE}`]) : null, entries);
  const scratch = await mkdtemp(join(tmpdir(), "factory-changelog-"));
  const env = { GIT_INDEX_FILE: join(scratch, "index") };
  try {
    const path = join(scratch, CHANGELOG_FILE);
    await writeFile(path, file);
    const blob = await git(exec, root, ["hash-object", "-w", "--no-filters", path]);
    await git(exec, root, ["read-tree", tree], env);
    await git(exec, root, ["update-index", "--add", "--cacheinfo", `100644,${blob},${CHANGELOG_FILE}`], env);
    return await git(exec, root, ["write-tree"], env);
  } finally {
    await rm(scratch, { recursive: true, force: true });
  }
}

/** What a landing renders into its commit: the module map (`map`) and its changelog entries (none: the file stays). */
type LandingRender = { map: boolean; changelog: readonly ChangelogEntry[] };

/**
 * Renders the module map and the changelog of `head` (the HEAD of `root`) into a commit, not checked out; `head` itself
 * when the render changes nothing. One that fails leaves the other: `failures` says why. Throws when the uncommitted
 * changes of `root` are in the way of checking the commit out.
 * - `keepCommits`: a child commit of `head`, since another repository may pin `head` itself
 * - else `head` folded: the rendered tree with `head`'s parents, author and message
 */
async function renderInto(exec: Exec, root: string, head: string, render: LandingRender, keepCommits: boolean): Promise<{ commit: string; failures: string[] }> {
  const failures: string[] = [];
  const headTree = await git(exec, root, ["rev-parse", `${head}^{tree}`]);
  const attempt = async (what: string, tree: string, renderTree: () => Promise<string>): Promise<string> => {
    try {
      return await renderTree();
    } catch (error) {
      failures.push(`rendering the ${what} failed: ${errorText(error)}`);
      return tree;
    }
  };
  let tree = headTree;
  if (render.map) tree = await attempt("module map", tree, () => mapTree(exec, root, head));
  if (render.changelog.length > 0) tree = await attempt("changelog", tree, () => changelogTree(exec, root, tree, render.changelog));
  if (tree === headTree) return { commit: head, failures };
  const commit = keepCommits ? await git(exec, root, ["commit-tree", "--no-gpg-sign", tree, "-p", head, "-m", RENDER_COMMIT_MESSAGE]) : await foldedCommit(exec, root, head, tree);
  await git(exec, root, ["read-tree", "--dry-run", "-m", "-u", head, commit]);
  return { commit, failures };
}

/** Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile. */
async function followRender(cleanup: Exec, root: string, head: string, rendered: string): Promise<void> {
  try {
    const argv = ["sh", "-c", REPLACE_HEAD_SCRIPT, "sh", head, rendered];
    const replaced = await underMergeLock({ exec: cleanup, cleanup, cwd: root }, argv);
    if (!passed(replaced)) throw new Error(outputTail(replaced.output));
  } catch (error) {
    console.error(`merge: the branch of ${root} does not follow its landed render ${rendered}: ${errorText(error)}`);
  }
}

async function mergeWorktree(input: MergeInput, gates: GateData[]): Promise<MergeResult> {
  const { exec, cleanup, root, round, task, config, intent } = input;
  const asIs = input.asIs === true;
  const keepCommits = input.keepCommits === true;
  const status = input.status ?? (() => undefined);
  const message = input.message ?? commitMessageFallback(task.title);
  const text = commitText(message);
  type Failed = Extract<MergeResult, { kind: "failed" }>;
  const fail = (error: string, checkoutCollides?: string[]): Failed => ({ kind: "failed", merge: { ok: false, commit: null, error, depsSynced: false }, ...(checkoutCollides && { checkoutCollides }) });
  // Unlike `outputTail`, no "killed" for an empty output: these commands ran to their exit code.
  const tail = (output: string) => output.trim().slice(-ERROR_TAIL_CHARS);

  const { primary, gitDir } = await primaryCheckout(exec, root);
  // A rebase in progress may hold the coder's resolution: it fails the merge here, it is never aborted.
  await assertCheckoutReady(exec, root, task.branch);

  // A branch merged as it is gets its commits and nothing else: what lies uncommitted stays so. Its review left the
  // worktree clean, so anything in it now (since the review) is somebody's work, which the merge gates must not
  // see and their cleanup must not delete.
  if (asIs) {
    if (await worktreeChanges(exec, root, true)) return { kind: "dirty" };
  } else {
    status("commit");
    await prepareTaskBranch(exec, root, task, config.protected, text);
  }
  const treeOf = (commit: string): Promise<string> => git(exec, root, ["rev-parse", `${commit}^{tree}`]);
  /** The base and the tree the round's or the last attempt's gates passed on. */
  let gatedOn = { onto: await taskBase(exec, root, task), tree: await treeOf("HEAD") };
  const mergeGates = input.gates ?? config.merge_gates;
  const sameGates = JSON.stringify(mergeGates) === JSON.stringify(input.roundGates ?? config.gates);

  /** Brings the target in; the conflict that ends the merge, else null. */
  const bringTargetIn = async (): Promise<Extract<MergeResult, { kind: "conflict" }> | null> => {
    const stack = await stackBase(exec, root, task);
    const files = await integrateTarget(exec, cleanup, root, task, keepCommits);
    return files && { kind: "conflict", files, stack };
  };
  // Brought in before it queues: a conflict goes to the coder at once, without a place in the queue.
  status(`bring ${task.mainBranch} in`);
  const conflict = await bringTargetIn();
  if (conflict) return conflict;

  // A landing on any other branch is recorded once that branch lands on the default one.
  const isOnDefaultBranch = input.changelog !== undefined && (await defaultBranch(root))?.branch === task.mainBranch;
  const changelog = isOnDefaultBranch ? (input.changelog ?? []) : [];
  const renderFailed = input.renderFailed ?? status;
  const withRender = async (head: string): Promise<string> => {
    const render: LandingRender = { map: config.render_map && input.renderFailed !== undefined, changelog: config.changelog ? changelog : [] };
    try {
      const { commit, failures } = await renderInto(exec, root, head, render, keepCommits);
      if (failures.length > 0) renderFailed(failures.join("; "));
      return commit;
    } catch (error) {
      renderFailed(`rendering the landing failed: ${errorText(error)}`);
      return head;
    }
  };

  // Encoded: a branch name's slashes would nest one target's queue in another's.
  const queueDir = join(gitDir, MERGE_QUEUES_DIR, encodeURIComponent(task.mainBranch));
  const queue = pool<QueuedMerge>({ dir: queueDir, size: 1, pollMs: QUEUE_POLL_MS });
  // Linked checkouts of other repositories are this merge's own: a shared run would test the others against them.
  const sharesGates = !input.skipsQueue && mergeGates.length > 0 && (await linkedDependencies(root)) === undefined;
  /** This merge in its queue; the id is unique per merge: two merges of one process queue as two takers. */
  const queued: QueuedMerge = {
    id: crypto.randomUUID(),
    branch: task.branch,
    gates: sharesGates ? JSON.stringify([mergeGates, input.baseEnv === true, input.ownTests === true]) : null,
    dropped: input.acceptanceTests ?? [],
  };

  /** Whether the merged branch left `head`: a merge into it, a sync of it or a commit of its owner arrived. */
  const branchMovedFrom = async (head: string): Promise<boolean> => (await git(cleanup, root, ["rev-parse", "HEAD"])) !== head;

  /** The ticket's turn: rebase, merge gates, move the target. Again from the rebase when the target or the merged branch moved. */
  const turn = async (): Promise<MergeResult> => {
    let moveResult: CommandResult;
    let commit: string;
    for (let attempt = 1; ; attempt++) {
      const isLastAttempt = attempt === MERGE_ATTEMPTS;
      // One commit again, when others arrived on the branch.
      if (!asIs) await squashOntoBase(exec, root, task, text);
      await input.refreshTarget?.();
      // The first attempt brings the target in only when it moved since that before the queue.
      if (attempt > 1 || (await targetMoved(exec, root, task))) {
        status(attempt === 1 ? `bring ${task.mainBranch} in` : `bring ${task.mainBranch} in again, a branch moved (attempt ${attempt})`);
        const conflict = await bringTargetIn();
        if (conflict) return conflict;
      }
      // The rebase brings the target's .gitignore: a file it stopped ignoring is somebody's work, not merge gate output.
      if (asIs && (await worktreeChanges(exec, root, true))) return { kind: "dirty" };
      const onto = await taskBase(exec, root, task);
      const unpruned = await git(exec, root, ["rev-parse", "HEAD"]);
      if (!asIs && !input.ignoreStaleNotes) {
        const stale = await staleNotesOfChange(exec, root, onto, unpruned);
        if (stale.length > 0) return { kind: "stale_notes", files: stale };
      }
      const marked = await conflictMarkerFiles(exec, root, onto, unpruned);
      if (marked.length > 0) return { kind: "conflict_markers", files: marked };
      // Removed before the gates so the gated tree is the landed one; a retry's rebase keeps the removal commit and finds
      // nothing left to remove.
      const head = input.acceptanceTests ? await deleteAcceptanceTests(exec, root, onto, input.acceptanceTests) : unpruned;
      const tree = await treeOf(head);
      // Merge gates that are the round's gates, on the base and the tree the round passed them on, would only repeat that run.
      const isRoundTree = onto === gatedOn.onto && tree === gatedOn.tree && sameGates;
      const batch = { exec, root, queueDir, self: queued, head };
      const skip = isRoundTree || (input.gated != null && head === input.gated) || (await isTestedInBatch(batch));
      const gateTree = (root: string): GateTree => ({
        root,
        exec,
        cleanup,
        ...(input.baseEnv ? { base: async () => onto, ownTests: input.ownTests } : {}),
        recordAs: { kind: input.recordAs.kind, wave: input.recordAs.wave, plan: input.recordAs.plan, task: input.recordAs.task },
        // A type check of `gates` must not queue behind test runs: it books its cores as a check, which goes first.
        gatesQueue: config.gates,
        // Checked clean above: what lies untracked after the gates is their output, which a retry must not see.
        clean: asIs,
        stop: input.stop ?? (() => false),
      });
      // In a borrowed folder: this merge's own may be a workspace somebody works in, and a crash must not leave it on the stack.
      const runStack = (commit: string, merges: number): Promise<GateRun> =>
        withBorrowedFolder({ repo: primary, commit, owner: { kind: "wave", id: `merge-batch-${queued.id}` }, saveDeadHolderWork: saveDeadTaskWork }, (folder) => {
          const tree = gateTree(folder);
          return runGates(mergeGates, { ...tree, recordAs: { ...tree.recordAs, merges } });
        });
      const waiting = skip || !sharesGates ? [] : (await queue.look()).map((waiter) => waiter.owner);
      const batchRun = await testBatch({ ...batch, waiting, size: config.merge_batch, run: runStack, status });
      if (!skip && batchRun === null && mergeGates.length > 0) status("merge gates");
      const gateRun = batchRun ?? (await runGates(skip ? [] : mergeGates, gateTree(root)));
      gates.push(...gateRun.steps.map((step): GateData => ({ ...step, round, phase: "merge_gates" })));
      // The gates of a branch that moved under them ran on no commit's tree: neither their pass nor their failure counts.
      const isMovedInGates = await branchMovedFrom(head);
      if (isMovedInGates) {
        if (!isLastAttempt) continue;
        return fail(`${task.branch} moved during the merge gates of each of the ${MERGE_ATTEMPTS} attempts, the last time off ${head}`);
      }
      const { failing } = gateRun;
      if (failing !== null) return { kind: "gate_failed", run: { ...gateRun, failing } };
      gatedOn = { onto, tree };
      // What lands is HEAD's tree: an `asIs` working tree must be what was gated.
      if (asIs && (await worktreeChanges(exec, root, false))) return { kind: "dirty" };
      // After the gates: the render adds only rendered pages and the changelog, which no gate judges.
      const rendered = head === onto ? head : await withRender(head);
      commit = input.squash === undefined ? rendered : await squashCommit(exec, root, rendered, onto, input.squash);
      // Gated too while attempts are left; after this look, or the last attempt, it stays on the branch.
      if (!isLastAttempt && (await branchMovedFrom(head))) continue;

      // Another host's landing during the gates: this one is tested again on top of it. The last attempt fails at the move.
      await input.refreshTarget?.();
      if (!isLastAttempt && (await targetMoved(exec, root, task))) continue;

      status("fast-forward");
      await assertCheckoutReady(exec, root, task.branch);
      const target = await git(exec, primary, ["rev-parse", `refs/heads/${task.mainBranch}`]);
      await intent({ commit, before: target });
      moveResult = await moveBranch({ exec, cleanup, cwd: root, branch: task.mainBranch, commit, before: target, name: task.branch, status });
      if (moveResult.exitCode === TARGET_MOVED_EXIT && !isLastAttempt) continue;
      // The output holds the NUL-separated conflicting paths, and PostgreSQL's jsonb refuses a text with NUL.
      const refused = `update of ${task.mainBranch} refused: ${tail(moveResult.output.replaceAll("\0", " "))}`;
      if (moveResult.exitCode === CHECKOUT_RESET_EXIT) return fail(refused, nulList(moveResult.stdout));
      if (moveResult.exitCode === TARGET_MOVED_EXIT) return { ...fail(refused), movedEveryAttempt: true };
      if (!passed(moveResult)) return fail(refused);
      if (rendered !== head) await followRender(cleanup, root, head, rendered);
      break;
    }
    const [before, moved] = moveResult.stdout.trim().split(" ");
    if (before !== commit) {
      const entries = changelog.map((entry) => ({ ...entry, commit: entry.commit ?? commit }));
      const logged = repoStoreName(root).then((store) => recordLandings(store, entries));
      await logged.catch((error: unknown) => renderFailed(`logging the changelog entry failed: ${errorText(error)}`));
    }
    const files = numstat(await git(cleanup, primary, ["diff", "--numstat", "--no-renames", "-z", before, commit]));
    const changed = files.map((file) => file.path);
    const { taskId, task: taskKey, wave, plan } = input.recordAs;
    if (taskId !== null && taskKey !== null) await recordRunFact({ fact: "merge", at: new Date().toISOString(), wave, plan, task: taskKey, taskId, commit, files });
    const merged = (commit: string, error: string | null, depsSynced: boolean): MergeResult => ({
      kind: "merged",
      merge: { ok: true, commit, error, depsSynced, files: changed.length, config: changed.includes("factory.yaml") },
    });

    // Hooks install into the primary only: another worktree, or a target checked out nowhere, gets none.
    if (moved !== "primary") return merged(commit, null, false);
    if (!changed.some((path) => LOCKFILES.includes(basename(path)))) return merged(commit, null, false);
    const { steps, failure } = await runAfterMerge(exec, { primary, gitDir }, config, status);
    gates.push(...steps.map((step): GateData => ({ ...step, round, phase: "after_merge" })));
    if (failure !== null) return merged(commit, failure, false);
    return merged(commit, null, true);
  };

  if (input.skipsQueue) return turn();
  let queuedConflict: MergeResult | null = null;
  /** Between looks: report the place, sleep (a cancelled `exec` ends it), bring in a merge ahead that landed. */
  const waitInQueue = async (): Promise<boolean> => {
    const waiters = await queue.look();
    const waitersAhead = waiters.findIndex((waiter) => waiter.owner.id === queued.id);
    const holders = (await queue.isHeld(MERGE_SLOT)) ? 1 : 0;
    status(`queued for merge, ${waitersAhead + holders} ahead`);
    if ((await exec(["sleep", String(QUEUE_POLL_MS / 1000)], { cwd: root })).killed) return true;
    // A merge ahead landed: bring it in now, a conflict leaves the queue and goes to the coder.
    if (!(await targetMoved(exec, root, task))) return false;
    status(`bring ${task.mainBranch} in, a merge ahead landed`);
    queuedConflict = await bringTargetIn();
    return queuedConflict !== null;
  };
  const slot = await queue.take(queued, { choose: () => queue.holdFree(), stop: input.stop ?? (() => false), wait: waitInQueue });
  if (slot === null) return queuedConflict ?? fail("cancelled while queued for merge");
  try {
    return await turn();
  } finally {
    await queue.release(slot);
  }
}

/** `git diff --numstat --no-renames -z` as a merge fact's files: a binary file's `-` counts are null. */
function numstat(output: string): MergeFact["files"] {
  return nulList(output).map((record) => {
    const [added, removed, ...pathParts] = record.split("\t");
    const count = (text: string) => (text === "-" ? null : Number(text));
    return { path: pathParts.join("\t"), added: count(added), removed: count(removed) };
  });
}

interface LockedRun {
  /** Runs the wait between tries: a cancel ends it. */
  exec: Exec;
  /** Runs the command itself, which a cancel must not cut in half. */
  cleanup: Exec;
  /** Inside the repository: its merge lock and primary checkout are found from here. */
  cwd: string;
  status?: (text: string) => void;
}

/**
 * Runs `hooks.after_merge` in the primary checkout, which stops at the first that fails (`failure`).
 * One run at a time per repository, all its commands together: another run's success must not clear what this one still
 * owes. What fails or is cut short stays owed (`isAfterMergeOwed`).
 */
export async function runAfterMerge(exec: Exec, { primary, gitDir }: { primary: string; gitDir: string }, config: FactoryConfig, status: (text: string) => void = () => undefined) {
  const steps: ReturnType<typeof gateStep>[] = [];
  const owed = join(gitDir, AFTER_MERGE_OWED);
  const commands = config.hooks.after_merge;
  if (commands.length === 0) return { steps, failure: null };
  const run = async (): Promise<string | null> => {
    // Again: the run waited for may have cleared it.
    await writeFile(owed, "");
    for (const argv of commands) {
      status(`after_merge ${argv.join(" ")}`);
      const limit = hookTimeoutMs();
      const hook = await exec(argv, { cwd: primary, timeoutMs: limit });
      steps.push(gateStep(argv, hook));
      if (hook.timedOut) return `after_merge failed: ${timedOut(`hooks.after_merge ${argv.join(" ")}`, limit)}: ${outputTail(hook.output, ERROR_TAIL_CHARS)}`;
      if (!passed(hook)) return `after_merge failed: ${argv.join(" ")}: ${outputTail(hook.output, ERROR_TAIL_CHARS)}`;
    }
    await rm(owed, { force: true });
    return null;
  };
  await writeFile(owed, "");
  try {
    return { steps, failure: await withLock(join(gitDir, AFTER_MERGE_LOCK), "another after_merge runs", commands.length * hookTimeoutMs(), run) };
  } catch (error) {
    return { steps, failure: `after_merge failed: ${errorText(error)}` };
  }
}

/** Whether an earlier `runAfterMerge` did not finish. */
export const isAfterMergeOwed = (gitDir: string): boolean => existsSync(join(gitDir, AFTER_MERGE_OWED));

interface BranchMove extends LockedRun {
  branch: string;
  /** Where `branch` moves to; it must descend from `before`. */
  commit: string;
  /** `branch`'s tip as the caller read it. */
  before: string;
  /** What the reflog names as merged: a branch or the commit itself. */
  name: string;
}

/** Runs `argv` under the merge lock: each try takes the lock or gives up at once; one that stays taken ends in a timeout. */
async function underMergeLock({ exec, cleanup, cwd, status }: LockedRun, argv: string[]): Promise<CommandResult> {
  const { gitDir } = await primaryCheckout(exec, cwd);
  const lock = join(gitDir, MERGE_LOCK);
  for (const deadline = Date.now() + LOCK_WAIT_MS; ; ) {
    const result = await cleanup(["flock", "-n", "-E", String(LOCK_BUSY_EXIT), lock, ...argv], { cwd, maxStdoutChars: 100_000 });
    if (result.exitCode !== LOCK_BUSY_EXIT) return result;
    if (Date.now() > deadline) throw new Error(timedOut(`the wait for the merge lock ${lock}`, LOCK_WAIT_MS));
    status?.("wait for the merge lock");
    if ((await exec(["sleep", "1"], { cwd })).killed) throw new Error("cancelled while waiting for the merge lock");
  }
}

/**
 * Moves `branch` to `commit` under the merge lock (`MOVE_TARGET_SCRIPT`); exit `TARGET_MOVED_EXIT` when the branch
 * moved meanwhile, `CHECKOUT_RESET_EXIT` when its checkout's uncommitted changes conflict with it, nothing moved. The
 * update is not killed by a cancel: a fast-forward cut in half leaves the branch's checkout partly updated.
 */
export async function moveBranch(move: BranchMove): Promise<CommandResult> {
  const { branch, commit, before, name } = move;
  const { primary } = await primaryCheckout(move.exec, move.cwd);
  return underMergeLock(move, ["sh", MOVE_TARGET_SCRIPT, primary, branch, name, commit, before, String(TARGET_MOVED_EXIT), String(CHECKOUT_RESET_EXIT)]);
}

export async function mergeTask(input: MergeInput): Promise<MergeOutcome> {
  const gates: GateData[] = [];
  try {
    return { gates, result: await mergeWorktree(input, gates) };
  } catch (error) {
    return { gates, result: { kind: "failed", merge: { ok: false, commit: null, error: errorText(error), depsSynced: false } } };
  }
}
