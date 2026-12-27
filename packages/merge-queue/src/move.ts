/**
 * Moves a branch by compare and swap under the repository's merge lock, without a turn in any queue.
 * - The lock is the `flock` file `factory-merge.lock` in the git common dir. Older factory releases move branches under
 *   the same file, so its name and use stay as they are
 * - A checkout of the moved branch follows with its uncommitted changes kept (`move-target.sh`)
 * - A move is run with `cleanup`: a fast-forward cut in half leaves the checkout partly updated
 */
import { dirname, join } from "node:path";
import { gitCommonDir, isSuccess, MAX_STDOUT_CHARS, type CommandResult, type Commands } from "./commands.ts";

/** How often a merge is tried, and how often a caller of `moveBranch` should read again after `target_moved`. */
export const MERGE_ATTEMPTS = 3;

const MERGE_LOCK = "factory-merge.lock";
/** How long a move waits for the merge lock, trying once a second. */
const LOCK_WAIT_MS = 60_000;
/** `flock -n -E` exit code of a lock someone else holds. */
const LOCK_BUSY_EXIT = 75;
/** Exit codes of `move-target.sh`, passed to it so there is one copy. */
const TARGET_MOVED_EXIT = 4;
const CHECKOUT_COLLIDES_EXIT = 5;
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

export interface BranchMove extends Commands {
  /** Any folder of the repository. */
  cwd: string;
  branch: string;
  /** Where `branch` moves to. */
  commit: string;
  /** The tip of `branch` as the caller read it. */
  before: string;
  /** What the reflog names as merged. */
  name: string;
  status?: (text: string) => void;
}

/** Where the moved branch is checked out: the primary checkout, another worktree, nowhere. */
export type CheckedOutIn = "primary" | "worktree" | "none";

export type MoveResult =
  | { kind: "moved"; before: string; checkedOutIn: CheckedOutIn }
  | { kind: "target_moved"; output: string }
  | { kind: "checkout_collides"; files: string[]; output: string }
  | { kind: "refused"; output: string };

type LockedRun = Commands & { cwd: string; status?: (text: string) => void };

/** Runs `argv` under the merge lock: each try takes the lock or gives up at once. */
async function underMergeLock(run: LockedRun, gitDir: string, argv: string[]): Promise<CommandResult> {
  const { exec, cleanup, cwd, status } = run;
  const lock = join(gitDir, MERGE_LOCK);
  const deadline = Date.now() + LOCK_WAIT_MS;
  for (;;) {
    const result = await cleanup(["flock", "-n", "-E", String(LOCK_BUSY_EXIT), lock, ...argv], { cwd, maxStdoutChars: MAX_STDOUT_CHARS });
    if (result.exitCode !== LOCK_BUSY_EXIT) return result;
    if (Date.now() > deadline) {
      const what = `the wait for the merge lock ${lock}`;
      run.timedOut?.(what, LOCK_WAIT_MS);
      throw new Error(`${what} timed out after ${LOCK_WAIT_MS / 60_000} min`);
    }
    status?.("wait for the merge lock");
    if ((await exec(["sleep", "1"], { cwd })).killed) throw new Error("cancelled while waiting for the merge lock");
  }
}

/** Runs `argv` in `cwd` under the repository's merge lock, for a caller that moves a branch in its own way. */
export async function runUnderMergeLock(run: LockedRun, argv: string[]): Promise<CommandResult> {
  return underMergeLock(run, await gitCommonDir(run.exec, run.cwd), argv);
}

function moveResult(result: CommandResult): MoveResult {
  // The script separates conflicting paths by NUL, which not every store of the output takes (PostgreSQL's jsonb).
  const output = result.output.replaceAll("\0", " ");
  if (result.exitCode === TARGET_MOVED_EXIT) return { kind: "target_moved", output };
  if (result.exitCode === CHECKOUT_COLLIDES_EXIT) {
    const files = result.stdout.split("\0").filter((path) => path !== "");
    return { kind: "checkout_collides", files, output };
  }
  if (!isSuccess(result)) return { kind: "refused", output };
  const [before, checkedOutIn] = result.stdout.trim().split(" ");
  return { kind: "moved", before, checkedOutIn: checkedOutIn as CheckedOutIn };
}

export async function moveBranch(move: BranchMove): Promise<MoveResult> {
  const { branch, commit, before, name } = move;
  const gitDir = await gitCommonDir(move.exec, move.cwd);
  const primary = dirname(gitDir);
  const exitCodes = [String(TARGET_MOVED_EXIT), String(CHECKOUT_COLLIDES_EXIT)];
  const result = await underMergeLock(move, gitDir, ["sh", MOVE_TARGET_SCRIPT, primary, branch, name, commit, before, ...exitCodes]);
  return moveResult(result);
}

/** Replaces the HEAD commit `from` of the checkout `cwd` by `to`, under the merge lock. */
export async function replaceHead(input: Commands & { cwd: string; from: string; to: string }): Promise<{ kind: "replaced" } | { kind: "refused"; output: string }> {
  const gitDir = await gitCommonDir(input.exec, input.cwd);
  const result = await underMergeLock(input, gitDir, ["sh", "-c", REPLACE_HEAD_SCRIPT, "sh", input.from, input.to]);
  return isSuccess(result) ? { kind: "replaced" } : { kind: "refused", output: result.output.replaceAll("\0", " ") };
}
