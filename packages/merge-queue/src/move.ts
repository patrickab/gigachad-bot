/** Moves a branch or a checkout's HEAD commit under the repository's merge lock, without a turn in any queue. */
import { dirname, join } from "node:path";
import { gitCommonDir, isSuccess, MAX_STDOUT_CHARS, type CommandResult, type Commands } from "./commands.ts";

/** How often a merge is tried. */
export const MERGE_ATTEMPTS = 3;

// Older factory releases lock the same file.
const MERGE_LOCK = "factory-merge.lock";
const LOCK_WAIT_MS = 60_000;
const LOCK_BUSY_EXIT = 75;
const TARGET_MOVED_EXIT = 4;
const CHECKOUT_COLLIDES_EXIT = 5;
const MOVE_TARGET_SCRIPT = join(import.meta.dirname, "move-target.sh");
// Unlike `git reset --keep`, moves HEAD only while it is at $1, so a commit that arrived since is not lost.
const REPLACE_HEAD_SCRIPT = `
git update-ref -m "factory: render" HEAD "$2" "$1" || exit
git read-tree -m -u "$1" "$2" && exit
git update-ref HEAD "$1" "$2" ||
  echo "checkout $PWD: HEAD could not be put back from $2 to $1. Its uncommitted changes are still in its files, none are stashed." >&2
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

export type CheckedOutIn = "primary" | "worktree" | "none";

export type MoveResult =
  | { kind: "moved"; before: string; checkedOutIn: CheckedOutIn }
  | { kind: "target_moved"; output: string }
  | { kind: "checkout_collides"; files: string[]; output: string }
  | { kind: "refused"; output: string };

type LockedRun = Commands & { cwd: string; status?: (text: string) => void };

async function underMergeLock(run: LockedRun, gitDir: string, argv: string[]): Promise<CommandResult> {
  const { exec, cleanup, cwd, status } = run;
  const lock = join(gitDir, MERGE_LOCK);
  const deadline = Date.now() + LOCK_WAIT_MS;
  for (;;) {
    // `cleanup`: a fast-forward cut in half by a cancel leaves the checkout partly updated.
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

/** The output as text: the NULs that separate paths in it become spaces. */
function readableOutput({ output }: CommandResult): string {
  return output.replaceAll("\0", " ");
}

function moveResult(result: CommandResult): MoveResult {
  const output = readableOutput(result);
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

/** Replaces the HEAD commit `from` of the checkout `cwd` by `to`; refused if HEAD moved or changes are in the way. */
export async function replaceHead(input: Commands & { cwd: string; from: string; to: string }): Promise<{ kind: "replaced" } | { kind: "refused"; output: string }> {
  const gitDir = await gitCommonDir(input.exec, input.cwd);
  const result = await underMergeLock(input, gitDir, ["sh", "-c", REPLACE_HEAD_SCRIPT, "sh", input.from, input.to]);
  return isSuccess(result) ? { kind: "replaced" } : { kind: "refused", output: readableOutput(result) };
}
