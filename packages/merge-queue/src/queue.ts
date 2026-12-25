/**
 * A merge in the queue of its target branch: waits for its turn, then prepares, checks (`batch.ts`), seals and moves the
 * target (`move.ts`). What each step does to the branch is the caller's, through the callbacks of `MergeRequest`.
 * - The queue is a one-slot pool (`memory-store/slot-pool`) per target under the git common dir,
 *   `factory-merge-pool/targets/<target>`: older factory releases queue in the same folder
 * - The turn is held from the first `prepare` until `landed` resolved; a process that dies frees it
 * - The commit that lands is the sealed one, never the merged branch's newest: that branch may be a target itself and
 *   move meanwhile. One that moved during its checks is prepared and checked again, in one of the same
 *   `MERGE_ATTEMPTS`; a commit that arrives after the last look stays on the branch
 * - `skipsQueue` moves the target without a turn: a merge at its checks finds the target moved and brings it in again
 */
import { join } from "node:path";
import { pool, type Pool } from "memory-store/slot-pool";
import { isTestedInBatch, testBatch, type Candidate, type CheckRun, type Checks, type QueuedMerge } from "./batch.ts";
import { git, gitCommonDir, type Commands } from "./commands.ts";
import { MERGE_ATTEMPTS, moveBranch, type CheckedOutIn, type MoveResult } from "./move.ts";

/** How often a queued merge looks whether its turn came, and calls `whileWaiting`. */
const QUEUE_POLL_MS = 2_000;
/** The queues' folder under the git common dir; `targets` keeps them apart from the one queue older releases have in it. */
const QUEUES_DIR = join("factory-merge-pool", "targets");
/** A queue's one slot. */
const TURN_SLOT = 1;

export type MergeRequest<Stop, Run extends CheckRun> = Commands & {
  /** The merge's own folder, `branch` checked out. */
  cwd: string;
  branch: string;
  target: string;
  /** Ends the wait for the turn. */
  stop: () => boolean;
  status: (text: string) => void;

  /** Called after each wait for the turn, about every 2 s: brings a moved target in; a `Stop` leaves the queue. */
  whileWaiting: () => Promise<Stop | null>;
  /** Each attempt (from 1): brings the target in and judges the branch. A `Stop` ends the merge. */
  prepare: (attempt: number) => Promise<{ kind: "ready"; candidate: Candidate } | { kind: "stopped"; stop: Stop }>;
  /** Told of each run that counts for this merge: its own, or the passed batch it ran. Before the run is judged. */
  checked: (run: Run) => void;
  /** After the checks passed or were skipped: the commit that lands for the candidate. A `Stop` ends the merge. */
  seal: (candidate: Candidate) => Promise<{ kind: "sealed"; commit: string } | { kind: "stopped"; stop: Stop }>;
  /** After `seal`: brings in what other hosts landed on the target. */
  refreshTarget?: () => Promise<void>;
  /** Right before each try to move the target, which waits for it. A throw prevents the move. */
  beforeMove: (move: { commit: string; before: string }) => void | Promise<void>;
  /** After the move, still in the turn: what no other merge into this target may overtake. */
  landed: (landing: Landed) => Promise<void>;
} & (
  | { checks: Checks<Run> | null; skipsQueue?: false }
  /** Only a merge without checks may go without a turn. */
  | { checks: null; skipsQueue: true }
);

export interface Landed {
  candidate: Candidate;
  commit: string;
  before: string;
  checkedOutIn: CheckedOutIn;
}

export type QueueResult<Stop, Run extends CheckRun> =
  | ({ kind: "landed" } & Landed)
  | { kind: "stopped"; stop: Stop }
  | { kind: "checks_failed"; run: Run }
  /** `stop` turned true, or a wait was killed, before the turn came. */
  | { kind: "cancelled" }
  /** The merged branch moved during the checks of every attempt; `head`: the last commit checked. */
  | { kind: "branch_moved"; head: string }
  /** The move of the last attempt, never `moved`. */
  | Exclude<MoveResult, { kind: "moved" }>;

/** A merge's place in the queue of its target. */
interface Place {
  queue: Pool<QueuedMerge>;
  self: QueuedMerge;
}

export async function merge<Stop, Run extends CheckRun>(request: MergeRequest<Stop, Run>): Promise<QueueResult<Stop, Run>> {
  if (request.skipsQueue) return takeTurn(request, null);
  const place = await placeInQueue(request);
  const stopped = await waitForTurn(request, place);
  if (stopped !== null) return stopped;
  try {
    return await takeTurn(request, place);
  } finally {
    await place.queue.release(TURN_SLOT);
  }
}

async function placeInQueue<Stop, Run extends CheckRun>(request: MergeRequest<Stop, Run>): Promise<Place> {
  const gitDir = await gitCommonDir(request.exec, request.cwd);
  // Encoded: a branch name's slashes would nest one target's queue in another's.
  const dir = join(gitDir, QUEUES_DIR, encodeURIComponent(request.target));
  const sharing = request.checks?.sharing;
  // The id is unique per merge: two merges of one process queue as two takers.
  const self: QueuedMerge = { id: crypto.randomUUID(), branch: request.branch, gates: sharing?.key ?? null, dropped: sharing?.drops ?? [] };
  return { queue: pool<QueuedMerge>({ dir, size: 1, pollMs: QUEUE_POLL_MS }), self };
}

/** Takes the queue's slot; null once it is held, else why the merge left the queue. */
async function waitForTurn<Stop, Run extends CheckRun>(request: MergeRequest<Stop, Run>, { queue, self }: Place): Promise<QueueResult<Stop, Run> | null> {
  let left: QueueResult<Stop, Run> = { kind: "cancelled" };
  /** Between looks: reports the place, sleeps and lets the caller follow the target; true leaves the queue. */
  const wait = async (): Promise<boolean> => {
    const waiters = await queue.look();
    const waitersAhead = waiters.findIndex((waiter) => waiter.owner.id === self.id);
    const holders = (await queue.isHeld(TURN_SLOT)) ? 1 : 0;
    request.status(`queued for merge, ${waitersAhead + holders} ahead`);
    if ((await request.exec(["sleep", String(QUEUE_POLL_MS / 1000)], { cwd: request.cwd })).killed) return true;
    const stop = await request.whileWaiting();
    if (stop === null) return false;
    left = { kind: "stopped", stop };
    return true;
  };
  const slot = await queue.take(self, { choose: () => queue.holdFree(), stop: request.stop, wait });
  return slot === null ? left : null;
}

async function takeTurn<Stop, Run extends CheckRun>(request: MergeRequest<Stop, Run>, place: Place | null): Promise<QueueResult<Stop, Run>> {
  for (let attempt = 1; ; attempt++) {
    const result = await attemptMerge(request, place, attempt);
    if (result !== null) return result;
  }
}

/** One attempt to land; null when a branch moved under it and another attempt is left. */
async function attemptMerge<Stop, Run extends CheckRun>(
  request: MergeRequest<Stop, Run>,
  place: Place | null,
  attempt: number,
): Promise<QueueResult<Stop, Run> | null> {
  const { exec, cwd, target } = request;
  const isLastAttempt = attempt === MERGE_ATTEMPTS;
  // `cleanup`: a cancel during the checks must still end in their result, not in a killed git command.
  const hasLeftHead = async (head: string): Promise<boolean> => (await git(request.cleanup, cwd, ["rev-parse", "HEAD"])) !== head;

  const prepared = await request.prepare(attempt);
  if (prepared.kind === "stopped") return prepared;
  const { candidate } = prepared;
  const run = await runChecks(request, place, candidate);
  if (run !== null) request.checked(run);
  // The checks of a branch that moved under them ran on no commit's tree: neither their pass nor their failure counts.
  if (await hasLeftHead(candidate.head)) return isLastAttempt ? { kind: "branch_moved", head: candidate.head } : null;
  if (run !== null && run.failing !== null) return { kind: "checks_failed", run };

  const sealed = await request.seal(candidate);
  if (sealed.kind === "stopped") return sealed;
  const { commit } = sealed;
  // Checked too while attempts are left; after this look, or in the last attempt, it stays on the branch.
  if (!isLastAttempt && (await hasLeftHead(candidate.head))) return null;
  // Another host's landing during the checks: this one is tested again on top of it. The last attempt fails at the move.
  await request.refreshTarget?.();
  if (!isLastAttempt && (await isTargetAhead(request, commit))) return null;

  request.status("fast-forward");
  const before = await git(exec, cwd, ["rev-parse", `refs/heads/${target}`]);
  await request.beforeMove({ commit, before });
  const moved = await moveBranch({ ...request, branch: target, commit, before, name: request.branch });
  if (moved.kind === "target_moved" && !isLastAttempt) return null;
  if (moved.kind !== "moved") return moved;
  const landing: Landed = { candidate, commit, before: moved.before, checkedOutIn: moved.checkedOutIn };
  await request.landed(landing);
  return { kind: "landed", ...landing };
}

/** The run that judges the candidate; null when none is needed. */
async function runChecks<Stop, Run extends CheckRun>(request: MergeRequest<Stop, Run>, place: Place | null, candidate: Candidate): Promise<Run | null> {
  const { checks, exec, cwd, status } = request;
  if (checks === null || candidate.isProven) return null;
  const { run, sharing } = checks;
  if (place !== null && sharing !== null) {
    const batch = { exec, cwd, queueDir: place.queue.dir, self: place.self, sharing, candidate };
    if (await isTestedInBatch(batch)) return null;
    const waiting = (await place.queue.look()).map((waiter) => waiter.owner);
    const batchRun = await testBatch(batch, { waiting, run, status });
    if (batchRun !== null) return batchRun;
  }
  status("merge gates");
  return run({ kind: "alone", candidate });
}

/** Whether `refs/heads/<target>` holds commits that `commit` does not. */
async function isTargetAhead({ exec, cwd, target }: Commands & { cwd: string; target: string }, commit: string): Promise<boolean> {
  const result = await exec(["git", "merge-base", "--is-ancestor", `refs/heads/${target}`, commit], { cwd });
  const isAnswered = !result.killed && (result.exitCode === 0 || result.exitCode === 1);
  if (!isAnswered) throw new Error(`git merge-base --is-ancestor ${target} ${commit} in ${cwd}: ${result.output.trim() || "killed"}`);
  return result.exitCode === 1;
}
