/**
 * Merges a branch into its target: waits for its turn in the target's queue, then prepares, checks, seals and lands it.
 * The turn lasts until `landed` resolves, and a process that dies frees it.
 * A commit that reaches the merged branch after the last look is not landed.
 */
import { join } from "node:path";
import { pool, type Pool } from "memory-store/slot-pool";
import { isTestedInBatch, testBatch, type Candidate, type CheckRun, type Checks, type QueuedMerge } from "./batch.ts";
import { git, gitCommonDir, type Commands } from "./commands.ts";
import { MERGE_ATTEMPTS, moveBranch, type CheckedOutIn, type MoveResult } from "./move.ts";

const QUEUE_POLL_MS = 2_000;
// Older factory releases queue here too; `targets` keeps these queues apart from their single one.
const QUEUES_DIR = join("factory-merge-pool", "targets");
const TURN_SLOT = 1;

export type MergeRequest<Stop, Run extends CheckRun> = Commands & {
  /** The merge's own folder, `branch` checked out. */
  cwd: string;
  branch: string;
  target: string;
  /** Ends the wait for the turn. */
  stop: () => boolean;
  status: (text: string) => void;

  /** Called about every 2 s while queued, to bring a moved target in; a `Stop` leaves the queue. */
  whileWaiting: () => Promise<Stop | null>;
  /** Called per attempt (from 1) to bring the target in and judge the branch; a `Stop` ends the merge. */
  prepare: (attempt: number) => Promise<{ kind: "ready"; candidate: Candidate } | { kind: "stopped"; stop: Stop }>;
  /** Told of each check run this merge made, its own or a passed batch, before the run is judged. */
  checked: (run: Run) => void;
  /** Returns the commit that lands for a checked candidate; a `Stop` ends the merge. */
  seal: (candidate: Candidate) => Promise<{ kind: "sealed"; commit: string } | { kind: "stopped"; stop: Stop }>;
  /** After `seal`: brings in what other hosts landed on the target. */
  refreshTarget?: () => Promise<void>;
  /** Awaited before each try to move the target; a throw prevents the move. */
  beforeMove: (move: { commit: string; before: string }) => void | Promise<void>;
  /** Runs after the move, before any other queued merge into this target gets its turn. */
  landed: (landing: Landed) => Promise<void>;
} & (
  | { checks: Checks<Run> | null; skipsQueue?: false }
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
  /** The merged branch moved during every attempt; `head` is the last commit checked. */
  | { kind: "branch_moved"; head: string }
  | Exclude<MoveResult, { kind: "moved" }>;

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
  // A new id per merge: two merges of one process queue separately.
  const self: QueuedMerge = { id: crypto.randomUUID(), branch: request.branch, gates: sharing?.key ?? null, dropped: sharing?.drops ?? [] };
  return { queue: pool<QueuedMerge>({ dir, size: 1, pollMs: QUEUE_POLL_MS }), self };
}

/** Returns null once the turn is held, else why the merge left the queue. */
async function waitForTurn<Stop, Run extends CheckRun>(request: MergeRequest<Stop, Run>, { queue, self }: Place): Promise<QueueResult<Stop, Run> | null> {
  let left: QueueResult<Stop, Run> = { kind: "cancelled" };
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

/** Returns null when a branch moved under the attempt and another one is left. */
async function attemptMerge<Stop, Run extends CheckRun>(
  request: MergeRequest<Stop, Run>,
  place: Place | null,
  attempt: number,
): Promise<QueueResult<Stop, Run> | null> {
  const { exec, cwd, target } = request;
  const isLastAttempt = attempt === MERGE_ATTEMPTS;
  // `cleanup`: after a cancel during the checks, their result must still come out.
  const hasLeftHead = async (head: string): Promise<boolean> => (await git(request.cleanup, cwd, ["rev-parse", "HEAD"])) !== head;

  const prepared = await request.prepare(attempt);
  if (prepared.kind === "stopped") return prepared;
  const { candidate } = prepared;
  const run = await runChecks(request, place, candidate);
  if (run !== null) request.checked(run);
  // If the branch moved during the checks, neither their pass nor their failure counts.
  if (await hasLeftHead(candidate.head)) return isLastAttempt ? { kind: "branch_moved", head: candidate.head } : null;
  if (run !== null && run.failing !== null) return { kind: "checks_failed", run };

  const sealed = await request.seal(candidate);
  if (sealed.kind === "stopped") return sealed;
  const { commit } = sealed;
  if (!isLastAttempt && (await hasLeftHead(candidate.head))) return null;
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

/** Returns null when the candidate needs no run of its own. */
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

async function isTargetAhead({ exec, cwd, target }: Commands & { cwd: string; target: string }, commit: string): Promise<boolean> {
  const result = await exec(["git", "merge-base", "--is-ancestor", `refs/heads/${target}`, commit], { cwd });
  const isAnswered = !result.killed && (result.exitCode === 0 || result.exitCode === 1);
  if (!isAnswered) throw new Error(`git merge-base --is-ancestor ${target} ${commit} in ${cwd}: ${result.output.trim() || "killed"}`);
  return result.exitCode === 1;
}
