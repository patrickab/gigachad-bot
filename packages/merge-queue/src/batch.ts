/**
 * Lets queued merges share one check run: the next in line are tested as one stack and each still lands in its own turn.
 * A merge tests alone when in doubt or after its batch failed.
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { writeAtomic } from "memory-store";
import { isSuccess, type Exec } from "./commands.ts";

/** What one attempt would land, once the caller prepared the branch. */
export interface Candidate {
  /** HEAD of the merge's folder: the commit the checks judge. */
  head: string;
  /** The commit the change is measured against; only handed back to the caller. */
  base: string;
  /** The checks already passed on `head`: they do not run. */
  isProven: boolean;
}

export interface CheckRun {
  failing: { argv: string[]; killed: boolean } | null;
}

export type CheckSubject =
  /** Check the merge's own folder, which is at `candidate.head`. */
  | { kind: "alone"; candidate: Candidate }
  /** Check `commit`, the stack of `merges` (at least 2) merges, outside the merge's own folder. */
  | { kind: "batch"; candidate: Candidate; commit: string; merges: number };

export interface Checks<Run extends CheckRun> {
  run: (subject: CheckSubject) => Promise<Run>;
  /** Null: this merge never shares a run. */
  sharing: Sharing | null;
}

export interface Sharing {
  /** Identifies the checks and how they run: only merges with the same key share a run. */
  key: string;
  /** The most merges one run may cover; 1: this merge starts no batch, but may use the verdict of one. */
  size: number;
  /** Files this merge removes in its turn, still on its branch while it waits. */
  drops: readonly string[];
  /** Whether a file may differ from the tested stack without a new run. */
  isUnchecked: (path: string) => boolean;
  /** Merges `branch` onto `onto` in no worktree and returns the commit; null or a throw leaves it out of the batch. */
  stack: (onto: string, branch: string) => Promise<string | null>;
}

// Older factory releases read and write `QueuedMerge` and `BatchVerdict` too: add only optional fields.
export interface QueuedMerge {
  id: string;
  branch: string;
  /** `Sharing.key`; null: it never shares a run. */
  gates: string | null;
  dropped: readonly string[];
}

interface BatchVerdict {
  gates: string;
  dropped: string[];
  /** By branch: the stack up to and with it; empty when the batch failed. */
  tested: Record<string, string>;
  /** Ids of the members of a failed batch: each tests alone. */
  failed: string[];
}

interface Batch {
  exec: Exec;
  cwd: string;
  queueDir: string;
  self: QueuedMerge;
  sharing: Sharing;
  candidate: Candidate;
}

const MAX_DIFF_CHARS = 1_000_000;

const verdictFile = (queueDir: string): string => join(queueDir, "batch.json");

async function readVerdict(queueDir: string): Promise<BatchVerdict | null> {
  try {
    const verdict = JSON.parse(await readFile(verdictFile(queueDir), "utf8")) as BatchVerdict | null;
    return verdict?.tested && verdict.dropped ? verdict : null;
  } catch {
    // Missing or unreadable: the merge tests alone.
    return null;
  }
}

/** Whether a batch passed these checks on the candidate's files, unchecked and dropped files aside. */
export async function isTestedInBatch({ exec, cwd, queueDir, self, sharing, candidate }: Batch): Promise<boolean> {
  const verdict = await readVerdict(queueDir);
  const stack = verdict?.tested[self.branch];
  if (verdict === null || stack === undefined || verdict.gates !== sharing.key) return false;
  const argv = ["git", "diff", "--name-only", "--no-renames", "-z", stack, candidate.head];
  const differing = await exec(argv, { cwd, maxStdoutChars: MAX_DIFF_CHARS });
  if (!isSuccess(differing) || differing.stdoutTruncated) return false;
  const paths = differing.stdout.split("\0").filter((path) => path !== "");
  return paths.every((path) => sharing.isUnchecked(path) || verdict.dropped.includes(path));
}

async function tryStack(sharing: Sharing, onto: string, branch: string): Promise<string | null> {
  try {
    return await sharing.stack(onto, branch);
  } catch {
    // A cancelled merge's branch may be gone.
    return null;
  }
}

/** Stacks onto `self` the merges of `waiting` that can share its run; `tested` maps each branch to the stack up to it. */
async function stackBatch({ self, sharing, candidate }: Batch, waiting: readonly QueuedMerge[], failedBefore: string[]) {
  const members = [self];
  const tested: Record<string, string> = { [self.branch]: candidate.head };
  let stack = candidate.head;
  for (const next of waiting) {
    if (members.length >= sharing.size || next.gates !== sharing.key || failedBefore.includes(next.id)) break;
    const stacked = await tryStack(sharing, stack, next.branch);
    if (stacked === null) continue;
    stack = stacked;
    tested[next.branch] = stack;
    members.push(next);
  }
  return { members, tested, stack };
}

const errorText = (error: unknown): string => (error instanceof Error ? error.message : String(error));

/** Tests `self` in a batch: returns the passed run, or null when `self` must test alone. */
export async function testBatch<Run extends CheckRun>(
  batch: Batch,
  { waiting, run, status }: { waiting: readonly QueuedMerge[]; run: Checks<Run>["run"]; status: (text: string) => void },
): Promise<Run | null> {
  const { queueDir, self, sharing, candidate } = batch;
  const failedBefore = (await readVerdict(queueDir))?.failed ?? [];
  if (failedBefore.includes(self.id)) return null;
  const { members, tested, stack } = await stackBatch(batch, waiting, failedBefore);
  if (members.length === 1) return null;

  const names = members.map((member) => member.branch).join(", ");
  status(`merge gates of a batch of ${members.length}: ${names}`);
  let passed: Run | null = null;
  try {
    const result = await run({ kind: "batch", candidate, commit: stack, merges: members.length });
    if (result.failing === null) passed = result;
    // Cut short by a cancel: no verdict on the others.
    else if (result.failing.killed) return null;
    else status(`the batch failed ${result.failing.argv.join(" ")}, each of it tests alone: ${names}`);
  } catch (error) {
    status(`the batch could not run, each of it tests alone: ${errorText(error)}`);
  }
  const verdict: BatchVerdict = {
    gates: sharing.key,
    dropped: members.flatMap((member) => [...member.dropped]),
    tested: passed === null ? {} : tested,
    failed: passed === null ? members.map((member) => member.id) : [],
  };
  // No lock: only the holder of the queue's turn gets here. A failed write only loses the sharing.
  await writeAtomic(verdictFile(queueDir), JSON.stringify(verdict)).catch((error) => status(`the batch's verdict could not be kept: ${errorText(error)}`));
  return passed;
}
