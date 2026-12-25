/**
 * Batches of the merge queue (`merge.ts`): the merge whose turn it is tests itself and the merges waiting behind it as
 * one stack, so up to `merge_batch` merges need one gate run.
 * - Only a verdict is shared (`batch.json` in the target's queue folder): each merge still lands itself in its own turn,
 *   and skips its gates there only when its files are those of the stack up to it (`isTestedInBatch`)
 * - Every doubt means "test alone": other files, other gates, a dead or cancelled tester, an unreadable verdict
 * - A failed batch is not split: its members test alone, which finds the culprit with about as many runs as halving
 * - A batch is the merges next in line with the same gates; one that conflicts with the stack (it goes to its coder
 *   once the merge ahead of it landed) or whose branch is gone is left out
 * - The gates pass on the whole stack: a merge landing from it before a later member was cancelled had no run of its own
 * - Only the holder of the queue's slot calls this module, so the verdict needs no lock
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { isRenderedPath } from "memory-store/repo-map";
import { CHANGELOG_FILE, git, mergeCommit, nulList } from "../base/git.ts";
import type { Exec } from "../base/run.ts";
import { errorText, writeAtomic } from "../base/util.ts";
import type { GateRun } from "./gates.ts";

/** What a merge's queue marker says of it. */
export interface QueuedMerge {
  id: string;
  branch: string;
  /** Its gates and how they run, as one comparable text; null: it never shares a run. */
  gates: string | null;
  /** Files it removes in its turn (a wave's acceptance tests), still on its branch while it waits. */
  dropped: readonly string[];
}

/** The last batch of a queue. */
interface BatchVerdict {
  gates: string;
  dropped: string[];
  /** By branch: the stack up to and with it; empty when the batch failed. */
  tested: Record<string, string>;
  /** Members of a failed batch: each tests alone. */
  failed: string[];
}

interface BatchInput {
  exec: Exec;
  root: string;
  queueDir: string;
  self: QueuedMerge;
  /** The gated commit of `self`. */
  head: string;
}

const verdictFile = (queueDir: string): string => join(queueDir, "batch.json");

async function readVerdict(queueDir: string): Promise<BatchVerdict | null> {
  try {
    return JSON.parse(await readFile(verdictFile(queueDir), "utf8")) as BatchVerdict;
  } catch {
    return null;
  }
}

/** Whether a batch passed these gates on the files of `head`; pages and the changelog rendered into a landing before it do not count. */
export async function isTestedInBatch({ exec, root, queueDir, self, head }: BatchInput): Promise<boolean> {
  const verdict = await readVerdict(queueDir);
  const stack = verdict?.tested[self.branch];
  if (verdict === null || stack === undefined || verdict.gates !== self.gates) return false;
  const differing = await exec(["git", "diff", "--name-only", "--no-renames", "-z", stack, head], { cwd: root, maxStdoutChars: 1_000_000 });
  if (differing.exitCode !== 0 || differing.killed) return false;
  return nulList(differing.stdout).every((path) => isRenderedPath(path) || path === CHANGELOG_FILE || verdict.dropped.includes(path));
}

/**
 * Tests `self` with the merges of `waiting` it can share a run with, at most `size` together: the passed run, or null
 * when `self` must test alone. `run` runs the gates on a commit outside the merge's own worktree.
 */
export async function testBatch(
  input: BatchInput & { waiting: readonly QueuedMerge[]; size: number; run: (stack: string, merges: number) => Promise<GateRun>; status: (text: string) => void },
): Promise<GateRun | null> {
  const { exec, root, queueDir, self, head, waiting, size, run, status } = input;
  if (size < 2 || self.gates === null) return null;
  const failedBefore = (await readVerdict(queueDir))?.failed ?? [];
  if (failedBefore.includes(self.id)) return null;

  const members = [self];
  const tested: Record<string, string> = { [self.branch]: head };
  let stack = head;
  for (const next of waiting) {
    if (members.length === size || next.gates !== self.gates || failedBefore.includes(next.id)) break;
    const stacked = await stackOn(exec, root, stack, next.branch);
    if (stacked === null) continue;
    stack = stacked;
    tested[next.branch] = stack;
    members.push(next);
  }
  if (members.length === 1) return null;

  const names = members.map((member) => member.branch).join(", ");
  status(`merge gates of a batch of ${members.length}: ${names}`);
  let passed: GateRun | null = null;
  try {
    const result = await run(stack, members.length);
    if (result.failing === null) passed = result;
    // Cut short by a cancel: no verdict on the others.
    else if (result.failing.killed) return null;
    else status(`the batch failed ${result.failing.argv.join(" ")}, each of it tests alone: ${names}`);
  } catch (error) {
    status(`the batch could not run, each of it tests alone: ${errorText(error)}`);
  }
  const verdict: BatchVerdict = {
    gates: self.gates,
    dropped: members.flatMap((member) => [...member.dropped]),
    tested: passed === null ? {} : tested,
    failed: passed === null ? members.map((member) => member.id) : [],
  };
  // Unwritten it costs only the sharing: the others find no verdict on their files.
  await writeAtomic(verdictFile(queueDir), JSON.stringify(verdict)).catch((error) => status(`the batch's verdict could not be kept: ${errorText(error)}`));
  return passed;
}

/** A merge commit of `branch` onto `stack`, in no worktree; null when they conflict or the branch cannot be merged, e.g. gone with a cancelled merge. */
async function stackOn(exec: Exec, root: string, stack: string, branch: string): Promise<string | null> {
  try {
    const tip = await git(exec, root, ["rev-parse", "--verify", `refs/heads/${branch}`]);
    return (await mergeCommit(exec, root, stack, tip, `factory: test ${branch} in a batch`)).commit;
  } catch {
    return null;
  }
}
