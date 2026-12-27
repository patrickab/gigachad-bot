/**
 * The steps of a task that need nothing of its wave: what removing it drops, a command to it at rest, and its diff.
 * - A command to a resting task goes through a new runner, once the last one has ended
 * - The steps that read or change a task's wave (its lookup, its checked actions, pokes): `wave/wave-task-steps.ts`
 */
import { existsSync } from "node:fs";
import { sendCommand, liveRunners, localBranchExists, unmergedWork, worktreeOfBranch, type RunnerEnv, type UnmergedWork } from "./launch.ts";
import { sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { taskMainBranch } from "./session-inbox.ts";
import { rebuild } from "./state.ts";
import type { TaskRecord } from "./tasks.ts";
import { diffFileCounts, git, isCommitPresent, snapshotTree, taskBase, treeDiff } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { FactoryError, plural, short } from "../base/util.ts";

/** Where a task's diff starts: its target branch, or the commit the task started on. */
export const DIFF_STARTS = ["target", "start"] as const;
export type DiffStart = (typeof DIFF_STARTS)[number];

/**
 * `tasks.diff`: the task's patch, its paths and its files' counts.
 * - Done and merged: its merge commit against that one's parent; its branch and target may be gone
 * - Else, also when a merged task runs again, against `taskBase`, where its reviewer's diff starts (`since` start: against the
 *   commit the task started on, which also shows what was merged in from its target meanwhile): its worktree with uncommitted work, without one its branch
 */
export async function taskDiff(record: TaskRecord, since: DiffStart = "target"): Promise<{ base: string; diff: string; paths: string[]; files: Awaited<ReturnType<typeof diffFileCounts>> }> {
  const entries = await sessionEntries(await sessionFile({ dir: record.sessionDir, id: record.sessionId }));
  const snapshot = rebuild(entries);
  const task = snapshot?.task;
  if (task === undefined) throw new FactoryError("refused", `task ${short(record.id)} has not started yet, so it has no diff`);
  const merged = snapshot?.state === "done" ? snapshot.mergedCommit : null;
  if (merged !== null) return diffBetween(record.repo, await git(runCommand, record.repo, ["rev-parse", `${merged}^`]), `${merged}^{tree}`);
  if (!(await localBranchExists(record.repo, record.branch))) throw new FactoryError("refused", `the branch ${record.branch} of task ${short(record.id)} does not exist`);
  if (since === "start" && !(await isCommitPresent(runCommand, record.repo, task.baseSha))) throw new FactoryError("refused", `the commit task ${short(record.id)} started on is gone from ${record.repo}`);
  const base = since === "start" ? task.baseSha : await taskBase(runCommand, record.repo, task, `refs/heads/${record.branch}`);
  const worktree = await worktreeOfBranch(record.repo, record.branch);
  // Git lists a deleted worktree until it is pruned
  const tree = worktree === undefined || !existsSync(worktree) ? await git(runCommand, record.repo, ["rev-parse", `refs/heads/${record.branch}^{tree}`]) : await snapshotTree(runCommand, worktree);
  return diffBetween(record.repo, base, tree);
}

async function diffBetween(repo: string, base: string, tree: string): ReturnType<typeof taskDiff> {
  const { patch, paths } = await treeDiff(runCommand, repo, base, tree);
  return { base, diff: patch, paths, files: await diffFileCounts(runCommand, repo, base, tree) };
}

async function requireNoRunner(record: TaskRecord): Promise<void> {
  if ((await liveRunners(record)).length > 0) throw new FactoryError("busy", `the runner of task ${short(record.id)} is still ending, try again in a few seconds`);
}

/** A command for a task at rest goes through a new runner; the last one must have ended first. */
export async function sendToRestingTask(record: TaskRecord, message: string, env: RunnerEnv | undefined): Promise<void> {
  await requireNoRunner(record);
  await sendCommand(record, message, env);
}

/** `1 unmerged commit (not on main)`, the count always named. */
function unmergedText(work: UnmergedWork, target: string | undefined): string {
  return `${plural(work.commits, "unmerged commit")} (not on ${target ?? "any other branch"})`;
}

/**
 * What removing the task would drop; refused (detail `force`) without `force` when that is anything. `landed`: its
 * commits are merged whatever its branch holds (a done task of a merged wave: squashed or rebased, they are copies there).
 */
export async function droppedWork(record: TaskRecord, force: boolean, landed = false): Promise<string | null> {
  const target = await taskMainBranch(record.sessionDir, record.sessionId);
  const work = await unmergedWork(record, target);
  if (landed) work.commits = 0;
  const dropsWork = work.commits > 0;
  if (dropsWork && !force) {
    throw new FactoryError("refused", `task ${short(record.id)} has ${unmergedText(work, target)}, give force: true to remove it anyway`, { force: true });
  }
  return dropsWork ? unmergedText(work, target) : null;
}
