/**
 * `workspaces.review`: the factory reviewer judges a workspace's diff against its base, as a detached job (contract
 * `workspaces`, section Review of `workspace-internals`); the runner entry `workspace-review-runner.ts` does the review.
 * - The worktree's state at the call, open work included, is a snapshot commit kept alive by `reviewSnapshotRef`
 *   until the runner ends: a resumed review judges the same state, the outside agent may go on editing meanwhile
 * - A kind of `src/base/job.ts` whose record is the workspace record: the job runs while the state is `reviewing`,
 *   and the runner leaves that state before it gives its lock up
 * - An approval holds until the worktree or the target changes: a review asked for again meanwhile starts no job, the
 *   open workspace keeps the approval it has
 * - The outside agent's brief lives in the record's `review`, so a resumed review and the ended one still carry it; the
 *   earlier findings it is given stay in the record until it ended
 * - Its pid lock, log and reviewer session live under `<factory home>/workspace-reviews/<id>/`
 */
import type { FindingToSettle } from "agent-definitions/contracts";
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { git, snapshotCommit, snapshotTree } from "../base/git.ts";
import { readJob, startJob, type JobKind } from "../base/job.ts";
import { runCommand } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { isBusy, nonEmpty, short } from "../base/util.ts";
import { findWorkspace, listWorkspaces, requireTargetBranch, requireWorkspaceAction, restingState, updateWorkspace, type WorkspaceRecord } from "./workspaces.ts";

/** The directory of a workspace's review job: its lock, log and the reviewer's session dir. */
export const reviewDir = (id: string): string => join(factoryHome(), "workspace-reviews", id);

/** The ref that keeps the snapshot of the reviewed worktree alive while its review runs. */
export const reviewSnapshotRef = (id: string): string => `refs/factory/workspace-reviews/${id}`;

export async function dropReviewSnapshot(repo: string, id: string): Promise<void> {
  await git(runCommand, repo, ["update-ref", "-d", reviewSnapshotRef(id)]);
}

export const reviewJob: JobKind<WorkspaceRecord> = {
  name: "workspace review",
  runner: join(import.meta.dirname, "workspace-review-runner.ts"),
  files: (id) => ({ lock: join(reviewDir(id), "runner.lock"), log: join(reviewDir(id), "runner.log") }),
  ids: async () => (await listWorkspaces()).map((record) => record.id),
  read: findWorkspace,
  ended: (record) => record.state !== "reviewing",
  origin: () => null,
};

type Reviewed = NonNullable<WorkspaceRecord["reviewed"]>;

/** What a review of `tree`, the worktree's state on top of its HEAD, judges now. */
async function reviewedNow(record: WorkspaceRecord, tree: string): Promise<Reviewed> {
  const target = await git(runCommand, record.repo, ["rev-parse", `refs/heads/${record.target}`]);
  return { tree, target, base: await git(runCommand, record.path!, ["merge-base", "HEAD", target]) };
}

/** Whether the workspace's last review approved exactly what a new one would judge. */
function isStillApproved({ review, reviewed }: WorkspaceRecord, now: Reviewed): boolean {
  if (review?.state !== "done" || review.verdict !== "approve") return false;
  return reviewed?.tree === now.tree && reviewed.target === now.target && reviewed.base === now.base;
}

export interface ReviewRequest {
  brief?: string;
  /** The findings of earlier reviews: those to settle and those a ruling closed. */
  earlier?: FindingToSettle[];
}

/**
 * Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`
 * counts as none. Answers the open workspace as it is while its approval still holds.
 */
export async function startReview(id: string, { brief, earlier }: ReviewRequest, env: RunnerEnv): Promise<WorkspaceRecord> {
  const record = await findWorkspace(id);
  requireWorkspaceAction(record, "workspaces.review");
  await requireTargetBranch(record);
  if (isStillApproved(record, await reviewedNow(record, await snapshotTree(runCommand, record.path!)))) {
    // Read again: a landing or sync may have started meanwhile.
    const current = await findWorkspace(record.id);
    requireWorkspaceAction(current, "workspaces.review");
    return current;
  }
  const givenBrief = nonEmpty(brief);
  const review: WorkspaceRecord["review"] = givenBrief === undefined ? { state: "running" } : { state: "running", brief: givenBrief };
  let reviewing = record;
  await mkdir(reviewDir(record.id), { recursive: true });
  await startJob(reviewJob, record.id, {
    env,
    cwd: record.repo,
    declare: async () => {
      const snapshot = await snapshotCommit(runCommand, record.path!, `chore: the worktree of workspace ${short(record.id)} under review`);
      const reviewed = await reviewedNow(record, await git(runCommand, record.repo, ["rev-parse", `${snapshot}^{tree}`]));
      await git(runCommand, record.repo, ["update-ref", reviewSnapshotRef(record.id), snapshot]);
      try {
        reviewing = await updateWorkspace(record.id, (current) => {
          requireWorkspaceAction(current, "workspaces.review");
          return { ...current, state: "reviewing", review, reviewed, earlierFindings: earlier };
        });
      } catch (error) {
        await dropReviewSnapshot(record.repo, record.id);
        throw error;
      }
    },
    discard: async () => {
      await updateWorkspace(record.id, (current) => ({ ...current, state: restingState(current.conflict), review: record.review, reviewed: record.reviewed, earlierFindings: undefined }));
    },
  });
  return reviewing;
}

/** Starts an interrupted review of a `reviewing` workspace again; nothing while its job runs. */
export async function resumeReview(record: WorkspaceRecord, env: RunnerEnv): Promise<void> {
  if (record.state !== "reviewing") return;
  if ((await readJob(reviewJob, record.id)).state !== "interrupted") return;
  // Two readers may resume the same review at once: the one that finds the lock taken leaves it to the other.
  await startJob(reviewJob, record.id, { env, cwd: record.repo }).catch((error: unknown) => {
    if (!isBusy(error)) throw error;
  });
}
