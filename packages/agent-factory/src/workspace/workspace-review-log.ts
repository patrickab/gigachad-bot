/**
 * The review log of a workspace (contract `review-records`): one line per review whose reviewer ran to its end, the
 * only place of the earlier reviews, since the workspace record keeps the latest alone.
 */
import type { EarlierFinding, Finding } from "agent-definitions/contracts";
import { appendFile, mkdir, readdir } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { AgentLaunch, ReviewStatus, Usage } from "../answers.ts";
import { ifMissing, readJsonl } from "../base/util.ts";
import { reviewDiffFile } from "../task/reviewer.ts";
import { reviewDir } from "./workspace-review.ts";

export type RecordedWorkspaceReview = {
  /** ISO, its end. */
  at: string;
  /** The reviewer's session, a fresh one per review: identifies the review. */
  session: string;
  verdict: "approved" | "rejected" | "failed";
  status: ReviewStatus;
  agent: AgentLaunch;
  /** All open after it, carried-over ones included. */
  findings: Finding[];
  /** What the reviewer said of the findings it was given. */
  earlier: EarlierFinding[];
  usage: Usage;
  wallMs: number;
  tree: string;
  /** The commit its patch is against. */
  base: string;
  /** The release of the factory that ran it; null: a checkout. */
  release: string | null;
};

const logFile = (workspaceId: string): string => join(reviewDir(workspaceId), "reviews.jsonl");

/** The folder of a workspace's reviewer sessions, which keeps the diff of every review. */
export const reviewSessionDir = (workspaceId: string): string => join(reviewDir(workspaceId), "session");

/** The diff (`{paths, patch}`) the reviewer of `session` was given. */
export const workspaceReviewDiffFile = (workspaceId: string, session: string): string => reviewDiffFile(reviewSessionDir(workspaceId), session);

export async function appendWorkspaceReview(workspaceId: string, review: RecordedWorkspaceReview): Promise<void> {
  await mkdir(reviewDir(workspaceId), { recursive: true });
  await appendFile(logFile(workspaceId), `${JSON.stringify(review)}\n`);
}

/** Oldest first. */
export async function readWorkspaceReviews(workspaceId: string): Promise<RecordedWorkspaceReview[]> {
  return readJsonl<RecordedWorkspaceReview>(logFile(workspaceId));
}

/** The recorded reviews of every workspace, landed and released ones included, each workspace's oldest first. */
export async function readAllWorkspaceReviews(): Promise<(RecordedWorkspaceReview & { workspace: string })[]> {
  const reviewDirs = dirname(reviewDir("any"));
  const workspaceIds = await ifMissing(readdir(reviewDirs), []);
  const reviews = await Promise.all(
    workspaceIds.map(async (workspace) => (await readWorkspaceReviews(workspace)).map((review) => ({ workspace, ...review }))),
  );
  return reviews.flat();
}
