import { expect, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { WorkspaceView } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { lockHeld } from "../base/lock.ts";
import { stopJob } from "../base/job.ts";
import { registerRepo } from "../base/settings.ts";
import { caseDir, git, makeRepo, noted, until, useCoreFixture } from "../task/core-test-kit.ts";
import { useInProcessRunners } from "./runner-test-kit.ts";
import { reviewJob } from "./workspace-review.ts";
import { announceSession } from "./workspace-turns.ts";
import { findWorkspace, updateWorkspace } from "./workspaces.ts";

const runners = useInProcessRunners();
useCoreFixture();

const REVIEW_TEST_TIMEOUT_MS = 60_000;
/** What the fake reviewer's one message costs. */
const FAKE_REVIEW_COST = 0.5;

/** A workspace with open work: a tracked file changed and a new file, neither committed. */
async function workspaceWithOpenWork(): Promise<WorkspaceView> {
  const repo = makeRepo();
  await registerRepo(repo);
  const workspace = await callAction("workspaces.open", { repo, title: "fix the form" });
  const tracked = git(workspace.path!, "ls-files").split("\n")[0];
  writeFileSync(join(workspace.path!, tracked), "changed by the outside agent\n");
  writeFileSync(join(workspace.path!, "new.txt"), "new\n");
  return workspace;
}

/** What an edit of the reviewer would change: HEAD, the status and every changed file's content. */
function worktreeState(path: string): string {
  const status = git(path, "status", "--porcelain", "--untracked-files=all");
  const changed = git(path, "ls-files", "--modified", "--others", "--exclude-standard").split("\n");
  return [git(path, "rev-parse", "HEAD"), status, ...changed.map((file) => readFileSync(join(path, file), "utf8"))].join("\n");
}

async function reviewed(workspace: WorkspaceView): Promise<WorkspaceView> {
  const started = await callAction("workspaces.review", { id: workspace.id });
  expect(started).toMatchObject({ state: "reviewing", review: { state: "running" } });
  return reviewEnded(workspace);
}

async function reviewEnded(workspace: WorkspaceView): Promise<WorkspaceView> {
  await until(async () => (await findWorkspace(workspace.id)).state !== "reviewing", REVIEW_TEST_TIMEOUT_MS);
  return callAction("workspaces.get", { id: workspace.id });
}

test.each([
  ["reject", { state: "done", verdict: "changes", findings: ["x.txt:1 major: x is wrong", "x.txt minor: style"] }],
  ["approve", { state: "done", verdict: "approve", findings: [] }],
])(
  "a review whose reviewer answers %s ends done with its findings as lines, the worktree unchanged and its cost counted",
  async (verdict, review) => {
    process.env.FAKE_VERDICT_wave = verdict;
    const workspace = await workspaceWithOpenWork();
    const before = worktreeState(workspace.path!);

    const view = await reviewed(workspace);

    expect(view).toMatchObject({ state: "open", review });
    expect(view.cost).toBeCloseTo(FAKE_REVIEW_COST);
    expect(worktreeState(workspace.path!)).toBe(before);
    expect(noted<{ diff: string }>("reviewed")[0].diff).toContain("new.txt");
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a target that moved during the review reaches the workspace once the review ended",
  async () => {
    process.env.FAKE_VERDICT_wave = "approve";
    const workspace = await workspaceWithOpenWork();
    await announceSession(await findWorkspace(workspace.id));
    await callAction("workspaces.review", { id: workspace.id });
    writeFileSync(join(workspace.repo, "moved.txt"), "moved\n");
    git(workspace.repo, "add", "moved.txt");
    git(workspace.repo, "commit", "--quiet", "-m", "move main");

    await until(() => existsSync(join(workspace.path!, "moved.txt")), REVIEW_TEST_TIMEOUT_MS);
    expect((await findWorkspace(workspace.id)).state).toBe("open");
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "an approved workspace is reviewed again only once its files or its target changed",
  async () => {
    process.env.FAKE_VERDICT_wave = "approve";
    const workspace = await workspaceWithOpenWork();
    await reviewed(workspace);

    const again = await callAction("workspaces.review", { id: workspace.id });
    expect(again).toMatchObject({ state: "open", review: { state: "done", verdict: "approve" } });
    expect(noted("reviewed")).toHaveLength(1);

    writeFileSync(join(workspace.path!, "new.txt"), "changed\n");
    await reviewed(workspace);
    git(workspace.repo, "commit", "--quiet", "--allow-empty", "-m", "move main");
    await reviewed(workspace);
    expect(noted("reviewed")).toHaveLength(3);
  },
  REVIEW_TEST_TIMEOUT_MS,
);

const BRIEF = "Keep the typed name after a failed login.\n\nNo retry limit is deliberate.";

test.each([
  ["a brief", BRIEF, { brief: BRIEF }],
  ["no brief", undefined, {}],
  ["a blank brief", " \n", {}],
])(
  "a review with %s: the reviewer and the view, running and done, carry exactly the brief given",
  async (_name, brief, kept) => {
    const workspace = await workspaceWithOpenWork();

    const started = await callAction("workspaces.review", { id: workspace.id, brief });
    const ended = await reviewEnded(workspace);

    expect(started.review).toStrictEqual({ state: "running", ...kept });
    expect(ended.review).toStrictEqual({ state: "done", verdict: "approve", findings: [], ...kept });
    expect(noted<{ prompt: string }>("reviewed")[0].prompt.includes(BRIEF)).toBe("brief" in kept);
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a review whose runner was stopped is resumed with the brief it was started with",
  async () => {
    runners.isolated();
    const gate = join(caseDir, "review-gate");
    process.env.FAKE_REVIEW_GATE = gate;
    const workspace = await workspaceWithOpenWork();
    await callAction("workspaces.review", { id: workspace.id, brief: BRIEF });
    await until(() => noted<string>("reviewing").length > 0, REVIEW_TEST_TIMEOUT_MS);
    await stopJob(reviewJob, workspace.id);

    writeFileSync(gate, "");
    await callAction("workspaces.get", { id: workspace.id });
    const ended = await reviewEnded(workspace);

    expect(ended.review).toMatchObject({ state: "done", verdict: "approve", brief: BRIEF });
    expect(noted<{ prompt: string }>("reviewed").at(-1)!.prompt).toContain(BRIEF);
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a failed reviewer run ends done with verdict changes and one finding saying so",
  async () => {
    process.env.FAKE_PI_EXIT = "1";
    const workspace = await workspaceWithOpenWork();

    const view = await reviewed(workspace);

    expect(view.state).toBe("open");
    expect(view.review).toMatchObject({ state: "done", verdict: "changes" });
    expect(view.review?.state === "done" && view.review.findings.length).toBe(1);
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a review that ends while a sync left conflict markers keeps the state conflict, so no review starts on it",
  async () => {
    const gate = join(caseDir, "review-gate");
    process.env.FAKE_REVIEW_GATE = gate;
    const workspace = await workspaceWithOpenWork();
    await callAction("workspaces.review", { id: workspace.id });
    await until(() => noted<string>("reviewing").length > 0, REVIEW_TEST_TIMEOUT_MS);
    await updateWorkspace(workspace.id, (record) => ({ ...record, conflict: { files: ["new.txt"], target: record.target } }));

    writeFileSync(gate, "");
    await until(async () => (await findWorkspace(workspace.id)).state !== "reviewing", REVIEW_TEST_TIMEOUT_MS);

    expect((await findWorkspace(workspace.id)).state).toBe("conflict");
    await expect(callAction("workspaces.review", { id: workspace.id })).rejects.toThrow();
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a review of a workspace released meanwhile keeps it released and leaves no snapshot ref behind",
  async () => {
    const gate = join(caseDir, "review-gate");
    process.env.FAKE_REVIEW_GATE = gate;
    const workspace = await workspaceWithOpenWork();
    await callAction("workspaces.review", { id: workspace.id });
    await until(() => noted<string>("reviewing").length > 0, REVIEW_TEST_TIMEOUT_MS);
    expect(git(workspace.path!, "for-each-ref", "refs/factory/workspace-reviews")).not.toBe("");

    await callAction("workspaces.release", { id: workspace.id });
    writeFileSync(gate, "");
    await until(async () => !(await lockHeld(reviewJob.files(workspace.id).lock)), REVIEW_TEST_TIMEOUT_MS);

    expect(await findWorkspace(workspace.id)).toMatchObject({ state: "released", path: null });
    expect(git(workspace.path!, "for-each-ref", "refs/factory/workspace-reviews")).toBe("");
  },
  REVIEW_TEST_TIMEOUT_MS,
);
