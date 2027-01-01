/**
 * The review of a workspace, through the actions a client calls. What the reviewer answers, a failed one and a stopped
 * runner run a thread (played by `in-process-agents-test-kit.ts`, else on the fake Pi engine); the tests of the review
 * around it and of a run without a valid verdict stand in for the reviewer's run (`useStandInReviewer`).
 */
import { expect, onTestFinished, spyOn, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { isRejecting, severity, type FindingToSettle, type Severity } from "agent-definitions/contracts";
import type { WorkspaceView } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { lockHeld } from "../base/lock.ts";
import { stopJob } from "../base/job.ts";
import { registerRepo } from "../base/home.ts";
import { readMapUse } from "../agents/map-use.ts";
import { git, noted, until } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import * as reviewer from "../task/reviewer.ts";
import { workspaceCard } from "../views/cards.ts";
import { workspace } from "../views/view-fixtures.ts";
import { callServerTool, fakePiPrompt, streamedText } from "../../../harness-bridge/test/support/fakePi.ts";
import { useInProcessRunners } from "./runner-test-kit.ts";
import { readWorkspaceReviews, workspaceReviewDiffFile } from "./workspace-review-log.ts";
import { reviewJob } from "./workspace-review.ts";
import { announceSession } from "./workspace-turns.ts";
import { findWorkspace, updateWorkspace } from "./workspaces.ts";
import { useFakePiModels, useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";

const agents = useInProcessAgents();
const runners = useInProcessRunners();
useCoreFixture();

const REVIEW_TEST_TIMEOUT_MS = 60_000;
/** What the fake reviewer's one message costs. */
const FAKE_REVIEW_COST = 0.5;

/** Until the test ends, the reviewer approves without a `pi` (or ends `status`), once `ended` resolves; answers its runs' inputs. */
function useStandInReviewer(ended: Promise<void> = Promise.resolve(), status: reviewer.ReviewerRun["status"] = "ok"): reviewer.ReviewerLaunch[] {
  const launches: reviewer.ReviewerLaunch[] = [];
  const standIn = spyOn(reviewer, "runReviewer").mockImplementation(async (launch) => {
    launches.push(launch);
    await ended;
    const usage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 };
    return { status, findings: [], earlier: [], uiChecks: [], sessionId: launch.sessionId, sessionFile: null, agent: launch.agent, usage, wallMs: 0, edited: [] };
  });
  onTestFinished(() => standIn.mockRestore());
  return launches;
}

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

test(
  "a review whose reviewer rejects, then one whose reviewer approves, ends done with its findings typed and as lines, the worktree unchanged and its cost counted",
  async () => {
    process.env.FACTORY_FAKE_VERDICT_wave = "reject approve";
    const workspace = await workspaceWithOpenWork();
    const before = worktreeState(workspace.path!);

    const rejected = await reviewed(workspace);
    expect(rejected).toMatchObject({
      state: "open",
      review: {
        state: "done",
        verdict: "changes",
        findings: [expect.stringMatching(/^x\.txt:1 high: x is wrong/), expect.stringMatching(/^x\.txt medium: style/)],
        typedFindings: [
          { id: expect.any(String), file: "x.txt", line: 1, severity: "high", claim: "x is wrong" },
          { id: expect.any(String), file: "x.txt", line: null, severity: "medium", claim: "style" },
        ],
        failure: null,
      },
    });
    expect(rejected.cost).toBeCloseTo(FAKE_REVIEW_COST);
    expect(noted<{ diff: string }>("reviewed")[0].diff).toContain("new.txt");

    const approved = await reviewed(workspace);
    expect(approved).toMatchObject({ state: "open", review: { state: "done", verdict: "approve", findings: [] } });
    expect(approved.cost).toBeCloseTo(2 * FAKE_REVIEW_COST);
    expect(worktreeState(workspace.path!)).toBe(before);
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a workspace review records its delivered map views with its session and the workspace as run",
  async () => {
    const launches = useStandInReviewer();
    const workspace = await workspaceWithOpenWork();
    await reviewed(workspace);

    const deliveries = (await readMapUse(null)).filter((use) => use.kind === "delivered" && use.run === workspace.id);
    expect(deliveries.length).toBeGreaterThan(0);
    expect(deliveries).toEqual(deliveries.map(() => expect.objectContaining({ role: "reviewer", session: launches[0]!.sessionId })));
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "each review of a workspace leaves a log line with its own session, tree, findings, cost and patch, and its tree stays in git",
  async () => {
    process.env.FACTORY_FAKE_VERDICT_wave = "reject approve";
    const workspace = await workspaceWithOpenWork();
    await reviewed(workspace);
    writeFileSync(join(workspace.path!, "new.txt"), "second\n");
    await reviewed(workspace);

    const reviews = await readWorkspaceReviews(workspace.id);
    expect(reviews).toMatchObject([
      { verdict: "rejected", status: "ok", findings: [{ claim: "x is wrong" }, { claim: "style" }], usage: { cost: FAKE_REVIEW_COST }, release: null },
      { verdict: "approved", status: "ok", findings: [], usage: { cost: FAKE_REVIEW_COST }, release: null },
    ]);
    const [first, second] = reviews;
    expect(second!.session).not.toBe(first!.session);
    expect(second!.tree).not.toBe(first!.tree);
    const patchOf = (session: string) => JSON.parse(readFileSync(workspaceReviewDiffFile(workspace.id, session), "utf8")).patch;
    expect(patchOf(first!.session)).toContain("+new");
    expect(patchOf(second!.session)).toContain("+second");

    git(workspace.repo, "prune", "--expire=now");
    expect(git(workspace.repo, "show", `${first!.tree}:new.txt`)).toBe("new");
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a target that moved during the review reaches the workspace once the review ended",
  async () => {
    const verdict = Promise.withResolvers<void>();
    const reviews = useStandInReviewer(verdict.promise);
    const workspace = await workspaceWithOpenWork();
    await announceSession(await findWorkspace(workspace.id));
    await callAction("workspaces.review", { id: workspace.id });
    await until(() => reviews.length > 0, REVIEW_TEST_TIMEOUT_MS);
    writeFileSync(join(workspace.repo, "moved.txt"), "moved\n");
    git(workspace.repo, "add", "moved.txt");
    git(workspace.repo, "commit", "--quiet", "-m", "move main");
    verdict.resolve();

    await until(() => existsSync(join(workspace.path!, "moved.txt")), REVIEW_TEST_TIMEOUT_MS);
    expect((await findWorkspace(workspace.id)).state).toBe("open");
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "an approved workspace is reviewed again only once its files or its target changed",
  async () => {
    const reviews = useStandInReviewer();
    const workspace = await workspaceWithOpenWork();
    await reviewed(workspace);

    const again = await callAction("workspaces.review", { id: workspace.id });
    expect(again).toMatchObject({ state: "open", review: { state: "done", verdict: "approve" } });
    expect(reviews).toHaveLength(1);

    writeFileSync(join(workspace.path!, "new.txt"), "changed\n");
    await reviewed(workspace);
    git(workspace.repo, "commit", "--quiet", "--allow-empty", "-m", "move main");
    await reviewed(workspace);
    expect(reviews).toHaveLength(3);
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "an ended review answers as `reviewedTree` the tree of the worktree at the call, a file no commit holds included",
  async () => {
    const verdict = Promise.withResolvers<void>();
    useStandInReviewer(verdict.promise);
    const workspace = await workspaceWithOpenWork();
    await callAction("workspaces.review", { id: workspace.id });
    writeFileSync(join(workspace.path!, "new.txt"), "changed after the call\n");
    verdict.resolve();

    const { review } = await reviewEnded(workspace);

    const tree = review?.state === "done" ? review.reviewedTree : undefined;
    expect(git(workspace.path!, "cat-file", "-t", tree!)).toBe("tree");
    expect(git(workspace.path!, "show", `${tree}:new.txt`)).toBe("new");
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
    const reviews = useStandInReviewer();
    const workspace = await workspaceWithOpenWork();

    const started = await callAction("workspaces.review", { id: workspace.id, brief });
    const ended = await reviewEnded(workspace);

    expect(started.review).toStrictEqual({ state: "running", ...kept });
    expect(ended.review).toStrictEqual({ state: "done", verdict: "approve", findings: [], typedFindings: [], earlier: [], failure: null, reviewedTree: expect.any(String), ...kept });
    expect(reviews[0]!.prompt.includes(BRIEF)).toBe("brief" in kept);
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a review whose runner was stopped is resumed with the brief it was started with",
  async () => {
    runners.isolated();
    agents.isolated();
    const gate = join(caseDir, "review-gate");
    // The brief scripts the reviewer's turn: held until the gate, then its verdict.
    const brief = `${BRIEF}\n${fakePiPrompt(streamedText(["judging", "\n"], { pauseMs: 0, heldBy: gate }), callServerTool("factory", "submit_verdict", { findings: [] }))}`;
    const workspace = await workspaceWithOpenWork();
    useFakePiModels(workspace.repo);
    await callAction("workspaces.review", { id: workspace.id, brief });
    await until(() => existsSync(`${gate}.asked`), REVIEW_TEST_TIMEOUT_MS);
    await stopJob(reviewJob, workspace.id);
    expect(await readWorkspaceReviews(workspace.id)).toEqual([]);

    writeFileSync(gate, "");
    await callAction("workspaces.get", { id: workspace.id });
    const ended = await reviewEnded(workspace);

    expect(ended.review).toMatchObject({ state: "done", verdict: "approve", findings: [], brief });
    expect(await readWorkspaceReviews(workspace.id)).toHaveLength(1);
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a review given earlier findings, stopped and resumed, answers what its reviewer said, and an unsettled rejecting one alone asks for changes",
  async () => {
    runners.isolated();
    agents.isolated();
    const rejecting = (severity.enum as Severity[]).find(isRejecting)!;
    const finding = { id: "open-id", file: "new.txt", line: 1, severity: rejecting, claim: "the form fails", failing_scenario: "an empty name", fix: "check the name" };
    const earlier: FindingToSettle[] = [
      { finding, answer: "rejected", reason: "a name is never empty", ruling: null },
      { finding: { ...finding, id: "settled-id" }, answer: "fixed", reason: "checked now", ruling: null },
    ];
    const said = [
      { finding: "open-id", is_settled: false, reason: "it is empty at the start" },
      { finding: "settled-id", is_settled: true, reason: "the check is there" },
    ];
    const gate = join(caseDir, "review-gate");
    const brief = fakePiPrompt(streamedText(["judging", "\n"], { pauseMs: 0, heldBy: gate }), callServerTool("factory", "submit_verdict", { findings: [], earlier: said }));
    const workspace = await workspaceWithOpenWork();
    useFakePiModels(workspace.repo);
    const started = await callAction("workspaces.review", { id: workspace.id, brief, earlier });
    expect(started).not.toHaveProperty("earlierFindings");
    await until(() => existsSync(`${gate}.asked`), REVIEW_TEST_TIMEOUT_MS);
    await stopJob(reviewJob, workspace.id);

    writeFileSync(gate, "");
    await callAction("workspaces.get", { id: workspace.id });
    const ended = await reviewEnded(workspace);

    expect(ended.review).toMatchObject({ state: "done", verdict: "changes", failure: null, earlier: said });
    expect(ended.review?.state === "done" && ended.review.typedFindings).toEqual([finding]);
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a review whose reviewer gives no valid verdict ends done with the reason as failure, and for older readers as a requested change",
  async () => {
    useStandInReviewer(Promise.resolve(), "malformed");
    const workspace = await workspaceWithOpenWork();

    const view = await reviewed(workspace);

    const reason = "the reviewer ended without a valid verdict";
    const findings = [`the review failed: ${reason}; review again`];
    expect(view.review).toStrictEqual({ state: "done", verdict: "changes", findings, typedFindings: [], earlier: [], failure: reason, reviewedTree: expect.any(String) });
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test("the card of a failed review shows its reason, not the finding line that repeats it", () => {
  const review = { state: "done" as const, verdict: "changes" as const, findings: ["the review failed: no verdict; review again"], typedFindings: [], failure: "no verdict", reviewedTree: "tree" };

  const { rows = [] } = workspaceCard(workspace({ review }), "workspace");

  expect(rows.filter(({ label }) => label === "review" || label === "finding")).toMatchObject([{ label: "review", text: "failed: no verdict" }]);
});

test(
  "a failed reviewer run ends done with verdict changes and one finding saying so",
  async () => {
    process.env.FACTORY_FAKE_PI_EXIT = "1";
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
    const verdict = Promise.withResolvers<void>();
    const reviews = useStandInReviewer(verdict.promise);
    const workspace = await workspaceWithOpenWork();
    await callAction("workspaces.review", { id: workspace.id });
    await until(() => reviews.length > 0, REVIEW_TEST_TIMEOUT_MS);
    await updateWorkspace(workspace.id, (record) => ({ ...record, conflict: { files: ["new.txt"], target: record.target } }));

    verdict.resolve();
    await until(async () => (await findWorkspace(workspace.id)).state !== "reviewing", REVIEW_TEST_TIMEOUT_MS);

    expect((await findWorkspace(workspace.id)).state).toBe("conflict");
    await expect(callAction("workspaces.review", { id: workspace.id })).rejects.toThrow();
  },
  REVIEW_TEST_TIMEOUT_MS,
);

test(
  "a review of a workspace released meanwhile keeps it released and leaves no snapshot ref behind",
  async () => {
    const verdict = Promise.withResolvers<void>();
    const reviews = useStandInReviewer(verdict.promise);
    const workspace = await workspaceWithOpenWork();
    await callAction("workspaces.review", { id: workspace.id });
    await until(() => reviews.length > 0, REVIEW_TEST_TIMEOUT_MS);
    expect(git(workspace.path!, "for-each-ref", "refs/factory/workspace-reviews")).not.toBe("");

    await callAction("workspaces.release", { id: workspace.id });
    verdict.resolve();
    await until(async () => !(await lockHeld(reviewJob.files(workspace.id).lock)), REVIEW_TEST_TIMEOUT_MS);

    expect(await findWorkspace(workspace.id)).toMatchObject({ state: "released", path: null });
    expect(git(workspace.path!, "for-each-ref", "refs/factory/workspace-reviews")).toBe("");
  },
  REVIEW_TEST_TIMEOUT_MS,
);
