/**
 * Review per task over real git repos in a temp dir: the wave's tasks rest `reviewing` on branches of their own.
 * - The reviewer is the played thread of `in-process-agents-test-kit.ts`, answering with `$FACTORY_FAKE_VERDICT_<key>`, where
 *   its session, its folder or two at once matter; the other tests ask what is reviewed and handed over, and run on
 *   `standInReviewer`
 * - The task's runner is the stand-in of `runner-test-kit.ts`, which notes the `/factory reviewed` it is handed. With
 *   `runners.isolated()` and `agents.isolated()` it is the real one with a thread coder on the fake Pi engine: approved,
 *   it merges; rejected, it plays the findings' text and rests `reviewing` again
 * - A test that takes the runner's steps itself holds the wave's lock (`lockWave`), or runs beside a stand-in wave runner
 *   (`stand-in-runners-test-kit.ts`): a task that comes to rest pokes its wave, and a runner would go on with the wave
 *   behind the test
 */
import { afterAll, afterEach, describe, expect, spyOn } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { join } from "node:path";
import * as repoMap from "memory-store/repo-map";
import type { EarlierFinding, Finding } from "agent-definitions/contracts";
import { callAction } from "../core.ts";
import { commitSettings, git, noted, prompts, putCommandOnPath, until } from "../base/base-test-kit.ts";
import { contractsSection, dueReviews, handOverVerdicts, reviewFit, type ReviewEachDeps } from "./review-each.ts";
import { treeDiff } from "../base/git.ts";
import { findingText } from "../task/findings.ts";
import { reviewFeedback, type RecordedReview } from "../task/state.ts";
import { taskMarkdown } from "../task/task-shape.ts";
import * as launches from "../task/launch.ts";
import * as reviewers from "../task/reviewer.ts";
import { listTasks, lockTask, readTask, taskLockPath, taskLogPath } from "../task/tasks.ts";
import { unlockFile } from "../base/lock.ts";
import type { ReviewData } from "../answers.ts";
import type { WaveFold } from "./wave-record.ts";
import { installStandInRunners } from "./stand-in-runners-test-kit.ts";
import { lockWave, pokeWave, waveReviewsDir, appendWaveEvent, readWave } from "./wave-store.ts";
import { lookReadingFolders } from "../pool/reading-folders.ts";
import { reviewEachDeps } from "./wave-process.ts";
import { runWave } from "./wave-runner.ts";
import { BRANCH, branchFolder, caseDir, commit, eachWave, REVIEWER, sessionPath, setState, taskId, useWaveFixture, WAVE, waveCommit, waveRepo } from "./wave-test-kit.ts";
import { type TaskStates } from "./wave-tasks.ts";
import { NO_USAGE } from "../base/util.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { readMapUse } from "../agents/map-use.ts";
import { handOverEntry } from "../task/core-test-kit.ts";
import { agentSessionIds, readAgentRecords, sessionThread } from "../agents/agent-runs.ts";
import { fakePiPrompt, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { writeStore } from "../base/store-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { useFakePiModels, useInProcessAgents } from "./in-process-agents-test-kit.ts";

const agents = useInProcessAgents();
const runners = useInProcessRunners();
const test = useWaveFixture();
const { readDiffText } = reviewers;

const standIns: { mockRestore(): void }[] = [];
afterEach(() => {
  for (const standIn of standIns.splice(0)) standIn.mockRestore();
});

type Call = { key: string; prompt: string; diff: string | null; base: string; start: number; end: number };

/**
 * The wave's reviewer without its agent: it notes its calls and waits for `$FACTORY_FAKE_REVIEW_GATE`, rejects the tasks
 * `rejected` with a high finding of `finding` and a medium one, and approves all else.
 */
function standInReviewer(rejected: string[] = [], finding = "x is wrong", earlier: EarlierFinding[] = []): void {
  const note = (kind: string, value: unknown) => appendFileSync(process.env.FACTORY_FAKE_PI_LOG!, `${kind} ${JSON.stringify(value)}\n`);
  const review = async ({ prompt, diff, base, sessionId, agent }: reviewers.ReviewerLaunch): Promise<reviewers.ReviewerRun> => {
    const key = /Review task (\S+)/.exec(prompt)?.[1] ?? "wave";
    note("reviewing", key);
    const gate = process.env.FACTORY_FAKE_REVIEW_GATE;
    await until(() => gate === undefined || existsSync(gate));
    const now = Date.now();
    const call: Call = { key, prompt, diff: JSON.stringify(diff), base, start: now, end: now };
    note("reviewed", call);
    const findings = rejected.includes(key) ? [
      { id: "rejecting", file: "x.txt", line: 1, severity: "high" as const, claim: finding, failing_scenario: "an empty x", fix: "fill x\nthen stop" },
      { id: "kept", file: "x.txt", line: null, severity: "medium" as const, claim: "style", failing_scenario: null, fix: null },
    ] : [];
    return { status: "ok", findings, earlier, uiChecks: [], sessionId, agent, usage: NO_USAGE, wallMs: 0, edited: [] };
  };
  standIns.push(spyOn(reviewers, "runReviewer").mockImplementation(review));
}

/** From now on the runners are the real ones and task `a`'s coder is a thread of the fake Pi engine. */
function runThreadCoder(repo: string): void {
  runners.isolated();
  agents.isolated();
  useFakePiModels(repo);
  writeFileSync(sessionPath("a"), readFileSync(sessionPath("a"), "utf8").replace("test/coder", "fake/echo"));
}

const taskCalls = () => noted<Call>("reviewed").filter((call) => call.key !== "wave");
/** The verdicts handed to stand-in runners, in order. */
const handed = () => prompts().map((prompt) => JSON.parse(prompt.slice("/factory reviewed ".length)) as { round: number; review: ReviewData });
/** The verdicts task `a`'s thread coder took, from its session. */
const taken = () =>
  readFileSync(sessionPath("a"), "utf8").trim().split("\n").map((line) => JSON.parse(line)).filter((entry) => entry.customType === "factory-review").map((entry) => entry.data as RecordedReview);
const taskReviews = async () => (await readWave(WAVE())).fold.taskReviews;
/** Runs the first due review to its end, as the runner's background job does; whether it recorded a verdict. */
const reviewNext = async (fold: WaveFold, states: TaskStates, deps: ReviewEachDeps): Promise<boolean> => {
  const [review] = await dueReviews(fold, states, deps);
  return review !== undefined && (await review.run());
};
/** The review's real deps with the running test's environment and no log. */
const quietDeps = (): ReviewEachDeps => ({ ...reviewEachDeps, env: process.env, log: () => {} });
/** `reviewNext` on the wave as it is now, its task a resting `reviewing`. */
const reviewTaskA = async (): Promise<boolean> =>
  reviewNext((await readWave(WAVE())).fold, new Map([["a", "reviewing"]]), quietDeps());

/** Rebases task `a` onto a central branch holding `lib.ts` and its user `user.ts`, and has the task change the export. */
async function changeUsedExport(repo: string): Promise<void> {
  waveCommit(repo, "lib.ts", "export const size = 1;\n", "feat: lib");
  waveCommit(repo, "user.ts", 'import { size } from "./lib.ts";\nconsole.log(size);\n', "feat: user");
  const worktree = branchFolder((await listTasks())[0]!);
  git(worktree, "rebase", "--quiet", BRANCH);
  commit(worktree, "lib.ts", "export const size = 2;\n", "feat: another size");
}

/** The final review of `fold` over the wave's central branch as it is now, no earlier one approved. */
async function reviewWholeWave(repo: string, fold: WaveFold, round = 1) {
  const commit = git(repo, "rev-parse", BRANCH);
  const diff = await treeDiff(reviewEachDeps.exec, repo, fold.base, git(repo, "rev-parse", `${BRANCH}^{tree}`));
  return reviewFit(fold, { commit, round, diff, contracts: await contractsSection(fold), since: null }, quietDeps());
}

/** Lets the coder of task `key` end a turn with `text`. */
const coderSays = (key: string, text: string): void =>
  appendFileSync(sessionPath(key), `${JSON.stringify({ type: "message", timestamp: new Date().toISOString(), message: { role: "assistant", content: [{ type: "text", text }], stopReason: "stop" } })}\n`);

const coderHandsOver = (key: string, done: string): void => appendFileSync(sessionPath(key), `${JSON.stringify(handOverEntry({ done }, new Date().toISOString()))}\n`);

describe("review per task", () => {
  test("approve: the verdict goes to the task, which merges; the reviewer gets the diff only through read_diff", async () => {
    standInReviewer();
    runThreadCoder(await eachWave(["a"]));
    expect(await runWave(WAVE())).toBe(0);
    expect(taken().map((review) => review.approved)).toEqual([true]);
    const [call] = taskCalls();
    expect(readDiffText(call!.diff!)).toContain("+a one");
    expect(call!.prompt).not.toContain("a one");
    // The task's base is in the reviewer's environment.
    expect((await taskReviews()).map((review) => [review.key, review.round, review.verdict, review.base])).toEqual([["a", 1, "approved", call!.base]]);
    // Every task done: the wave then reviews and merges as before.
    expect((await readWave(WAVE())).fold.stage).toBe("merged");
  }, 30_000);

  test("the reviewer of a single task records its delivered views under that task's reviewer session, not the wave's", async () => {
    standInReviewer();
    await eachWave(["a"]);
    expect(await reviewTaskA()).toBe(true);
    const deliveries = (await readMapUse(null)).filter((use) => use.kind === "delivered" && use.run === WAVE());
    expect(deliveries.length).toBeGreaterThan(0);
    expect(deliveries).toEqual(deliveries.map(() => expect.objectContaining({ role: "reviewer", session: taskId(1) })));
  });

  test("a review's first message names the users of a changed export, recorded as a delivery of level usage", async () => {
    standInReviewer();
    await changeUsedExport(await eachWave(["a"]));
    expect(await reviewTaskA()).toBe(true);
    const { prompt } = taskCalls()[0]!;
    expect(prompt).toContain("## Users and tests of changed exports");
    expect(prompt).toContain("size:1\n  production: user.ts");
    const usages = (await readMapUse(null)).filter((use) => use.kind === "delivered" && use.level === "usage");
    expect(usages).toEqual([expect.objectContaining({ role: "reviewer", session: taskId(1), run: WAVE(), target: "file", path: "lib.ts", state: null })]);
  });

  test("a review whose usages cannot be computed runs and its first message names the error", async () => {
    standInReviewer();
    await changeUsedExport(await eachWave(["a"]));
    standIns.push(spyOn(repoMap, "readFileUsages").mockRejectedValue(new Error("USAGES-UNREADABLE")));
    expect(await reviewTaskA()).toBe(true);
    expect(taskCalls()[0]!.prompt).toContain("USAGES-UNREADABLE");
    expect((await taskReviews()).map((review) => review.verdict)).toEqual(["approved"]);
  });

  test("a task's review keeps the tree it judged by its ref", async () => {
    standInReviewer();
    const repo = await eachWave(["a"]);
    expect(await reviewTaskA()).toBe(true);
    const [review] = await taskReviews();
    expect(git(repo, "rev-parse", `refs/factory/reviewed/${review!.tree}`)).toBe(review!.tree);
  });

  test("a look that read the wave before a review ended does not review that round again", async () => {
    standInReviewer();
    await eachWave(["a"]);
    const deps = quietDeps();
    const states: TaskStates = new Map([["a", "reviewing"]]);
    const { fold } = await readWave(WAVE());
    expect(await reviewNext(fold, states, deps)).toBe(true);
    expect(await reviewNext(fold, states, deps)).toBe(true);
    expect(taskCalls()).toHaveLength(1);
  });

  test("a task's round handed to review leaves one review_wait span of its coder, ending when its reviewer starts", async () => {
    standInReviewer();
    await eachWave(["a"]);
    expect(await reviewTaskA()).toBe(true);
    const [call] = taskCalls();
    const { spans } = await readRunFacts({ wave: WAVE() });
    const waits = spans.filter((span) => span.kind === "review_wait");
    expect(waits.map((span) => [span.agent, span.startedAt])).toEqual([[`coder:${taskId(1)}`, "2026-01-01T00:00:00.000Z"]]);
    expect(Date.parse(waits[0]!.endedAt)).toBeLessThanOrEqual(call!.start);
  });

  test("a wave declared with an own reviewer tier and model launches its reviewer on them, whatever the repository's settings say later", async () => {
    standInReviewer();
    const repo = await waveRepo(undefined, "reviewing", { roles: { reviewer: "huge" }, models: { huge: "test/wave-reviewer" } });
    git(repo, "branch", "task-a", BRANCH);
    commitSettings(repo, { roles: { reviewer: "small" } });
    expect(await reviewTaskA()).toBe(true);
    expect((await taskReviews()).map((review) => review.agent)).toEqual([{ tier: "huge", model: "test/wave-reviewer", thinking: null }]);
  });

  test("after a failed review and a retry without a change the next reviewer reads the task's whole change and is told of no earlier round", async () => {
    await eachWave(["a"]);
    process.env.FACTORY_FAKE_REVIEW_WRITE = "junk.txt";
    expect(await reviewTaskA()).toBe(true);
    delete process.env.FACTORY_FAKE_REVIEW_WRITE;
    setState("a", "reviewing", 2);
    expect(await reviewTaskA()).toBe(true);
    expect((await taskReviews()).map((review) => review.verdict)).toEqual(["failed", "approved"]);
    const retried = taskCalls().at(-1)!;
    expect(readDiffText(retried.diff!)).toContain("+a one");
    expect(retried.prompt).toContain("its whole change against its base");
    expect(retried.prompt).not.toContain("round 1");
  });

  test("the supervisor's messages to the task and the test files its gate passed are in its review prompt", async () => {
    standInReviewer();
    await eachWave(["a"]);
    appendFileSync(sessionPath("a"), `${JSON.stringify({ type: "message", message: { role: "user", content: "add a.txt" } })}\n${JSON.stringify({ type: "message", message: { role: "user", content: "also name it loudly" } })}\n`);
    const gate = { round: 1, phase: "gates", argv: ["bun", "scripts/changed-tests.ts"], exitCode: 0, killed: false, durationMs: 4000, outputTail: "ok src/a.test.ts 3.9s" };
    appendFileSync(sessionPath("a"), `${JSON.stringify({ type: "custom", customType: "factory-gate", data: gate })}\n`);
    expect(await reviewTaskA()).toBe(true);
    expect(taskCalls()[0]!.prompt).toContain("also name it loudly");
    expect(taskCalls()[0]!.prompt).toContain("ok src/a.test.ts");
    expect(taskCalls()[0]!.prompt).not.toContain("### Message 2");
  });

  test("a task's review gets its coder's last hand-over, not a later message", async () => {
    standInReviewer();
    await eachWave(["a"]);
    coderHandsOver("a", "opening took 900 ms, now 200 ms, 40 lines added");
    coderSays("a", "thanks, all done");
    expect(await reviewTaskA()).toBe(true);
    const { prompt } = taskCalls()[0]!;
    expect(prompt).toContain("## The coder's handoff");
    expect(prompt).toContain("opening took 900 ms, now 200 ms, 40 lines added");
    expect(prompt).not.toContain("thanks, all done");
  });

  test("each review records how much of the change its diff held", async () => {
    const repo = await eachWave(["a"]);
    const worktree = branchFolder((await listTasks())[0]!);
    const reviewRound = async (round: number, rejected: string[] = []) => {
      standInReviewer(rejected);
      setState("a", "reviewing", round);
      expect(await reviewTaskA()).toBe(true);
    };
    await reviewRound(1, ["a"]);
    commit(worktree, "fix.txt", "fixed\n", "fix: the finding");
    await reviewRound(2);
    commit(worktree, "more.txt", "more\n", "feat: more");
    await reviewRound(3);
    await reviewRound(4);
    waveCommit(repo, "other.txt", "other\n", "feat: another task");
    git(worktree, "merge", "--quiet", "--no-edit", BRANCH);
    commit(worktree, "last.txt", "last\n", "feat: last");
    await reviewRound(5);
    expect((await taskReviews()).map((review) => review.scope)).toEqual(["whole", "since_rejection", "since_approval", "unchanged", "whole"]);
  });

  test("a high finding goes to the task's next round; its second review reads only what changed since, and its approval merges the task", async () => {
    installStandInRunners(["wave"]);
    runThreadCoder(await eachWave(["a"]));
    // The coder's next turn plays the finding it is handed: the fix.
    standInReviewer(["a"], fakePiPrompt(writeFileToolCall("fix.txt", "fixed\n")));
    const { id, repo, branch } = (await listTasks())[0]!;
    const deps = quietDeps();
    const handOver = async () => handOverVerdicts((await readWave(WAVE())).fold, new Map([["a", "reviewing"]]), deps);
    expect(await reviewTaskA()).toBe(true);
    expect(await handOver()).toBe(true);
    const isFixCommitted = () => git(repo, "ls-tree", "--name-only", branch).split("\n").includes("fix.txt");
    const restsAfterFix = async () => isFixCommitted() && lockTask(id).then(() => unlockFile(taskLockPath(id)).then(() => true), () => false);
    await until(restsAfterFix, 60_000);
    standInReviewer();
    expect(await reviewTaskA()).toBe(true);
    expect(await handOver()).toBe(true);
    await until(() => lastState("a") === "done", 60_000);
    const [first, second] = taken();
    expect([first!.round, first!.findings.map((finding) => finding.severity), second!.approved]).toEqual([1, ["high", "medium"], true]);
    const two = readDiffText(taskCalls()[1]!.diff!);
    expect([two.includes("fix.txt"), two.includes("+a one")]).toEqual([true, false]);
    expect(first!.findings).toEqual((await taskReviews())[0]!.findings);
    // The second review is told the earlier findings; both rounds are of one reviewer session, named by the task.
    expect(taskCalls()[1]!.prompt).toContain("[high] x.txt:1");
    expect((await taskReviews()).map((review) => [review.round, review.verdict, review.sessionId])).toEqual([
      [1, "rejected", id],
      [2, "approved", id],
    ]);
  }, 120_000);

  test("a task's next review settles the rejecting finding by its id: left open it rejects again and the coder reads why, settled it approves", async () => {
    await eachWave(["a"]);
    process.env.FACTORY_FAKE_VERDICT_a = "reject keep approve";
    const lastReview = async () => (await taskReviews()).at(-1)!;
    expect(await reviewTaskA()).toBe(true);
    const [rejecting] = (await lastReview()).findings;
    const answer = { finding: rejecting!.id, answer: "fixed" as const, reason: "x is read again" };
    appendFileSync(sessionPath("a"), `${JSON.stringify(handOverEntry({ findings: [answer] }, new Date().toISOString()))}\n`);

    setState("a", "reviewing", 2);
    expect(await reviewTaskA()).toBe(true);
    const { prompt } = taskCalls().at(-1)!;
    expect(prompt).toContain("fixed: x is read again");
    expect(prompt.split(rejecting!.claim)).toHaveLength(2);
    const keptOpen = await lastReview();
    expect(keptOpen).toMatchObject({ verdict: "rejected", findings: [rejecting], answers: [answer], earlier: [{ finding: rejecting!.id, is_settled: false }] });
    await handOverVerdicts((await readWave(WAVE())).fold, new Map([["a", "reviewing"]]), quietDeps());
    const { round, findings, earlier } = handed().at(-1)!.review;
    expect(reviewFeedback(round, findings as Finding[], earlier)).toContain(`Still open: ${keptOpen.earlier![0]!.reason}`);

    setState("a", "reviewing", 3);
    expect(await reviewTaskA()).toBe(true);
    expect(await lastReview()).toMatchObject({ verdict: "approved", findings: [], earlier: [{ finding: rejecting!.id, is_settled: true }] });
  });

  test("every review is a fresh thread and gets the contracts in full, a task's second one too", async () => {
    // Rejected: a's second round is reviewed again, not approved over unreviewed.
    standInReviewer(["a"]);
    await eachWave(["a", "b"]);
    const store = "team/plan";
    writeStore(join(caseDir, "stores"), store, { memories: {}, docs: { "run/contract/core.md": "CORE-RULES" } });
    process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
    const deps = { ...quietDeps(), delivered: new Map() };
    const withContracts = async (): Promise<WaveFold> => ({ ...(await readWave(WAVE())).fold, plan: store, contracts: ["core"] });
    expect(await reviewNext(await withContracts(), new Map([["a", "reviewing"]]), deps)).toBe(true);
    expect(await reviewNext(await withContracts(), new Map([["b", "reviewing"]]), deps)).toBe(true);
    setState("a", "reviewing", 2);
    expect(await reviewNext(await withContracts(), new Map([["a", "reviewing"]]), deps)).toBe(true);
    const sections = taskCalls().map((call) => [call.key, call.prompt.includes("CORE-RULES"), call.prompt.includes("Unchanged since your last review")]);
    expect(sections).toEqual([
      ["a", true, false],
      ["b", true, false],
      ["a", true, false],
    ]);
  });

  test("a task round judges the commit on the task's branch, not uncommitted files in its folder", async () => {
    standInReviewer();
    const repo = await eachWave(["a"]);
    const record = (await listTasks())[0]!;
    const { branch } = record;
    writeFileSync(join(branchFolder(record), "loose.txt"), "loose\n");
    const { fold } = await readWave(WAVE());
    expect(await reviewNext(fold, new Map([["a", "reviewing"]]), quietDeps())).toBe(true);
    const [review] = await taskReviews();
    expect(review!.tree).toBe(git(repo, "rev-parse", `${branch}^{tree}`));
    const diff = readDiffText(taskCalls()[0]!.diff!);
    expect([diff.includes("a.txt"), diff.includes("loose.txt")]).toEqual([true, false]);
  });

  test("a reviewer that changes its folder: put back, the task's own work untouched, its verdict void, the log names the file", async () => {
    await eachWave(["a"]);
    const { repo, branch } = (await listTasks())[0]!;
    // Relative: the reviewer's cwd is its reading folder.
    process.env.FACTORY_FAKE_REVIEW_WRITE = "edit.txt";
    const logged: string[] = [];
    const { fold } = await readWave(WAVE());
    expect(await reviewNext(fold, new Map([["a", "reviewing"]]), { ...reviewEachDeps, env: process.env, log: (text) => logged.push(text) })).toBe(true);
    expect([git(repo, "ls-tree", "--name-only", branch).includes("edit.txt"), git(repo, "show", `${branch}:a.txt`)]).toEqual([false, "a one"]);
    const [reviewSlot] = (await lookReadingFolders()).slots;
    expect(existsSync(join(reviewSlot!.slot.dir, "edit.txt"))).toBe(false);
    expect((await taskReviews()).map((review) => review.verdict)).toEqual(["failed"]);
    expect(logged.some((line) => line.includes("edit.txt") && !line.includes(caseDir))).toBe(true);
  });

  test("two tasks done at once are reviewed at the same time, each in its own session named by its task id", async () => {
    await eachWave(["a", "b"]);
    // Each review holds until the gate opens: both under way at once proves the second started before the first ended.
    const gate = join(caseDir, "review-gate");
    process.env.FACTORY_FAKE_REVIEW_GATE = gate;
    const running = runWave(WAVE());
    await until(() => ["a", "b"].every((key) => noted<string>("reviewing").includes(key)), 20_000);
    expect(taskCalls()).toEqual([]);
    writeFileSync(gate, "");
    expect(await running).toBe(0);
    const sessions = (await taskReviews()).map((review) => [review.key, review.sessionId]).toSorted();
    expect(sessions).toEqual([["a", taskId(1)], ["b", taskId(2)]]);
    const reviewer = agentSessionIds(await readAgentRecords({ kind: "wave", id: WAVE() }), `reviewer:${WAVE()}`);
    expect(reviewer.toSorted()).toEqual([taskId(1), taskId(2)]);
    const threads = await Promise.all([taskId(1), taskId(2)].map((id) => sessionThread({ dir: waveReviewsDir(WAVE()), id })));
    expect(new Set(threads.filter((thread) => thread !== null)).size).toBe(2);
  }, 40_000);

  test("a restart mid-review reviews that round again on the resumed session; a recorded verdict not yet applied is only handed over", async () => {
    await eachWave(["a", "b"]);
    // A runner died during a's review: its session (named by a's task id) holds the read diff, no event says so.
    const dir = waveReviewsDir(WAVE());
    mkdirSync(dir, { recursive: true });
    const lines = [
      { type: "session", version: 3, id: taskId(1), cwd: dir },
      { type: "message", id: "u1", parentId: null, message: { role: "user", content: [{ type: "text", text: "Review task a" }] } },
      { type: "message", id: "a1", parentId: "u1", message: { role: "assistant", content: [{ type: "toolCall", id: "c1", name: "read_diff", arguments: {} }] } },
      { type: "message", id: "r1", parentId: "a1", message: { role: "toolResult", toolCallId: "c1", toolName: "read_diff", content: [{ type: "text", text: "EARLIER-DIFF" }] } },
    ];
    writeFileSync(join(dir, `2026-01-01T00-00-00-000Z_${taskId(1)}.jsonl`), lines.map((line) => JSON.stringify(line)).join("\n") + "\n");
    // b's verdict was recorded, its hand-over never happened.
    const b = (await readWave(WAVE())).events.find((event) => event.kind === "task" && event.key === "b") as { taskId: string };
    await appendWaveEvent(WAVE(), { kind: "task_review", key: "b", taskId: b.taskId, round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: WAVE(), agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 1 });
    expect(await runWave(WAVE())).toBe(0);
    expect(taskCalls().map((call) => call.key)).toEqual(["a"]);
    expect(handed()).toHaveLength(2);
    expect((await taskReviews()).find((review) => review.key === "a")?.sessionId).toBe(taskId(1));
  }, 30_000);
});

/** factory.yaml with `review_preview` on `userVisible`: `start` runs `startTail` after logging, both log `FACTORY_TASK_ID` to `previewLog()`. */
function previewConfig(userVisible: string, startTail: string): string {
  const start = `echo "start $FACTORY_TASK_ID" >> ${previewLog()}; ${startTail}`;
  const stop = `echo "stop $FACTORY_TASK_ID" >> ${previewLog()}`;
  return `gates:\n  - ["true"]\nreview_preview:\n  start: ["sh", "-c", ${JSON.stringify(start)}]\n  stop: ["sh", "-c", ${JSON.stringify(stop)}]\n  user_visible: ["${userVisible}"]\n`;
}
const previewLog = () => join(caseDir, "preview.log");
const previewLines = () => (existsSync(previewLog()) ? readFileSync(previewLog(), "utf8").trim().split("\n") : []);

/** A fake `agent-browser` (a CLI the factory does not own) first on PATH: the review's browser closes without it. */
function fakeAgentBrowser(): void {
  putCommandOnPath("agent-browser", "#!/bin/sh\nexit 0\n");
}

describe("the UI check is the final review's", () => {
  const server = Bun.serve({ port: 0, fetch: () => new Response("preview") });
  afterAll(() => server.stop(true));

  test("a task review of a user-visible change starts no preview and records no UI checks", async () => {
    standInReviewer();
    const repo = await eachWave(["a"]);
    fakeAgentBrowser();
    const record = (await listTasks())[0]!;
    const work = branchFolder(record);
    commit(work, "factory.yaml", previewConfig("a.txt", `echo ${server.url.href}`), "chore: declare the preview");
    git(repo, "worktree", "remove", work);
    const { fold } = await readWave(WAVE());
    expect(await reviewNext(fold, new Map([["a", "reviewing"]]), quietDeps())).toBe(true);
    expect([previewLines(), (await taskReviews()).map((review) => review.uiChecks)]).toEqual([[], [undefined]]);
  });

  /**
   * The final review of a wave whose tasks a and b are done (b.txt user-visible), each with a `ui` test and a's
   * earlier verdict with a medium finding; `startTail` ends the preview's start.
   */
  async function finalReview(startTail: string, isACancelled = false) {
    standInReviewer();
    const repo = await waveRepo(previewConfig("b.txt", startTail));
    if (isACancelled) setState("a", "cancelled");
    fakeAgentBrowser();
    const a = await readTask(taskId(1));
    const nit = { file: "a.txt", line: 1, severity: "medium" as const, text: "EARLIER-NIT" };
    await appendWaveEvent(WAVE(), { kind: "task_review", key: "a", taskId: a.id, round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: a.id, agent: REVIEWER, verdict: "approved", status: "ok", findings: [nit], usage: NO_USAGE, wallMs: 1 });
    const { fold } = await readWave(WAVE());
    const withUiTests = { ...fold, tasks: fold.tasks.map((task) => ({ ...task, tests: [{ kind: "ui" as const, file: `src/${task.key}.tsx`, proves: `${task.key} shows` }] })) } as WaveFold;
    const run = await reviewWholeWave(repo, withUiTests);
    const prompt = noted<Call>("reviewed").find((call) => call.key === "wave")?.prompt ?? "";
    return { run, prompt };
  }
  const uiTestNames = ["task a, src/a.tsx: a shows", "task b, src/b.tsx: b shows"];

  test("the final review of a user-visible wave runs with the preview of the wave's central branch and is given every task's ui test; its prompt holds the earlier verdicts as text", async () => {
    const { run, prompt } = await finalReview(`echo ${server.url.href}`);
    expect(previewLines()).toEqual([`start ${WAVE()}`, `stop ${WAVE()}`]);
    expect([prompt.includes(server.url.href), ...uiTestNames.map((name) => prompt.includes(name))]).toEqual([true, true, true]);
    expect([prompt.includes("Task a, round 1: approved"), prompt.includes("EARLIER-NIT"), prompt.includes("above")]).toEqual([true, true, false]);
    expect(run?.uiChecks?.map((check) => check.result)).toEqual(["not_checked"]);
  });

  test("the final review is not asked for a started task that was cancelled, nor for its ui test", async () => {
    const { prompt } = await finalReview(`echo ${server.url.href}`, true);
    expect([prompt.includes("### a:"), prompt.includes(uiTestNames[0]!)]).toEqual([false, false]);
    expect([prompt.includes("### b:"), prompt.includes(uiTestNames[1]!)]).toEqual([true, true]);
  });

  test("a final review whose preview did not come up records each ui test of the wave as not checked", async () => {
    const { run } = await finalReview("echo port taken; exit 3");
    expect(run?.uiChecks?.map((check) => [check.check, check.result])).toEqual(uiTestNames.map((name) => [name, "not_checked"]));
    expect(run?.uiChecks?.every((check) => check.detail?.includes("port taken"))).toBe(true);
  });
});

describe("the final review after an approved one", () => {
  const cases: [string, string, string[]][] = [
    ["a user-visible fix: the preview runs", "fix.txt", ["start", "stop"]],
    ["only the approved change user-visible: no preview", "b.txt", []],
  ];
  for (const [name, userVisible, previewSteps] of cases) {
    test(`${name}; covered tasks appear by title, the one done since in full`, async () => {
      standInReviewer();
      const repo = await waveRepo(previewConfig(userVisible, "exit 3"));
      fakeAgentBrowser();
      const { exec } = reviewEachDeps;
      const approved = git(repo, "rev-parse", BRANCH);
      await appendWaveEvent(WAVE(), { kind: "review", round: 1, commit: approved, contracts: null, sessionId: WAVE(), agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 1 });
      waveCommit(repo, "fix.txt", "fix\n", "fix: a");
      const tree = git(repo, "rev-parse", `${BRANCH}^{tree}`);
      const { fold } = await readWave(WAVE());
      const [approval] = fold.reviews;
      // Task b passed only after the approval.
      const passedLater = { key: "b", taskId: taskId(2), round: 2, tree, base: approved, at: new Date(Date.parse(approval!.at) + 1).toISOString() };
      const later: WaveFold = { ...fold, taskPasses: [passedLater], tasks: fold.tasks.map(({ review: _review, ...task }) => task) };
      const since = { approval: { ...approval!, commit: approved }, diff: await treeDiff(exec, repo, approved, tree) };
      const input = { commit: git(repo, "rev-parse", BRANCH), round: 2, diff: await treeDiff(exec, repo, fold.base, tree), contracts: await contractsSection(later), since };
      await reviewFit(later, input, quietDeps());

      const { prompt, diff } = noted<Call>("reviewed").at(-1)!;
      expect([prompt.includes(approved), prompt.includes("do a"), prompt.includes("do b")]).toEqual([true, false, true]);
      expect(JSON.parse(diff!).paths).toEqual(["fix.txt"]);
      expect(previewLines().map((line) => line.split(" ")[0])).toEqual(previewSteps);
    });
  }
});

test("the final review gets the handoff of a task without a review of its own, not of a reviewed one", async () => {
  standInReviewer();
  const repo = await waveRepo();
  coderHandsOver("a", "figures of a");
  coderHandsOver("b", "figures of b");
  const { fold } = await readWave(WAVE());
  const mixed: WaveFold = { ...fold, tasks: fold.tasks.map(({ review: _review, ...task }) => (task.key === "a" ? { ...task, review: true as const } : task)) };
  await reviewWholeWave(repo, mixed);
  const { prompt } = noted<Call>("reviewed").at(-1)!;
  expect([prompt.includes("figures of a"), prompt.includes("figures of b")]).toEqual([false, true]);
});

test("the final review is told of a finding its task's last review only kept open, and that a ruling approved it", async () => {
  const repo = await waveRepo();
  standInReviewer();
  const nit = { id: "nit", file: "a.txt", line: 1, severity: "medium" as const, claim: "KEPT-NIT", failing_scenario: null, fix: null };
  const bug = { ...nit, id: "bug", severity: "high" as const, claim: "WAIVED-BUG" };
  const earlier = [{ finding: "nit", is_settled: false, reason: "unchanged" }];
  await appendWaveEvent(WAVE(), { kind: "task_review", key: "a", taskId: taskId(1), round: 2, tree: "t", base: "b", change: "c", contracts: null, sessionId: taskId(1), agent: REVIEWER, verdict: "rejected", status: "ok", findings: [bug, nit], earlier, usage: NO_USAGE, wallMs: 1 });
  await appendWaveEvent(WAVE(), { kind: "finding_ruling", key: "a", round: 2, rulings: [{ finding: "bug", must_fix: false, reason: "wrong" }] });
  const { fold } = await readWave(WAVE());
  await reviewWholeWave(repo, fold);
  const { prompt } = noted<Call>("reviewed").at(-1)!;
  expect([prompt.includes("Task a, round 2: rejected, approved by the orchestrator's ruling"), prompt.includes("KEPT-NIT")]).toEqual([true, true]);
});

test("the final review is told the last verdict on a task and of no review that failed", async () => {
  const repo = await waveRepo();
  const taskReview = { kind: "task_review" as const, key: "a", taskId: taskId(1), tree: "t", base: "b", change: "c", contracts: null, sessionId: taskId(1), agent: REVIEWER, usage: NO_USAGE, wallMs: 1, findings: [] };
  await appendWaveEvent(WAVE(), { ...taskReview, round: 1, verdict: "rejected", status: "ok" });
  await appendWaveEvent(WAVE(), { ...taskReview, round: 2, verdict: "failed", status: "failed" });
  const reviewedCommit = git(repo, "rev-parse", BRANCH);
  await appendWaveEvent(WAVE(), { kind: "review", round: 1, commit: reviewedCommit, sessionId: WAVE(), agent: REVIEWER, verdict: "failed", status: "failed", findings: [], usage: NO_USAGE, wallMs: 1 });
  const { fold } = await readWave(WAVE());
  await reviewWholeWave(repo, fold, 2);
  const { prompt } = noted<Call>("reviewed").find((call) => call.key === "wave")!;
  expect([prompt.includes("Task a, round 1: rejected"), prompt.includes(": failed")]).toEqual([true, false]);
});

test("the fix task of a rejected final review holds its rejecting findings whole, with the ids the wave's record holds", async () => {
  await waveRepo();
  standInReviewer(["wave"], "x is wrong", [{ finding: "rejecting", is_settled: false, reason: "x is still empty" }]);
  installStandInRunners(["task"]);
  // The reviewer keeps a finding open only after a round that found it.
  const found = { id: "rejecting", file: "x.txt", line: 1, severity: "high" as const, claim: "x is wrong", failing_scenario: null, fix: null };
  await appendWaveEvent(WAVE(), { kind: "review", round: 1, contracts: null, sessionId: WAVE(), agent: REVIEWER, verdict: "rejected", status: "ok", findings: [found], usage: NO_USAGE, wallMs: 1 });
  const running = runWave(WAVE());
  const fixTask = async () => (await readWave(WAVE())).fold.tasks.find((task) => task.key === "fix-1");
  await until(async () => (await fixTask()) !== undefined);
  await callAction("waves.cancel", { id: WAVE() });
  // The runner is this process, which the cancel cannot stop: the poke lets it see the end at once.
  await pokeWave(WAVE());
  await running;
  const { fold } = await readWave(WAVE());
  const [rejecting, kept] = fold.reviews.at(-1)!.findings;
  const request = taskMarkdown((await fixTask())!);
  expect([request.includes(findingText(rejecting!)), request.includes("Still open: x is still empty"), request.includes(kept!.id)]).toEqual([true, true, false]);
}, 30_000);

describe("the final review's report", () => {
  test("the wave's review event keeps it", async () => {
    await waveRepo();
    process.env.FACTORY_FAKE_REPORT_wave = "## Fixed\n- x";
    expect(await runWave(WAVE())).toBe(0);
    const { fold } = await readWave(WAVE());
    expect(fold.reviews.map((review) => [review.verdict, review.report])).toEqual([["approved", "## Fixed\n- x"]]);
  });

  const cases = [
    { played: "reject", given: "STILL OPEN", verdict: "rejected", carried: "STILL OPEN" },
    { played: "reject", given: undefined, verdict: "rejected", carried: undefined },
    { played: "approve", given: undefined, verdict: "approved", carried: undefined },
    { played: "approve", given: " ", verdict: "approved", carried: undefined },
  ];
  for (const { played, given, verdict, carried } of cases) {
    test(`verdict ${played} with report ${JSON.stringify(given)} is ${verdict}`, async () => {
      const repo = await waveRepo();
      process.env.FACTORY_FAKE_VERDICT_wave = played;
      if (given !== undefined) process.env.FACTORY_FAKE_REPORT_wave = given;
      const { fold } = await readWave(WAVE());
      const run = await reviewWholeWave(repo, fold);
      expect([run?.verdict, run?.report]).toEqual([verdict, carried]);
    });
  }
});

describe("read_diff", () => {
  test("paths keep only those files or directories, the list of every changed path first", () => {
    const patch = "diff --git a/src/x.ts b/src/x.ts\n+x\ndiff --git a/y.ts b/y.ts\n+y\n";
    const json = JSON.stringify({ paths: ["src/x.ts", "y.ts"], patch });
    expect(readDiffText(json)).toContain("+x\ndiff --git a/y.ts");
    const only = readDiffText(json, ["src/"]);
    expect(only).toContain("+x");
    expect(only).not.toContain("+y");
    expect(readDiffText(json, ["z.ts"])).toContain("None of z.ts changed");
  });

  test("a long diff comes in parts below Pi's cut that together hold every line", () => {
    const section = (path: string, lines: number, width = 40) =>
      `diff --git a/${path} b/${path}\n@@ -0,0 +1,${lines} @@\n${Array.from({ length: lines }, (_, line) => `+${path}:${line} ${"ä".repeat(width)}\n`).join("")}`;
    const paths = [...Array.from({ length: 300 }, (_, file) => `src/a/rather/long/folder/name/file-${file}.ts`), "big.ts", "minified.js"];
    const patch = [...paths.slice(0, 300).map((path) => section(path, 3)), section("big.ts", 900), section("minified.js", 2, 30_000)].join("");
    const json = JSON.stringify({ paths, patch });
    const count = Number(/Part 1 of (\d+)/.exec(readDiffText(json))![1]);
    const parts = Array.from({ length: count }, (_, index) => readDiffText(json, undefined, index + 1));
    expect(parts.filter((part) => Buffer.byteLength(part) > 18_000)).toEqual([]);
    const all = parts.join("\n");
    const missing = patch.split("\n").filter((line) => line.length < 1_000 && !all.includes(line));
    expect(missing).toEqual([]);
    expect(all.split("ä").length).toBe(patch.split("ä").length);
    expect(() => readDiffText(json, undefined, count + 1)).toThrow(`part ${count + 1} does not exist, this diff has ${count} parts`);
  });

  test("part 1 stays below its limit when many changed paths have no section in the patch", () => {
    const renamed = Array.from({ length: 50 }, (_, file) => `old/file-${file}.ts`);
    const small = Array.from({ length: 60 }, (_, file) => `new/file-${file}.ts`);
    const patch = small.map((path) => `diff --git a/${path} b/${path}\n@@ -0,0 +1,20 @@\n${"+a line of a small file\n".repeat(20)}`).join("");
    expect(Buffer.byteLength(readDiffText(JSON.stringify({ paths: [...renamed, ...small], patch })))).toBeLessThanOrEqual(18_000);
  });

  test("a verdict whose hand-overs all fail blocks the wave (infra) once; waves.retry hands the recorded verdict over again", async () => {
    await eachWave(["a"]);
    const taskId = (await listTasks())[0]!.id;
    await appendWaveEvent(WAVE(), { kind: "task_review", key: "a", taskId, round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: "s", agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 0 });
    // The task's runner starts and ends, the task still `reviewing`.
    appendFileSync(taskLogPath(taskId), `the runner in ${caseDir} ended\n`);
    const brokenHandOver = spyOn(launches, "messageTask");
    standIns.push(brokenHandOver);
    // A runner that has not released the task's lock: `busy` is no try used up, however often it comes.
    await lockTask(taskId);
    const { fold } = await readWave(WAVE());
    const deps = quietDeps();
    for (let look = 0; look < 5; look++) expect(await handOverVerdicts(fold, new Map([["a", "reviewing"]]), deps)).toBe(true);
    await unlockFile(taskLockPath(taskId));
    brokenHandOver.mockResolvedValue();
    await runWave(WAVE());
    const blocked = (await readWave(WAVE())).fold;
    expect([blocked.stage, blocked.reason]).toEqual(["blocked", "infra"]);
    expect(blocked.detail).toContain("task a");
    expect(blocked.detail).toContain("ended");
    expect(blocked.detail).not.toContain(caseDir);
    expect(noted("reviewing")).toEqual([]);
    // The runner starts anew, as a process that handed nothing over yet, with a working task: the verdict is handed over, not reviewed again.
    brokenHandOver.mockRestore();
    reviewEachDeps.delivered.clear();
    await callAction("waves.retry", { id: WAVE() });
    await runners.ended();
    expect((await readWave(WAVE())).fold.stage).toBe("merged");
    expect(handed().map((command) => command.review.approved)).toEqual([true]);
    expect(taskCalls()).toEqual([]);
  }, 40_000);
});

describe("tasks without a review of their own", () => {
  test("they merge with no reviewer; the wave's final review gets their text and judges them in full", async () => {
    standInReviewer();
    waveCommit(await eachWave(["a", "b"]), "b.txt", "b\n", "feat: add b");
    await appendWaveEvent(WAVE(), { kind: "update", key: "a", review: false });
    expect(await runWave(WAVE())).toBe(0);
    const { fold } = await readWave(WAVE());
    expect([fold.stage, fold.taskReviews.map((review) => review.key), fold.taskPasses.map((pass) => pass.key)]).toEqual(["merged", ["b"], ["a"]]);
    expect(taskCalls().map((call) => call.key)).toEqual(["b"]);
    const final = noted<Call>("reviewed").find((call) => call.key === "wave")!.prompt;
    expect([final.includes("(not reviewed)\n\ndo a"), final.includes("Task b (reviewed)"), final.includes("Judge it in full")]).toEqual([true, true, true]);
  }, 40_000);

  test("a wave of one such task still gets a final review", async () => {
    standInReviewer();
    waveCommit(await eachWave(["a"]), "b.txt", "b\n", "feat: add b");
    await appendWaveEvent(WAVE(), { kind: "update", key: "a", review: false });
    expect(await runWave(WAVE())).toBe(0);
    const { fold } = await readWave(WAVE());
    expect([fold.stage, fold.taskReviews.length, fold.reviews.map((review) => review.verdict)]).toEqual(["merged", 0, ["approved"]]);
  }, 40_000);

  test("one stacked on a task not merged is held until its stack merged", async () => {
    await eachWave(["a", "b"]);
    await lockWave(WAVE());
    await appendWaveEvent(WAVE(), { kind: "update", key: "b", after: ["a"], review: false });
    const deps = { ...quietDeps(), delivered: new Map() };
    const fold = async () => (await readWave(WAVE())).fold;
    const unmerged: TaskStates = new Map([["a", "merging"], ["b", "reviewing"]]);
    expect(await reviewNext(await fold(), unmerged, deps)).toBe(true);
    expect([await handOverVerdicts(await fold(), unmerged, deps), prompts()]).toEqual([false, []]);
    expect(await handOverVerdicts(await fold(), new Map([["a", "done"], ["b", "reviewing"]]), deps)).toBe(true);
    await until(async () => lastState("b") !== "reviewing", 20_000);
    expect([prompts(), taskCalls()]).toEqual([[`/factory reviewed {"round":1,"review":null}`], []]);
  }, 40_000);
});

/** The wave's log with task b declared after a. */
async function stackedFold(): Promise<WaveFold> {
  const { fold } = await readWave(WAVE());
  return { ...fold, tasks: fold.tasks.map((task) => (task.key === "b" ? { ...task, after: ["a"] } : task)) };
}
const lastState = (key: string): string | undefined =>
  readFileSync(sessionPath(key), "utf8").trim().split("\n").map((line) => JSON.parse(line)).filter((entry) => entry.customType === "factory-state").at(-1)?.data.state;

describe("a task stacked on one not merged", () => {
  test("its approved verdict is held until its stack merged, then handed over", async () => {
    standInReviewer();
    await eachWave(["a", "b"]);
    await lockWave(WAVE());
    const deps = { ...quietDeps(), delivered: new Map() };
    const unmerged: TaskStates = new Map([["a", "merging"], ["b", "reviewing"]]);
    while (await reviewNext(await stackedFold(), unmerged, deps));
    expect((await taskReviews()).map((review) => [review.key, review.verdict])).toEqual([["b", "approved"]]);
    expect(await handOverVerdicts(await stackedFold(), unmerged, deps)).toBe(false);
    expect([handed(), lastState("b"), deps.delivered.size]).toEqual([[], "reviewing", 0]);

    const merged: TaskStates = new Map([["a", "done"], ["b", "reviewing"]]);
    expect(await handOverVerdicts(await stackedFold(), merged, deps)).toBe(true);
    await until(async () => lastState("b") !== "reviewing", 20_000);
    expect(handed().map((command) => command.review.approved)).toEqual([true]);
    expect(["merging", "done"].includes(lastState("b") ?? "")).toBe(true);
  });

  test("a rejecting verdict goes out at once", async () => {
    standInReviewer(["b"]);
    await eachWave(["a", "b"]);
    await lockWave(WAVE());
    const deps = { ...quietDeps(), delivered: new Map() };
    const states: TaskStates = new Map([["a", "merging"], ["b", "reviewing"]]);
    expect(await reviewNext(await stackedFold(), states, deps)).toBe(true);
    expect(await handOverVerdicts(await stackedFold(), states, deps)).toBe(true);
    await until(async () => handed().length > 0, 20_000);
    expect(handed().map((command) => command.review.approved)).toEqual([false]);
  });

  test("a task behind a held verdict is reviewed and gets its own", async () => {
    standInReviewer();
    await eachWave(["a", "b", "c"]);
    await lockWave(WAVE());
    const deps = { ...quietDeps(), delivered: new Map() };
    const states: TaskStates = new Map([["a", "merging"], ["b", "reviewing"], ["c", "reviewing"]]);
    expect(await reviewNext(await stackedFold(), states, deps)).toBe(true);
    expect(await reviewNext(await stackedFold(), states, deps)).toBe(true);
    expect((await taskReviews()).map((review) => [review.key, review.verdict])).toEqual([["b", "approved"], ["c", "approved"]]);
    expect(await handOverVerdicts(await stackedFold(), states, deps)).toBe(true);
    await until(async () => lastState("c") !== "reviewing", 20_000);
    expect(handed().map((command) => command.review.approved)).toEqual([true]);
    expect(lastState("b")).toBe("reviewing");
  });

  test("its approved verdict is handed over at the next look after its stack merged, while another task's review still runs", async () => {
    standInReviewer();
    await eachWave(["a", "b", "c"]);
    await appendWaveEvent(WAVE(), { kind: "update", key: "b", after: ["a"] });
    setState("a", "merging");
    const b = await readTask(taskId(2));
    await appendWaveEvent(WAVE(), { kind: "task_review", key: "b", taskId: b.id, round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: WAVE(), agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 1 });
    // c's review runs until the gate opens.
    const gate = join(caseDir, "review-gate");
    process.env.FACTORY_FAKE_REVIEW_GATE = gate;
    const running = runWave(WAVE());
    await until(() => noted<string>("reviewing").includes("c"), 20_000);
    expect(handed()).toEqual([]);

    setState("a", "done");
    await pokeWave(WAVE());
    await until(async () => handed().length > 0, 20_000);
    expect([handed().map((command) => command.review.approved), taskCalls()]).toEqual([[true], []]);

    writeFileSync(gate, "");
    await running;
    expect(taskCalls().map((call) => call.key)).toEqual(["c"]);
  }, 40_000);
});

describe("a task on a stack commit", () => {
  test("its review takes the stack commit as base: the diff holds its own file, not the stack's", async () => {
    standInReviewer();
    await eachWave(["a"]);
    const worktree = branchFolder((await listTasks())[0]!);
    const run = (...args: string[]) => execFileSync("git", ["-C", worktree, ...args], { encoding: "utf8" }).trim();
    // The stack lies below the task's own work: rebuild the branch as stack commit, then the task's commit.
    run("reset", "--quiet", "--hard", "HEAD~1");
    writeFileSync(join(worktree, "pred.txt"), "predecessor\n");
    run("add", "pred.txt");
    run("commit", "--quiet", "-m", "factory: stack");
    const stack = run("rev-parse", "HEAD");
    writeFileSync(join(worktree, "a.txt"), "a one\n");
    run("add", "a.txt");
    run("commit", "--quiet", "-m", "chore: the task's work at rest");
    const [header, taskEntry, ...rest] = readFileSync(sessionPath("a"), "utf8").split("\n");
    const stackedEntry = JSON.parse(taskEntry!);
    stackedEntry.data.baseSha = stack;
    writeFileSync(sessionPath("a"), [header, JSON.stringify(stackedEntry), ...rest].join("\n"));

    const { fold } = await readWave(WAVE());
    expect(await reviewNext(fold, new Map([["a", "reviewing"]]), quietDeps())).toBe(true);

    expect((await taskReviews()).map((review) => review.base)).toEqual([stack]);
    const diff = readDiffText(taskCalls()[0]!.diff!);
    expect([diff.includes("a.txt"), diff.includes("pred.txt")]).toEqual([true, false]);
  });
});
