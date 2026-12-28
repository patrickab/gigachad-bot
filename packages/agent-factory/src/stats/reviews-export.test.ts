/**
 * The `reviews.findings` and `reviews.texts` answers through their actions (contract review-records): what became of a
 * finding, one row each, and which prompt and patch belong to which review of a session.
 */
import { beforeEach, expect, test } from "bun:test";
import { mkdir, utimes, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import type { Finding, Severity } from "agent-definitions/contracts";
import { contextPart, recordContext } from "../agents/agent-contexts.ts";
import type { ReviewFindingRow, ReviewTextRow } from "../answers.ts";
import { expectError } from "../base/base-test-kit.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { callAction } from "../core.ts";
import { appendPoints, findingPointId } from "../plan/plan-points.ts";
import { approvedPlanStore, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { reviewDiffFile } from "../task/reviewer.ts";
import type { WaveEvent } from "../wave/wave-record.ts";
import { appendWaveEvents, createWave, waveReviewsDir } from "../wave/wave-store.ts";
import { appendWorkspaceReview, reviewSessionDir, workspaceReviewDiffFile } from "../workspace/workspace-review-log.ts";

useCoreFixture();

const TASK = "task-a";
const SESSION = "reviewer-session";
const WORKSPACE = "11111111-1111-4111-8111-111111111111";
const RELEASES = ["a", "b"].map((digit) => digit.repeat(40));
const MINUTE_MS = 60_000;
const REVIEW = { sessionId: SESSION, agent: { tier: "big" as const, model: "test/reviewer", thinking: null }, status: "ok" as const, usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 0.1 }, wallMs: MINUTE_MS };

const minute = (value: number): string => new Date(Date.UTC(2026, 0, 1, 10, value)).toISOString();
const finding = (id: string, severity: Severity = "high"): Finding => ({ id, file: "a.ts", line: 3, severity, claim: `claim ${id}`, failing_scenario: `scenario ${id}`, fix: `fix ${id}` });

type TaskReviewEvent = Extract<WaveEvent, { kind: "task_review" }>;
type WaveReviewEvent = Extract<WaveEvent, { kind: "review" }>;

/** The review of the task's `round`, which ends at minute 10 times it. */
function taskReview(round: number, given: Partial<TaskReviewEvent> = {}): TaskReviewEvent {
  return { ...REVIEW, at: minute(10 * round), kind: "task_review", key: "a", taskId: TASK, round, scope: "whole", tree: `tree-${round}`, base: "base", change: "c", contracts: null, verdict: "rejected", findings: [], ...given };
}

const waveReview = (given: Partial<WaveReviewEvent> = {}): WaveReviewEvent => ({ ...REVIEW, at: minute(40), kind: "review", round: 1, scope: "whole", verdict: "approved", findings: [], ...given });

let wave: string;
let plan: string;

beforeEach(async () => {
  const repo = makeRepo();
  plan = (await approvedPlanStore(repo)).plan.plan;
  wave = crypto.randomUUID();
  await createWave({ id: wave, repo, tag: "p/w1", plan, title: "feat: w", request: "r", branch: "main-p-w1", target: "main", base: "abc", origin: null, createdAt: minute(0), overrides: {} });
});

/** Ends the wave at minute 50 with `events` in its log. */
async function endWave(events: WaveEvent[]): Promise<void> {
  const table = { wave, tag: "p/w1", plan, at: minute(50), rows: [], byRole: {}, flow: { coders: null, longestChain: null, idleMs: 0 }, estimated: "" };
  await appendWaveEvents(wave, [
    ...events,
    { at: minute(50), kind: "stage", stage: "merged", reason: null },
    { at: minute(50), kind: "kept", runs: [], tasks: [], began: minute(0), ended: minute(50), table },
  ]);
}

/** Ids of the wave's reviews by `<task or "wave">/<round>`. */
async function reviewIds(): Promise<Record<string, string>> {
  const { reviews } = await callAction("figures.export");
  return Object.fromEntries(reviews.map(({ id, task, round }) => [`${task ?? "wave"}/${round}`, id]));
}

const findingRows = async (from?: string): Promise<ReviewFindingRow[]> => (await callAction("reviews.findings", { from })).findings;
const textRows = async (ids: string[]): Promise<ReviewTextRow[]> => (await callAction("reviews.texts", { ids })).texts;

/** One launch of the shared reviewer session at `at`, whose prompt says `text`. */
async function recordLaunch(at: string, text: string, release: string): Promise<void> {
  const parts = [contextPart("role", "role", true, "the role"), contextPart("brief", "brief", false, text)];
  await recordContext({ dir: waveReviewsDir(wave), id: SESSION }, { type: "launch", at, role: "reviewer", parts });
  await recordRunFact({ fact: "launch", at, agent: `reviewer:${wave}`, role: "reviewer", wave, plan, session: SESSION, model: "m", provider: "p", tier: "big", thinking: null, release, parts: [] });
}

/** The diff file `diffName` of the wave, last written at `at`. */
async function writeDiff(diffName: string, patch: string, at: string): Promise<void> {
  const file = reviewDiffFile(waveReviewsDir(wave), diffName);
  await mkdir(dirname(file), { recursive: true });
  await writeFile(file, JSON.stringify({ paths: ["a.ts"], patch }));
  await utimes(file, new Date(at), new Date(at));
}

test("a finding rejected, not settled, ruled on and carried over is one row with what became of it in order", async () => {
  const [disputed, later] = [finding("disputed"), finding("later")];
  const rejectedAnswer = { finding: "disputed", answer: "rejected" as const, reason: "wrong" };
  const fixedAnswer = { finding: "disputed", answer: "fixed" as const, reason: "done" };
  await endWave([
    taskReview(1, { findings: [disputed] }),
    taskReview(2, { findings: [later, disputed], answers: [rejectedAnswer], earlier: [{ finding: "disputed", is_settled: false, reason: "still there" }] }),
    { at: minute(21), kind: "finding_ruling", key: "a", round: 2, rulings: [{ finding: "disputed", must_fix: true, reason: "it matters" }] },
    taskReview(3, { verdict: "approved", answers: [fixedAnswer], earlier: [{ finding: "disputed", is_settled: true, reason: "gone" }] }),
  ]);

  const ids = await reviewIds();
  const content = { file: "a.ts", line: 3, severity: "high" as const, point: null };
  expect(await findingRows()).toEqual([
    {
      ...content,
      review: ids[`${TASK}/1`]!,
      finding: "disputed",
      at: minute(10),
      claim: "claim disputed",
      failingScenario: "scenario disputed",
      fix: "fix disputed",
      answers: [{ round: 2, answer: "rejected", reason: "wrong" }, { round: 3, answer: "fixed", reason: "done" }],
      settlements: [{ round: 2, isSettled: false, reason: "still there" }, { round: 3, isSettled: true, reason: "gone" }],
      ruling: { mustFix: true, reason: "it matters" },
    },
    { ...content, review: ids[`${TASK}/2`]!, finding: "later", at: minute(20), claim: "claim later", failingScenario: "scenario later", fix: "fix later", answers: [], settlements: [], ruling: null },
  ]);
  expect(await findingRows(minute(51))).toEqual([]);
});

test("a medium finding shows the state of its point, a dropped one too", async () => {
  const mediums = ["open", "dropped", "unlisted"].map((id) => finding(id, "medium"));
  await endWave([taskReview(1, { verdict: "approved", findings: mediums.slice(0, 1) }), waveReview({ findings: mediums.slice(1) })]);
  const pointOf = (id: string, task: string | null, why: string | null) => ({ id, kind: "minor" as const, state: "open" as const, text: id, file: null, line: null, waveId: wave, wave: "p/w1", task, why });
  const [openId, droppedId] = [findingPointId(wave, "a", mediums[0]!), findingPointId(wave, null, mediums[1]!)];
  await appendPoints(plan, [pointOf(openId, "a", "too large"), pointOf(droppedId, null, null)]);
  await callAction("points.close", { plan, ids: [droppedId], drop: true });

  expect((await findingRows()).map(({ finding: id, point }) => [id, point])).toEqual([
    ["open", { state: "open", why: "too large" }],
    ["dropped", { state: "dropped", why: null }],
    ["unlisted", null],
  ]);
});

test("an older finding without an id and the approval no reviewer ran for give one row", async () => {
  const older = [{ file: "a.ts", line: null, severity: "minor", text: "old text" }];
  await endWave([taskReview(1, { verdict: "approved", findings: older as never }), taskReview(2, { scope: undefined, verdict: "approved", findings: older as never, wallMs: 0 })]);
  const rows = await findingRows();
  expect(rows).toMatchObject([{ review: (await reviewIds())[`${TASK}/1`], severity: "medium", claim: "old text", failingScenario: null, fix: null }]);
});

test("a workspace's finding is the row of the review that raised it, without what the database knows", async () => {
  const review = { ...REVIEW, verdict: "rejected" as const, tree: "tree", base: "base", release: RELEASES[0]! };
  await appendWorkspaceReview(WORKSPACE, { ...review, at: minute(1), session: "first", findings: [finding("one")], earlier: [] });
  await appendWorkspaceReview(WORKSPACE, { ...review, at: minute(2), session: "second", findings: [finding("one")], earlier: [{ finding: "one", is_settled: false, reason: "open" }] });
  expect(await findingRows()).toMatchObject([{ review: "first", finding: "one", at: minute(1), answers: [], settlements: [], ruling: null, point: null }]);

  await recordContext({ dir: reviewSessionDir(WORKSPACE), id: "first" }, { type: "launch", at: minute(0), role: "reviewer", parts: [contextPart("brief", "brief", false, "judge")] });
  await writeFile(workspaceReviewDiffFile(WORKSPACE, "first"), JSON.stringify({ paths: ["w.ts"], patch: "patch" }));
  const parts = [{ name: "brief", isStable: false, text: "judge" }];
  const known = { launchRelease: RELEASES[0]!, tree: "tree", base: "base", report: null };
  expect(await textRows(["first", "second"])).toEqual([
    { ...known, id: "first", parts, paths: ["w.ts"], patch: "patch" },
    { ...known, id: "second", parts: null, paths: null, patch: null },
  ]);
});

test("two reviews in one session each get their own prompt, release and patch", async () => {
  await endWave([taskReview(1), taskReview(2), waveReview({ tree: "wave-tree", report: "all good", sessionId: "other" })]);
  // Cut short: no review of the log is its.
  await recordLaunch(minute(5), "aborted", RELEASES[1]!);
  await recordLaunch(minute(9), "first", RELEASES[0]!);
  await writeDiff("a-round-1", "patch 1", minute(9));
  await recordLaunch(minute(19), "second", RELEASES[1]!);
  await writeDiff("a-round-2", "patch 2", minute(19));

  const ids = await reviewIds();
  const rows = await textRows([ids["wave/1"]!, ids[`${TASK}/2`]!, "unknown", ids[`${TASK}/1`]!]);
  const partsSaying = (text: string) => [{ name: "role", isStable: true, text: "the role" }, { name: "brief", isStable: false, text }];
  expect(rows).toEqual([
    { id: ids[`${TASK}/1`]!, launchRelease: RELEASES[0]!, tree: "tree-1", base: "base", parts: partsSaying("first"), paths: ["a.ts"], patch: "patch 1", report: null },
    { id: ids[`${TASK}/2`]!, launchRelease: RELEASES[1]!, tree: "tree-2", base: "base", parts: partsSaying("second"), paths: ["a.ts"], patch: "patch 2", report: null },
    { id: ids["wave/1"]!, launchRelease: null, tree: "wave-tree", base: null, parts: null, paths: null, patch: null, report: "all good" },
  ]);
});

test("a review without a launch or patch of its own answers null, never another run's", async () => {
  await endWave([taskReview(1), taskReview(2), taskReview(3, { scope: undefined, verdict: "approved", wallMs: 0 }), waveReview({ scope: "unchanged", wallMs: 0 })]);
  await recordLaunch(minute(9), "first", RELEASES[0]!);
  await writeDiff("a-round-2", "of a later run", minute(25));
  await recordLaunch(minute(25), "of the later run", RELEASES[1]!);
  await writeDiff("a-round-3", "of a cut short run", minute(26));

  const ids = await reviewIds();
  const rows = await textRows(Object.values(ids));
  expect(rows.map(({ id }) => id)).toEqual([ids[`${TASK}/1`]!, ids[`${TASK}/2`]!, ids[`${TASK}/3`]!]);
  expect(rows.slice(1)).toEqual([2, 3].map((round) => ({ id: ids[`${TASK}/${round}`]!, launchRelease: null, tree: `tree-${round}`, base: "base", parts: null, paths: null, patch: null, report: null })));
});

test("wrong params are refused", async () => {
  await expectError(callAction("reviews.findings", { from: "yesterday" }), "invalid");
  await expectError(callAction("reviews.texts", {}), "invalid");
  await expectError(callAction("reviews.texts", { ids: [] }), "invalid");
  await expectError(callAction("reviews.texts", { ids: Array.from({ length: 51 }, String) }), "invalid");
  expect(await textRows(Array.from({ length: 50 }, String))).toEqual([]);
});
