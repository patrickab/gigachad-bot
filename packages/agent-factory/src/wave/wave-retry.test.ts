/** `waves.retry` and the automatic retry (`wave-retry.ts`): which blocked waves run again. */
import { expect } from "bun:test";
import { join } from "node:path";
import type { WaveReason, WaveStage, WaveView } from "../answers.ts";
import { proofRests, proofsOfCommit, proofView, proveBranch, type ProofState } from "../central-worktree/central.ts";
import { recordProof } from "../central-worktree/central-test-kit.ts";
import { callAction } from "../core.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { WAVE_RETRY_STEPS } from "../plan/plan-store.ts";
import { expectError, git, until } from "../base/base-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { requestCancel } from "../task/tasks.ts";
import { conflictTask } from "./wave-fixes.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";
import { isRetryDue, retryOnGreenTarget } from "./wave-retry.ts";
import { appendWaveEvent, appendWaveEvents, createWave, pokeWave, readWave } from "./wave-store.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { BRANCH, caseDir, commit, declaration, eachWave, getWave, setState, taskId, useWaveFixture, uuid, WAVE, waveCommit, waveRepo } from "./wave-test-kit.ts";

useInProcessAgents();
const runners = useInProcessRunners();
const test = useWaveFixture();

const BLOCKED_AT = "2026-12-22T10:00:00.000Z";
const BEFORE = "2026-12-22T09:00:00.000Z";
const AFTER = "2026-12-22T11:00:00.000Z";

const fold = (stage: WaveStage, reason: WaveReason | null) => ({ stage, reason, spent: { since: BLOCKED_AT, ms: {} } });
const proof = (state: ProofState, endedAt: string | null) => ({ state, endedAt });

test("a wave blocked by gates is retried once per tip: only when the tip's first passing proof ended after the block", () => {
  const cases: [string, ReturnType<typeof fold>, ReturnType<typeof proof>[], boolean][] = [
    ["passed after the block", fold("blocked", "gates"), [proof("passed", AFTER)], true],
    ["flaky after the block", fold("blocked", "gates"), [proof("flaky", AFTER)], true],
    ["no proof of the tip", fold("blocked", "gates"), [], false],
    ["only a failing proof", fold("blocked", "gates"), [proof("failing", AFTER)], false],
    ["still running", fold("blocked", "gates"), [proof("running", null)], false],
    ["blocked again after its retry on this tip", fold("blocked", "gates"), [proof("passed", BEFORE)], false],
    ["a second proof of a tip already retried on", fold("blocked", "gates"), [proof("passed", AFTER), proof("passed", BEFORE)], false],
    ["blocked by a conflict", fold("blocked", "conflict"), [proof("passed", AFTER)], false],
    ["building", fold("building", null), [proof("passed", AFTER)], false],
  ];
  for (const [name, wave, proofs, expected] of cases) expect([name, isRetryDue(wave, proofs)]).toEqual([name, expected]);
});

test("a rejected wave is not retried into a merge, though a new review would approve it", async () => {
  const repo = await waveRepo();
  await appendWaveEvent(WAVE(), { kind: "stage", stage: "blocked", reason: "rejected" });
  await expectError(callAction("waves.retry", { id: WAVE() }), "refused");
  await runners.ended();
  const wave = await getWave();
  expect([wave.stage, wave.reason, wave.actions.includes("waves.retry")]).toEqual(["blocked", "rejected", false]);
  expect(git(repo, "log", "--format=%s", "main")).toBe("init");
});

test("an interrupted task whose cancel is asked for is not run again but ends cancelled", async () => {
  await waveRepo();
  setState("b", "running");
  await requestCancel(taskId(2));
  expect(await callAction("waves.retry", { id: WAVE() })).toMatchObject({ retried: [], refused: [] });
  await runners.ended();
  expect((await getWave()).tasks.map((task) => task.state)).toEqual(["done", "cancelled"]);
});

/**
 * A blocked wave whose last conflict task, of an earlier release, was cancelled: its branch sits on the target's tip `onto`, its own tip was `head`.
 * No conflict task is left, so a retry's review that conflicts again blocks the wave and moves nothing.
 */
async function cancelledConflictWave() {
  const repo = await waveRepo();
  waveCommit(repo, "a.txt", "wave's a\n", "feat: change a");
  const head = git(repo, "rev-parse", BRANCH);
  const onto = commit(repo, "a.txt", "main's a\n", "main: change a");
  await appendWaveEvent(WAVE(), { kind: "conflict", phase: "review", key: "conflict-1", head, onto, files: ["a.txt"] });
  const conflict = await conflictTask((await readWave(WAVE())).fold, "review", []);
  if (conflict === null) throw new Error("no conflict task");
  // An earlier release wrote no `from`.
  for (const event of conflict.events) await appendWaveEvent(WAVE(), event.kind === "conflict" ? { ...event, from: undefined } : event);
  expect(await startWaveTasks(WAVE())).toEqual([conflict.key]);
  await appendWaveEvent(WAVE(), { kind: "stage", stage: "blocked", reason: "infra" });
  const task = (await getWave()).tasks.find(({ key }) => key === conflict.key);
  await callAction("tasks.cancel", { id: task?.taskId });
  await runners.ended();
  expect(git(repo, "rev-parse", BRANCH)).toBe(onto);
  return { repo, head, onto };
}

test("a retry after the conflict task was cancelled reviews the wave's own tip, not the target's", async () => {
  const { repo, head } = await cancelledConflictWave();
  await callAction("waves.retry", { id: WAVE() });
  await runners.ended();
  expect(git(repo, "rev-parse", BRANCH)).toBe(head);
});

test("a wave whose branch a worktree holds after its conflict task was cancelled stays blocked until that worktree is gone", async () => {
  const { repo, head, onto } = await cancelledConflictWave();
  const folder = join(caseDir, "holder");
  git(repo, "worktree", "add", "--quiet", folder, BRANCH);
  const { wave } = await callAction("waves.retry", { id: WAVE() }) as { wave: WaveView };
  await runners.ended();
  expect([wave.stage, wave.reason, git(repo, "rev-parse", BRANCH)]).toEqual(["blocked", "conflict", onto]);
  git(repo, "worktree", "remove", folder);
  await callAction("waves.retry", { id: WAVE() });
  await runners.ended();
  expect(git(repo, "rev-parse", BRANCH)).toBe(head);
});

test("a retry lands what someone merged by hand after the conflict task was cancelled", async () => {
  const { repo } = await cancelledConflictWave();
  waveCommit(repo, "a.txt", "both\n", "feat: the wave's change, merged by hand");
  await callAction("waves.retry", { id: WAVE() });
  await runners.ended();
  expect(git(repo, "show", "main:a.txt")).toBe("both");
});

test("a wave blocked for its cancelled conflict task tries the conflict again with a new task on a retry", async () => {
  const repo = await waveRepo();
  waveCommit(repo, "a.txt", "wave's a\n", "feat: change a");
  const head = git(repo, "rev-parse", BRANCH);
  commit(repo, "a.txt", "main's a\n", "main: change a");
  const cancelled = await conflictTask((await readWave(WAVE())).fold, "review", []);
  for (const event of cancelled?.events ?? []) await appendWaveEvent(WAVE(), event);
  await callAction("tasks.cancel", { id: (await getWave()).tasks.find(({ key }) => key === cancelled?.key)?.id });
  await pokeWave(WAVE());
  await runners.ended();
  const blocked = await getWave();
  expect([blocked.stage, blocked.reason, blocked.actions.includes("waves.retry")]).toEqual(["blocked", "conflict", true]);

  await callAction("waves.retry", { id: WAVE() });
  // Its stand-in coder never ends, so the wave's runner is not waited for.
  await until(async () => (await readWave(WAVE())).fold.tasks.some(({ key, started }) => key === "conflict-2" && started));
  const { events } = await readWave(WAVE());
  expect(events.filter((event) => event.kind === "stage" && event.stage === "blocked" && event.detail?.includes("conflict-1"))).toHaveLength(1);
  expect(git(repo, "merge-base", head, BRANCH)).toBe(head);
});

const proofRested = (id: string) => until(async () => proofRests(await proofView(id)));

/** A wave blocked by the failed gate proof of its base; `main` has moved to a new unproven tip since. */
async function waveWithFailedBaseProof(keys = ["a"], goal?: string) {
  const repo = await eachWave(keys, "reviewing", null, goal);
  commit(repo, "factory.yaml", 'gates: []\nmerge_gates: [["false"]]\nrender_map: false\n', "chore: a gate that fails");
  const base = git(repo, "rev-parse", "main");
  const { id: failed } = await proveBranch(repo, "main", null, process.env);
  await proofRested(failed);
  await appendWaveEvent(WAVE(), { kind: "proof", base, proof: failed });
  await appendWaveEvent(WAVE(), { kind: "stage", stage: "blocked", reason: "gates" });
  const tip = commit(repo, "x.txt", "x\n", "main: move on");
  return { repo, tip };
}

/** Records that a plan of `repo`, found through its merged wave, landed `commit`. */
async function landPlanCommit(repo: string, commit: string): Promise<void> {
  const plan = `repo/plan-${WAVE()}`;
  await appendPlanEvent(plan, { kind: "declared", repo, planName: "plan", branch: "plan", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
  const planWave = uuid(1);
  await createWave(declaration(planWave, { repo, tag: "plan/w1", plan }));
  await appendWaveEvents(planWave, [
    { kind: "merge", from: "base", to: "merged" },
    { kind: "stage", stage: "merged", reason: null },
  ]);
  await appendPlanEvent(plan, { kind: "landed", target: "main", commit });
}

/** The gate proofs of `tip` after a retry of the wave, each at rest. */
async function proofsAfterRetry(repo: string, tip: string) {
  await callAction("waves.retry", { id: WAVE() });
  const proofs = await proofsOfCommit(repo, tip);
  for (const { id } of proofs) await proofRested(id);
  await runners.ended();
  return proofs;
}

test("a retry of a wave blocked by its failed base proof starts no proof of a tip a plan landed", async () => {
  const { repo, tip } = await waveWithFailedBaseProof();
  await landPlanCommit(repo, tip);
  expect(await proofsAfterRetry(repo, tip)).toEqual([]);
});

test("waves.retry proves a tip recorded red again, the automatic retry on another green branch takes the red proof", async () => {
  const { repo, tip } = await waveWithFailedBaseProof();
  const red = await recordProof(repo, tip, "gate");
  git(repo, "branch", "green", "main~1");
  await recordProof(repo, git(repo, "rev-parse", "green"), "passed");

  expect(await retryOnGreenTarget((await readWave(WAVE())).fold, ["green", "main"], process.env, WAVE_RETRY_STEPS)).toBe(true);
  await runners.ended();
  const { fold: blockedAgain } = await readWave(WAVE());
  expect([blockedAgain.stage, blockedAgain.reason, blockedAgain.proof]).toEqual(["blocked", "gates", red]);
  expect(await proofsOfCommit(repo, tip)).toHaveLength(1);

  expect(await proofsAfterRetry(repo, tip)).toHaveLength(2);
});

test("the automatic retry on a tip recorded red blocks a goal wave before its orchestrator plans", async () => {
  const { repo, tip } = await waveWithFailedBaseProof([], "a goal");
  await recordProof(repo, tip, "gate");
  git(repo, "branch", "green", "main~1");
  await recordProof(repo, git(repo, "rev-parse", "green"), "passed");

  await retryOnGreenTarget((await readWave(WAVE())).fold, ["green"], process.env, WAVE_RETRY_STEPS);
  await runners.ended();
  const { fold: retried, events } = await readWave(WAVE());
  expect([retried.stage, retried.reason]).toEqual(["blocked", "gates"]);
  expect(events.filter((event) => event.kind === "stage" && event.stage === "orchestrating")).toEqual([]);
});

test("a retry of a wave blocked by its failed base proof proves another unproven tip", async () => {
  const { repo, tip } = await waveWithFailedBaseProof();
  expect(await proofsAfterRetry(repo, tip)).toHaveLength(1);
});
