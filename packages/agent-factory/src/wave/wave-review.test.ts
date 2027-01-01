/**
 * The review and merge stages of the wave runner (`wave-review.ts`), run by `runWave` over real git repos.
 * - A test of what follows a final review starts from a recorded one (`approveBranch`) or gives its outcome
 *   (`standInFinalReview`). Any other agent is played in the test process (`in-process-agents-test-kit.ts`)
 * - A test of what the wave does before or after its landing lands nothing (`standInLanding`)
 */
import { afterEach, describe, expect, spyOn } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import * as messageClient from "../agents/message-client.ts";
import { git, noted, until } from "../base/base-test-kit.ts";
import { lookPiSlots } from "../pool/pi-slots.ts";
import { appendWaveEvent, createWave, listWaves, pokeWave, readWave } from "./wave-store.ts";
import { REVIEWER_FIX_CAP } from "./wave-fixes.ts";
import { runWave } from "./wave-runner.ts";
import { landingCommitPath, waveCommitMessage, waveCommitsRef } from "./wave-review.ts";
import { readLandedCommit } from "../base/landed-commits.ts";
import { addGoal, approveBranch, BRANCH, TAG, caseDir, commit, declaration, eachWave, expectLandedAsOne, forgetLanding, getWave, goalWave, REVIEWER, sessionPath, setBuilt, setState, taskRecord, timeline, useWaveFixture, WAVE, waveCommit, waveHeldSlots, waveRepo } from "./wave-test-kit.ts";
import { handOverEntry } from "../task/core-test-kit.ts";
import { listTasks, writeTask } from "../task/tasks.ts";
import { sessionThreads } from "../agents/agent-runs.ts";
import { announceSession } from "../workspace/workspace-turns.ts";
import { findWorkspace } from "../workspace/workspaces.ts";
import { proofsOfCommit } from "../central-worktree/central.ts";
import { FactoryError, NO_USAGE } from "../base/util.ts";
import { registerRepo } from "../base/home.ts";
import { create, memoryStoreRoot } from "../base/store.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { appendPoints, planPoints, pointId } from "../plan/plan-points.ts";
import type { Finding } from "agent-definitions/contracts";
import type { ReviewScope, UiCheck, WaveStage } from "../answers.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { useFakePiModels, useInProcessAgents } from "./in-process-agents-test-kit.ts";
import { readDiffText } from "../task/reviewer.ts";
import type { TaskDiff } from "../base/git.ts";
import { waveContractName, writeWaveContract } from "./contracts.ts";
import type { WaveFinalReview } from "./wave-record.ts";
import * as merges from "../task/merge.ts";
import * as reviews from "./review-each.ts";
import * as mapUpdates from "./wave-map-update.ts";
import { proofView, proveCentral } from "../central-worktree/central.ts";

const agents = useInProcessAgents();
const runners = useInProcessRunners();
const test = useWaveFixture();

const standIns: { mockRestore(): void }[] = [];
afterEach(() => {
  for (const standIn of standIns.splice(0)) standIn.mockRestore();
});

/** Each final review of the test runs `act` and ends with `outcome`, by default an approval, without a reviewer process. */
function standInFinalReview(outcome: Partial<reviews.FinalReviewRun> = {}, act: () => void = () => {}): void {
  const approval: reviews.FinalReviewRun = { status: "ok", verdict: "approved", findings: [], earlier: [], uiChecks: undefined, sessionId: null, agent: REVIEWER, usage: NO_USAGE, wallMs: 0, edited: [], tree: "0".repeat(40) };
  const standIn = async () => {
    act();
    return { ...approval, ...outcome };
  };
  standIns.push(spyOn(reviews, "reviewFit").mockImplementation(standIn));
}

const REJECTED: Partial<reviews.FinalReviewRun> = { verdict: "rejected", findings: [{ id: "f1", file: "x.txt", line: 1, severity: "high", claim: "x is wrong", failing_scenario: null, fix: null }] };

/** The wave's landing answers a commit on its target without moving that. */
function standInLanding(): void {
  const standIn = async ({ root, task }: merges.MergeInput): Promise<merges.MergeOutcome> => {
    const commit = git(root, "commit-tree", "HEAD^{tree}", "-p", task.mainBranch, "-m", "landed");
    return { gates: [], result: { kind: "merged", merge: { ok: true, commit, error: null, depsSynced: false } } };
  };
  standIns.push(spyOn(merges, "mergeTask").mockImplementation(standIn));
}

describe("the wave runner", () => {

  /** A wave and its target that both changed `a.txt`. */
  async function conflictingWaveRepo(): Promise<string> {
    const repo = await waveRepo();
    waveCommit(repo, "a.txt", "wave's a\n", "feat: change a");
    commit(repo, "a.txt", "main's a\n", "main: change a");
    return repo;
  }

  /** Two earlier conflicts of the wave's review with the target commit `onto` (their `conflict` events only). */
  async function earlierConflicts(onto: string): Promise<void> {
    for (const key of ["conflict-1", "conflict-2"]) await appendWaveEvent(WAVE(), { kind: "conflict", phase: "review", key, head: "0".repeat(40), onto, files: ["a.txt"] });
  }

  test("a third rebase conflict against the same target commit blocks it with reason conflict and deletes nothing", async () => {
    const repo = await conflictingWaveRepo();
    const wave = git(repo, "rev-parse", BRANCH);
    const main = git(repo, "rev-parse", "main");
    await earlierConflicts(main);
    await runWave(WAVE());
    const view = await getWave();
    expect([view.stage, view.reason]).toEqual(["blocked", "conflict"]);
    expect([git(repo, "rev-parse", BRANCH), git(repo, "rev-parse", "main")]).toEqual([wave, main]);
    expect(view.reviews).toEqual([]);
    expect([view.tasks.map((task) => task.key), (await readWave(WAVE())).events.filter((event) => event.kind === "conflict").length]).toEqual([["a", "b"], 2]);
  });

  test("a conflict with a new target commit gets its task, however many there were with older ones", async () => {
    const repo = await conflictingWaveRepo();
    await earlierConflicts(git(repo, "rev-parse", "main~1"));
    const running = runWave(WAVE());
    await until(async () => (await getWave()).tasks.some((task) => task.key === "conflict-3"));
    expect((await getWave()).stage).toBe("building");
    await callAction("waves.cancel", { id: WAVE() });
    // The runner is this process, which the cancel cannot stop: the poke lets it see the end at once.
    await pokeWave(WAVE());
    await running;
  }, 30_000);

  test("a failing gate blocks it with reason gates, its output in the gate event; the wave's commits stay", async () => {
    const repo = await waveRepo('gates:\n  - ["sh", "-c", "echo gate broke; exit 1"]\n');
    await approveBranch(repo);
    await runWave(WAVE());
    const wave = await getWave();
    expect([wave.stage, wave.reason, wave.reviews.map((review) => review.verdict)]).toEqual(["blocked", "gates", ["approved"]]);
    expect(wave.gates).toEqual([{ at: expect.any(String), phase: "review", passed: false, wallMs: expect.any(Number), log: expect.stringContaining("gate broke") }]);
    expect(git(repo, "log", "--format=%s", BRANCH)).toBe("feat: add c\nfeat: add b\ninit");
    expect(git(repo, "log", "--format=%s", "main")).toBe("init");
  });

  test("a gate exiting 75 blocks it with reason infra", async () => {
    const repo = await waveRepo('gates:\n  - ["sh", "-c", "exit 75"]\n');
    await approveBranch(repo);
    await runWave(WAVE());
    expect((await getWave()).reason).toBe("infra");
  });

  test("a blocked wave whose map update outlasts the block and changes nothing ends with it, not at the next poll", async () => {
    let endedAt = 0;
    const slowUpdate = async () => {
      await until(async () => (await getWave()).stage === "blocked");
      // Time for the runner to come to rest and wait for the update.
      await Bun.sleep(500);
      endedAt = Date.now();
    };
    standIns.push(spyOn(mapUpdates, "updateWaveMap").mockImplementation(slowUpdate));
    const repo = await waveRepo('gates:\n  - ["sh", "-c", "exit 75"]\n');
    await approveBranch(repo);
    await runWave(WAVE());
    expect(endedAt).toBeGreaterThan(0);
    expect(Date.now() - endedAt).toBeLessThan(5_000);
  }, 30_000);

  describe("merge_gates: once per wave, after the review approved", () => {
    /** `gates` pass; `merge_gates` append a line to the count file and exit `exit`. */
    const config = (count: string, exit = 0) => `gates:\n  - ["true"]\nmerge_gates:\n  - ["sh", "-c", "echo run >> ${count}; exit ${exit}"]\n`;
    const runs = (count: string) => (existsSync(count) ? readFileSync(count, "utf8").split("\n").filter(Boolean).length : 0);

    test("the merge skips them when the target did not move since the review's run", async () => {
      const count = join(caseDir, "merge-gates");
      const repo = await waveRepo(config(count));
      await approveBranch(repo);
      await runWave(WAVE());
      const wave = await getWave();
      expect([wave.stage, runs(count), wave.gates.map((gate) => gate.phase)]).toEqual(["merged", 1, ["review"]]);
      expectLandedAsOne(repo, "init");
    }, 30_000);

    test("a wave that changes nothing on a target tip known green runs none", async () => {
      const count = join(caseDir, "merge-gates");
      const repo = await waveRepo(config(count));
      git(repo, "branch", "--force", BRANCH, "main");
      const proof = await proveCentral(repo, "main", git(repo, "rev-parse", "main"), null, process.env);
      await until(async () => (await proofView(proof!)).state === "passed", 20_000);
      await runWave(WAVE());
      expect([(await getWave()).stage, runs(count)]).toEqual(["merged", 1]);
    }, 30_000);

    test("a rejected round runs none", async () => {
      const count = join(caseDir, "merge-gates");
      standInFinalReview(REJECTED);
      await waveRepo(config(count));
      // Without its fix tasks left the wave rests, rejected.
      await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
      const running = runWave(WAVE());
      await until(async () => (await getWave()).reviews.length > 0);
      await callAction("waves.cancel", { id: WAVE() });
      // The runner is this process, which the cancel cannot stop: the poke lets it see the end at once.
      await pokeWave(WAVE());
      await running;
      const wave = await getWave();
      expect([wave.reviews[0]?.verdict, runs(count), wave.gates]).toEqual(["rejected", 0, []]);
    }, 30_000);

    test("a retry after a failed suite runs the suite again, not the review of the same commit", async () => {
      const count = join(caseDir, "merge-gates");
      const repo = await waveRepo(`gates:\n  - ["true"]\nmerge_gates:\n  - ["sh", "-c", "echo run >> ${count}; test -e ${join(caseDir, "green")}"]\n`);
      await approveBranch(repo);
      await runWave(WAVE());
      expect([(await getWave()).stage, (await getWave()).reason]).toEqual(["blocked", "gates"]);
      const failed = runs(count);
      writeFileSync(join(caseDir, "green"), "");
      await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
      await runWave(WAVE());
      const wave = await getWave();
      expect([wave.stage, wave.reviews.length, runs(count) - failed]).toEqual(["merged", 1, 1]);
      expectLandedAsOne(repo, "init");
    }, 30_000);
  });

  describe("failed merge_gates of an orchestrated wave go to its orchestrator once", () => {
    const failing = 'gates: []\nmerge_gates:\n  - ["sh", "-c", "echo \'(fail) suite > breaks\'; exit 1"]\n';
    /** A wave with a goal, approved and about to run its failing suite: the ruling is its orchestrator's only turn. */
    async function orchestratedWave(): Promise<void> {
      // The plan's store takes the decisions of the orchestrator's closing.
      const plan = `plan-${crypto.randomUUID()}`;
      await create(plan, ["run"]);
      await approveBranch(await waveRepo(failing, "done", {}, plan, "deliver b and c"));
      await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
    }
    const rulings = async () => (await readWave(WAVE())).events.filter((event) => event.kind === "ruling");

    test("with a goal: one ruling turn naming the failing test and the file of the whole output", async () => {
      await orchestratedWave();
      await runWave(WAVE());
      const rulingLaunches = (await readWave(WAVE())).events.filter((event) => event.kind === "orchestrator_launch" && event.turn === "ruling");
      expect(rulingLaunches).toHaveLength(1);
      const rulingPrompt = noted<{ prompt: string }>("reviewed").find((turn) => turn.prompt.includes("Failing tests:"))?.prompt ?? "";
      const outputFile = /\S*suite-output\.log/.exec(rulingPrompt)?.[0] ?? "";
      expect(rulingPrompt).toContain("Failing tests:\n- suite > breaks");
      expect(readFileSync(outputFile, "utf8")).toContain("(fail) suite > breaks");
      expect((await rulings()).map((event) => event.key)).toEqual([null]);
      const wave = await getWave();
      expect([wave.stage, wave.reason]).toEqual(["blocked", "gates"]);
    }, 30_000);

    test("while the message pools cannot be reached: the supervisor is told once, then the ruling runs", async () => {
      await orchestratedWave();
      const pools = spyOn(messageClient, "pendingMessages").mockRejectedValue(new FactoryError("failed", "no tool server"));
      const running = runWave(WAVE());
      const poolNotes = async () => (await readWave(WAVE())).events.filter((event) => event.kind === "note" && event.text.includes("message pools"));
      await until(async () => (await poolNotes()).length > 0, 20_000);
      await pokeWave(WAVE());
      await Bun.sleep(1_000);
      expect([await poolNotes(), await rulings()]).toMatchObject([[{ taskId: null }], []]);

      pools.mockRestore();
      await pokeWave(WAVE());
      await running;
      expect((await rulings()).map((event) => event.key)).toEqual([null]);
    }, 40_000);

    test("without a goal: no turn, the supervisor rules", async () => {
      await approveBranch(await waveRepo(failing));
      await runWave(WAVE());
      expect(noted("reviewed")).toEqual([]);
      expect(await rulings()).toEqual([]);
      const wave = await getWave();
      expect([wave.stage, wave.reason]).toEqual(["blocked", "gates"]);
    }, 30_000);

    describe("a ruling turn's orchestration_done is the closing the plan report reads", () => {
      const earlier = { summary: "first", deviations: ["earlier deviation"], owner_changes: [], breaking: [], follow_ups: [] };
      const ruled = { summary: "ruled", deviations: ["ruled deviation"], owner_changes: ["try the fix"], breaking: ["field x removed"], follow_ups: [] };
      const lastClosing = async () => {
        const last = (await readWave(WAVE())).events.findLast((event) => event.kind === "orchestrated");
        return last?.kind === "orchestrated" ? [last.summary, last.deviations, last.owner_changes, last.breaking] : null;
      };

      const cases: [string, string | undefined, (string | string[])[]][] = [
        ["with orchestration_done: its closing", JSON.stringify(ruled), ["ruled", ruled.deviations, ruled.owner_changes, ruled.breaking]],
        ["without it: the earlier closing", undefined, ["first", earlier.deviations, [], []]],
      ];
      for (const [name, orchestration, expected] of cases) {
        test(name, async () => {
          await orchestratedWave();
          await appendWaveEvent(WAVE(), { kind: "orchestrated", goal: "deliver b and c", ...earlier });
          if (orchestration !== undefined) process.env.FACTORY_FAKE_ORCHESTRATION = orchestration;
          await runWave(WAVE());
          expect((await rulings()).map((event) => event.key)).toEqual([null]);
          expect(await lastClosing()).toEqual(expected);
        }, 30_000);
      }
    });
  });

  test("a failing after_create hook blocks it (infra) and leaves no review folder: waves.retry prepares a fresh one", async () => {
    const mark = join(caseDir, "hook-may-pass");
    const repo = await waveRepo(`hooks:\n  after_create:\n    - ["test", "-e", "${mark}"]\ngates: []\n`);
    await approveBranch(repo);
    await runWave(WAVE());
    const blocked = await getWave();
    expect([blocked.stage, blocked.reason]).toEqual(["blocked", "infra"]);
    expect(git(repo, "worktree", "list", "--porcelain").match(/^worktree /gm)).toHaveLength(1);
    // The hook passes now: the retry prepares a review folder again, its hook runs, the wave merges.
    writeFileSync(mark, "");
    await callAction("waves.retry", { id: WAVE() });
    await runners.ended();
    expectLandedAsOne(repo, "init");
  }, 30_000);

  test("a hook that runs into its limit is on the wave's record: waves.get lists the timeout", async () => {
    process.env.FACTORY_HOOK_TIMEOUT_MS = "200";
    await waveRepo('hooks:\n  after_create:\n    - ["sleep", "5"]\ngates: []\n');
    await runWave(WAVE());
    await until(async () => (await getWave()).timeouts.length > 0);
    const wave = await getWave();
    expect([wave.stage, wave.reason, wave.timeouts.map((timeout) => timeout.ms)]).toEqual(["blocked", "infra", [200]]);
  });

  test("a dirty review folder blocks it with reason dirty; the file stays in its slot", async () => {
    const repo = await waveRepo('hooks:\n  after_create:\n    - ["sh", "-c", "echo x > stray.txt"]\ngates: []\n');
    await runWave(WAVE());
    expect([(await getWave()).stage, (await getWave()).reason]).toEqual(["blocked", "dirty"]);
    const [slot] = (await lookPiSlots()).slots;
    expect(readFileSync(join(slot.slot.dir, "stray.txt"), "utf8")).toBe("x\n");
    expect(git(repo, "log", "--format=%s", "main")).toBe("init");
  });

  test("after a fix task the next final review does not wait for the map update of the first, and gets its own afterwards", async () => {
    let updateCount = 0;
    let isNextReviewDone = false;
    let wasFirstUpdateRunning = false;
    let isFirstUpdateRunning = false;
    const update = async () => {
      if (++updateCount > 1) return;
      isFirstUpdateRunning = true;
      await until(() => isNextReviewDone);
      isFirstUpdateRunning = false;
    };
    standIns.push(spyOn(mapUpdates, "updateWaveMap").mockImplementation(update));
    const approveNext = () =>
      standInFinalReview({}, () => {
        wasFirstUpdateRunning = isFirstUpdateRunning;
        isNextReviewDone = true;
      });
    standInFinalReview(REJECTED, approveNext);
    standInLanding();
    process.env.FACTORY_FAKE_PI_START_END = "done";
    await waveRepo();
    await runWave(WAVE());
    expect([(await getWave()).stage, wasFirstUpdateRunning, updateCount]).toEqual(["merged", true, 2]);
  }, 30_000);

  test("a final review that still rejects once the fix tasks are used up blocks it with reason rejected; its target does not move", async () => {
    standInFinalReview(REJECTED);
    process.env.FACTORY_FAKE_PI_START_END = "done";
    const repo = await waveRepo();
    await runWave(WAVE());
    const wave = await getWave();
    expect([wave.stage, wave.reason]).toEqual(["blocked", "rejected"]);
    expect(wave.reviews.map((review) => review.verdict)).toEqual(Array(REVIEWER_FIX_CAP + 1).fill("rejected"));
    expect(wave.tasks.map((task) => task.key)).toEqual(["a", "b", "fix-1", "fix-2", "fix-3"]);
    expect(git(repo, "log", "--format=%s", "main")).toBe("init");
  }, 30_000);

  test("the final review records the tree it judged, kept in git by its ref", async () => {
    standInLanding();
    const repo = await waveRepo();
    await runWave(WAVE());
    const review = (await readWave(WAVE())).events.find((event) => event.kind === "review")!;
    const judged = git(repo, "rev-parse", `${review.commit}^{tree}`);
    expect([review.tree, git(repo, "rev-parse", `refs/factory/reviewed/${judged}`)]).toEqual([judged, judged]);
  }, 30_000);

  test("the final review after a rejected one gets the answers of every task to its finding and records them with its settlement", async () => {
    standInLanding();
    const repo = await waveRepo();
    const [open] = REJECTED.findings!;
    await appendWaveEvent(WAVE(), { kind: "review", round: 1, commit: git(repo, "rev-parse", BRANCH), sessionId: null, agent: REVIEWER, verdict: "rejected", status: "ok", findings: [open!], usage: NO_USAGE, wallMs: 0 });
    const answers = { a: { answer: "fixed", reason: "x is right" }, b: { answer: "left_open", reason: "not mine" } } as const;
    for (const key of ["a", "b"] as const) {
      const handOver = handOverEntry({ findings: [{ finding: open!.id, ...answers[key] }] });
      appendFileSync(sessionPath(key), `${JSON.stringify(handOver)}\n`);
    }
    waveCommit(repo, "x.txt", "right\n", "fix: x");

    await runWave(WAVE());

    const { events } = await readWave(WAVE());
    const last = events.findLast((event) => event.kind === "review");
    expect(last).toMatchObject({
      verdict: "approved",
      answers: [{ finding: open!.id, answer: "fixed", reason: "task a: fixed: x is right\ntask b: left_open: not mine" }],
      earlier: [{ finding: open!.id, is_settled: true }],
    });
  }, 30_000);

  describe("a final review whose only rejecting finding was rejected by whoever fixes", () => {
    const [OPEN] = REJECTED.findings!;
    const ANSWER = { finding: OPEN!.id, answer: "rejected" as const, reason: "x is meant so" };
    const review = (repo: string, round: number, settled: Partial<WaveFinalReview> = {}) =>
      appendWaveEvent(WAVE(), { kind: "review", round, commit: git(repo, "rev-parse", BRANCH), sessionId: null, agent: REVIEWER, verdict: "rejected", status: "ok", findings: [OPEN!], usage: NO_USAGE, wallMs: 0, ...settled });
    const stage = (name: WaveStage) => appendWaveEvent(WAVE(), { kind: "stage", stage: name, reason: null });

    /** An orchestrated wave rejected for `OPEN` in review round 1, whose task `b` rejected that finding; its reviewer settles nothing. */
    async function disputedWave(): Promise<string> {
      standInLanding();
      const plan = `plan-${crypto.randomUUID()}`;
      await create(plan, ["run"]);
      const repo = await waveRepo(undefined, "done", {}, plan, "deliver b and c");
      await review(repo, 1);
      appendFileSync(sessionPath("b"), `${JSON.stringify(handOverEntry({ findings: [ANSWER] }))}\n`);
      process.env.FACTORY_FAKE_VERDICT_wave = "keep";
      return repo;
    }
    const reviewerRuns = () => noted<{ role: string }>("reviewed").filter(({ role }) => role === "reviewer").length;
    const disputeTurns = () => noted<{ prompt: string }>("reviewed").filter(({ prompt }) => prompt.includes("is in dispute")).length;

    /** Records the dispute as a runner that died after it left it. */
    async function recordDispute(repo: string): Promise<void> {
      await stage("reviewing");
      await Bun.sleep(1);
      await review(repo, 2, { answers: [ANSWER], earlier: [{ finding: OPEN!.id, is_settled: false, reason: "x is still wrong" }] });
    }
    const starts: [string, (repo: string) => Promise<unknown>, { reviewerRuns: number; disputeTurns: number }][] = [
      ["from the review on", async () => {}, { reviewerRuns: 1, disputeTurns: 1 }],
      ["by a runner that starts after the review", recordDispute, { reviewerRuns: 0, disputeTurns: 1 }],
      ["by a runner that starts after the ruling", async (repo) => {
        await recordDispute(repo);
        await appendWaveEvent(WAVE(), { kind: "finding_ruling", key: null, round: 2, rulings: [{ finding: OPEN!.id, must_fix: false, reason: "it is meant so" }] });
      }, { reviewerRuns: 0, disputeTurns: 0 }],
    ];
    for (const [name, prepare, expected] of starts) {
      test(`waived ${name}: no fix task, the wave goes on to its suite and merges`, async () => {
        await prepare(await disputedWave());
        process.env.FACTORY_FAKE_RULING = "waive";

        await runWave(WAVE());

        const { stage: reached, tasks, reviews: recorded, gates } = await getWave();
        expect([reached, tasks.map(({ key }) => key), gates.map(({ phase, passed }) => [phase, passed])]).toEqual(["merged", ["a", "b"], [["review", true]]]);
        expect(recorded.map(({ verdict }) => verdict)).toEqual(["rejected", "rejected"]);
        expect({ reviewerRuns: reviewerRuns(), disputeTurns: disputeTurns() }).toEqual(expected);
      }, 30_000);
    }

    test("upheld: the fix task holds the ruling's reason, and the next review is told it", async () => {
      await recordDispute(await disputedWave());
      Object.assign(process.env, { FACTORY_FAKE_RULING: "uphold", FACTORY_FAKE_VERDICT_wave: "approve", FACTORY_FAKE_PI_START_END: "done" });

      await runWave(WAVE());

      const { fold } = await readWave(WAVE());
      expect([fold.stage, disputeTurns(), fold.tasks.map(({ key }) => key)]).toEqual(["merged", 1, ["a", "b", "fix-1"]]);
      expect(fold.tasks.at(-1)).toMatchObject({ request: expect.stringContaining("RULING-REASON") });
      const lastPrompt = noted<{ prompt: string; role: string }>("reviewed").findLast(({ role }) => role === "reviewer")!.prompt;
      expect(lastPrompt).toContain("RULING-REASON");
    }, 30_000);

    test("a waived finding is told to every later review as closed, and no longer to settle", async () => {
      const repo = await disputedWave();
      await recordDispute(repo);
      await appendWaveEvent(WAVE(), { kind: "finding_ruling", key: null, round: 2, rulings: [{ finding: OPEN!.id, must_fix: false, reason: "WAIVED-BECAUSE" }] });
      waveCommit(repo, "later.txt", "later\n", "feat: later");

      await runWave(WAVE());

      const reviewed = noted<{ prompt: string; role: string }>("reviewed").filter(({ role }) => role === "reviewer");
      expect(reviewed).toHaveLength(1);
      expect(reviewed[0]!.prompt.split("## Earlier findings closed by a decision")[1]).toContain("WAIVED-BECAUSE");
      expect(reviewed[0]!.prompt).not.toContain("## Earlier findings to settle");
      expect((await getWave()).stage).toBe("merged");
    }, 30_000);
  });

  describe("the scope of a second final review", () => {
    type SecondReview = { scope: ReviewScope; reviewedPaths: string[] | null };
    const writeFact = (plan: string, contract: string, path: string, text: string) =>
      writeWaveContract(WAVE(), plan, contract, { op: "add", path, description: path, text });
    const fix = (repo: string) => waveCommit(repo, "fix.txt", "fix\n", "fix: c");
    const cases: [string, Partial<WaveFinalReview>, (repo: string, plan: string) => unknown, SecondReview][] = [
      ["an approval and a fix", {}, fix, { scope: "since_approval", reviewedPaths: ["fix.txt"] }],
      ["an approval and a closing that only wrote the wave's decisions", {}, async (repo, plan) => {
        await writeFact(plan, waveContractName(TAG), "decisions", "keep c");
        fix(repo);
      }, { scope: "since_approval", reviewedPaths: ["fix.txt"] }],
      ["an approval and a moved target", {}, (repo) => commit(repo, "main.txt", "main\n", "feat: main"), { scope: "unchanged", reviewedPaths: null }],
      ["a rejection", { verdict: "rejected" }, fix, { scope: "whole", reviewedPaths: ["b.txt", "c.txt", "fix.txt"] }],
      ["an approval and a changed contract", {}, async (repo, plan) => {
        await writeFact(plan, "api", "error", "answers 404");
        fix(repo);
      }, { scope: "whole", reviewedPaths: ["b.txt", "c.txt", "fix.txt"] }],
      ["an approval without a contracts hash", { contracts: undefined }, fix, { scope: "whole", reviewedPaths: ["b.txt", "c.txt", "fix.txt"] }],
    ];
    for (const [name, firstReview, change, expected] of cases) {
      test(`after ${name}: ${expected.scope}`, async () => {
        standInLanding();
        const plan = `plan-${crypto.randomUUID()}`;
        await create(plan, ["run"]);
        const repo = await waveRepo(undefined, "done", {}, plan);
        await writeFact(plan, "api", "answer", "answers 200");
        const { hashWithoutDecisions } = await reviews.contractsSection((await readWave(WAVE())).fold);
        await appendWaveEvent(WAVE(), { kind: "review", round: 1, commit: git(repo, "rev-parse", BRANCH), contracts: hashWithoutDecisions, sessionId: null, agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 0, ...firstReview });
        await change(repo, plan);

        await runWave(WAVE());

        const { fold } = await readWave(WAVE());
        const diffs = noted<{ diff: string }>("reviewed").map(({ diff }) => (JSON.parse(diff) as TaskDiff).paths);
        const { scope, verdict, commit: reviewedCommit } = fold.reviews[1]!;
        expect([fold.stage, fold.reviews.length, scope, verdict]).toEqual(["merged", 2, expected.scope, "approved"]);
        expect(reviewedCommit).not.toBe(fold.reviews[0]!.commit);
        expect(diffs).toEqual(expected.reviewedPaths === null ? [] : [expected.reviewedPaths]);
      }, 30_000);
    }
  });

  const withoutVerdict: [string, () => void][] = [
    ["whose reviewer never answers", () => Object.assign(process.env, { FACTORY_FAKE_RATE_LIMIT: "99", FACTORY_RATE_LIMIT_WAIT_MS: "1" })],
    ["whose reviewer edited its folder", () => standInFinalReview({ verdict: "failed", status: "failed", edited: ["edit.txt"] })],
  ];
  for (const [name, prepareReviewer] of withoutVerdict) {
    test(`a final review ${name} blocks it with reason review_failed; its target does not move`, async () => {
      prepareReviewer();
      const repo = await waveRepo();
      await runWave(WAVE());
      const wave = await getWave();
      expect([wave.stage, wave.reason, wave.reviews.map((review) => review.verdict)]).toEqual(["blocked", "review_failed", ["failed"]]);
      expect(git(repo, "log", "--format=%s", "main")).toBe("init");
    }, 30_000);
  }

  test("a final review without a verdict names the reviewer's error as why the wave is blocked", async () => {
    standInFinalReview({ verdict: "failed", status: "failed", error: "PROVIDER-ERROR" });
    await waveRepo();
    await runWave(WAVE());
    expect((await getWave()).detail).toContain("PROVIDER-ERROR");
  }, 30_000);

  test("a wave given one task merges with no review event and no fit-pass slot", async () => {
    const repo = await eachWave(["a"], "done");
    waveCommit(repo, "b.txt", "b\n", "feat: add b");
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
    await runWave(WAVE());
    const wave = await getWave();
    expect([wave.stage, wave.reviews]).toEqual(["merged", []]);
    expect(git(repo, "log", "-1", "--format=%b", "main")).toBe("- feat: Task a");
    expect((await lookPiSlots()).slots).toHaveLength(1);
  }, 30_000);

  describe("a wave given one task gets a final review exactly when its UI check is due", () => {
    // Without review_preview: "a wave given one task merges with no review event and no fit-pass slot".
    /** The factory.yaml of the wave's central branch: `review_preview` with the `userVisible` glob. */
    const config = (userVisible: string) => `gates:\n  - ["true"]\nreview_preview:\n  start: ["true"]\n  stop: ["true"]\n  user_visible: ["${userVisible}"]\n`;
    const uiChecks: UiCheck[] = [{ check: "b shows", result: "passed" }];
    const cases: [string, string, boolean, UiCheck[][]][] = [
      ["its diff user-visible: one final review with its UI checks", "b.txt", false, [uiChecks]],
      ["its diff not user-visible: none", "z/**", false, []],
      ["with its closing minors task: none", "b.txt", true, []],
    ];
    for (const [name, userVisible, hasClosingTask, uiChecksPerReview] of cases) {
      test(name, async () => {
        standInFinalReview({ uiChecks });
        standInLanding();
        const repo = await eachWave(["a"], "done");
        waveCommit(repo, "factory.yaml", config(userVisible), "chore: factory.yaml");
        waveCommit(repo, "b.txt", "b\n", "feat: add b");
        if (hasClosingTask) await doneClosingMinorsTask(repo);
        await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
        await runWave(WAVE());
        const { fold } = await readWave(WAVE());
        expect([fold.stage, fold.reviews.map((review) => review.uiChecks)]).toEqual(["merged", uiChecksPerReview]);
      }, 30_000);
    }
  });

});

describe("the message of the commit a wave leaves", () => {
  const COMMIT = { title: "feat(app): b and c are there", body: "The app lacked b and c. It has both now." };
  const messageOf = (repo: string) => git(repo, "show", "-s", "--format=%B", "main");

  /** Task `key` handed its `changes` over and merged at `mergedAt`. */
  function handOverChanges(key: string, mergedAt: string, ...changes: string[]): void {
    const merged = { type: "custom", customType: "factory-state", timestamp: mergedAt, data: { state: "done", round: 1, reason: "r" } };
    const entries = [handOverEntry({ changes: ["an earlier list"] }), handOverEntry({ changes }), handOverEntry({ done: "no list" }), merged];
    appendFileSync(sessionPath(key), entries.map((entry) => `${JSON.stringify(entry)}\n`).join(""));
  }

  /** Task b merged before a; both name one change alike. */
  function handOverBoth(): void {
    handOverChanges("a", "2026-01-01T00:02:00.000Z", "shared: one change", "app: b is new");
    handOverChanges("b", "2026-01-01T00:01:00.000Z", "app: c is new", "shared: one change");
  }
  const BULLETS = "- app: c is new\n- shared: one change\n- app: b is new";

  /** The approved wave of a plan with a goal, about to merge; `commit`: its orchestrator's message. */
  async function mergingGoalWave(commit?: typeof COMMIT): Promise<string> {
    const repo = await waveRepo(undefined, "done", {}, "plan-store", "deliver b and c");
    await approveBranch(repo);
    await appendWaveEvent(WAVE(), { kind: "orchestrated", summary: "s", goal: "deliver b and c", plan_complete: true });
    if (commit !== undefined) await appendWaveEvent(WAVE(), { kind: "changelog", text: "", commit });
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "merging", reason: null });
    return repo;
  }

  test("of a wave with a goal is its orchestrator's title and sentences, then its coders' changes in merge order without a conflict task's", async () => {
    const repo = await mergingGoalWave(COMMIT);
    handOverBoth();
    const conflictTask = taskRecord(repo, "conflict-1", 3);
    const tip = git(repo, "rev-parse", "main");
    await appendWaveEvent(WAVE(), { kind: "conflict", phase: "merge", key: "conflict-1", head: tip, onto: tip, files: ["b.txt"], from: { kind: "target" } });
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "conflict-1", title: "fix: resolve", request: "r", after: [], id: conflictTask.id }] });
    await writeTask(conflictTask);
    setState("conflict-1", "done");
    await appendWaveEvent(WAVE(), { kind: "task", key: "conflict-1", taskId: conflictTask.id, sessionId: conflictTask.sessionId });
    await runWave(WAVE());
    expect((await getWave()).stage).toBe("merged");
    expect(messageOf(repo)).toBe(`${COMMIT.title}\n\n${COMMIT.body}\n\n${BULLETS}`);
    // A plan's wave is recorded by its plan's landing only.
    expect(await readLandedCommit(repo, git(repo, "rev-parse", "main"))).toBeNull();
  }, 30_000);

  test("of a wave without a goal is its title and its coders' changes", async () => {
    const repo = await waveRepo();
    handOverBoth();
    await approveBranch(repo);
    await runWave(WAVE());
    expect(messageOf(repo)).toBe(`feat: Wave one\n\n${BULLETS}`);
  }, 30_000);

  test("holds a wave with a goal back while it is missing; the wave lands after waves.retry", async () => {
    const repo = await mergingGoalWave();
    process.env.FACTORY_FAKE_ORCHESTRATION = "[null]";
    await runWave(WAVE());
    const blocked = await getWave();
    expect([blocked.stage, blocked.detail]).toEqual(["blocked", expect.stringContaining("waves.retry")]);
    expect(git(repo, "log", "--format=%s", "main")).toBe("init");
    await expect(waveCommitMessage((await readWave(WAVE())).fold)).rejects.toMatchObject({ code: "refused" });

    process.env.FACTORY_FAKE_ORCHESTRATION = JSON.stringify({ entry: "", commit: COMMIT });
    await callAction("waves.retry", { id: WAVE() });
    // The retry starts the runner: a second one beside it would collide on the review folder.
    await runners.ended();
    expect((await getWave()).stage).toBe("merged");
    expect(messageOf(repo)).toStartWith(COMMIT.title);
  }, 30_000);

  test("tells the landing of a wave with a goal and no commits of its own: a runner that finds it lands nothing again", async () => {
    const repo = await mergingGoalWave(COMMIT);
    git(repo, "update-ref", `refs/heads/${BRANCH}`, git(repo, "rev-parse", "main"));
    await runWave(WAVE());
    const landed = git(repo, "rev-parse", "main");
    expect(messageOf(repo)).toStartWith(COMMIT.title);
    forgetLanding();
    await runWave(WAVE());
    expect([git(repo, "rev-parse", "main"), (await getWave()).merge?.to]).toEqual([landed, landed]);
  }, 30_000);

  test("of a merged wave with a goal that stored neither a message nor changes is its title and its tasks' titles", async () => {
    await waveRepo(undefined, "done", {}, "plan-store", "deliver b and c");
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "merged", reason: null });
    const { fold } = await readWave(WAVE());
    expect(await waveCommitMessage(fold)).toEqual({ title: "feat: Wave one", body: "- feat: Task a\n- feat: Task b" });
  });
});

/** The wave's closing minors task `m`, done. */
async function doneClosingMinorsTask(repo: string): Promise<void> {
  const record = taskRecord(repo, "m", 2);
  await writeTask(record);
  setState("m", "done");
  await appendWaveEvent(WAVE(), { kind: "tasks", by: "plan", points: [], closing: true, tasks: [{ key: "m", title: "fix: minors", request: "fix them", after: [], id: record.id }] });
  await appendWaveEvent(WAVE(), { kind: "task", key: "m", taskId: record.id, sessionId: record.sessionId });
}

test("a landed wave reaches the workspaces on its target without a proof of its commit", async () => {
  const repo = await waveRepo('gates: []\nmerge_gates:\n  - ["true"]\n');
  await registerRepo(repo);
  const { id, path } = await callAction("workspaces.open", { repo, title: "work" });
  await announceSession(await findWorkspace(id));
  await approveBranch(repo);
  await runWave(WAVE());
  await until(() => existsSync(join(path!, "b.txt")));
  expect(await proofsOfCommit(repo, git(repo, "rev-parse", "main"))).toEqual([]);
}, 30_000);

test("a wave of its own on the default branch is pushed and followed by hooks.after_land", async () => {
  const ranLog = join(caseDir, "after-land.log");
  const repo = await waveRepo(`gates: []\nhooks:\n  after_land:\n    - [sh, -c, 'echo $FACTORY_COMMIT > ${ranLog}.new && mv ${ranLog}.new ${ranLog}']\n`);
  const remote = join(caseDir, "remote.git");
  git(repo, "init", "--quiet", "--bare", "-b", "main", remote);
  git(repo, "remote", "add", "origin", remote);
  git(repo, "push", "--quiet", "--set-upstream", "origin", "main");
  await approveBranch(repo);

  await runWave(WAVE());

  const landed = git(repo, "rev-parse", "main");
  expect((await getWave()).merge?.to).toBe(landed);
  expect(git(remote, "rev-parse", "main")).toBe(landed);
  await until(() => existsSync(ranLog));
  expect(readFileSync(ranLog, "utf8").trim()).toBe(landed);
}, 30_000);

describe("the closing minors task of a plan's last wave", () => {
  /**
   * The wave `WAVE()` of a plan store with its plan record, given tasks a and b, and an earlier wave of the store at
   * `earlierStage`; with `isPointOpen` that wave left the open minor point `m1` on the plan's list. Answers the store.
   */
  async function planWave(earlierStage: WaveStage, isPointOpen = true, config?: string): Promise<string> {
    const store = `minors-${crypto.randomUUID()}`;
    // The store exists before the wave is declared, so the wave's home lies in it.
    mkdirSync(join(memoryStoreRoot(), store), { recursive: true });
    const repo = await waveRepo(config, "done", {}, store);
    await appendPlanEvent(store, { kind: "declared", repo, planName: store, branch: "plan", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
    await (await openBrainstorm(repo)).logs.plan.add({ plan_name: store, approved: "no" }, "user");
    const earlier = crypto.randomUUID();
    await createWave(declaration(earlier, { repo, tag: "factory/w0", plan: store, branch: "main-factory-w0", base: git(repo, "rev-parse", "main"), origin: null, createdAt: "2025-01-01T00:00:00.000Z" }));
    await appendWaveEvent(earlier, { kind: "stage", stage: earlierStage, reason: null });
    if (isPointOpen) await appendPoints(store, [{ id: "m1", kind: "minor", state: "open", text: "m1", file: "a.txt", line: 1, waveId: earlier, wave: "factory/w0", task: "a", why: null }]);
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
    return store;
  }

  test("with open minor points it builds again with one closing task whose coder runs as a thread, then passes reviewing with its gates only and merges; a point it did not answer stays open", async () => {
    runners.isolated();
    agents.isolated();
    standInFinalReview();
    const store = await planWave("merged");
    useFakePiModels((await readWave(WAVE())).declaration.repo);
    await runWave(WAVE());
    const wave = (await readWave(WAVE())).fold;
    const stages = (await timeline()).filter((event) => event.kind === "stage").map((event) => event.stage);
    expect(stages).toEqual(["reviewing", "building", "reviewing", "merging", "merged"]);
    expect([wave.reviews.length, wave.minorsTasks]).toEqual([1, [{ key: `minors-${WAVE().slice(0, 8)}`, points: ["m1"], closing: true }]]);
    expect((await planPoints(store)).map((point) => [point.id, point.state])).toEqual([["m1", "open"]]);
    const closingTask = (await listTasks()).find((record) => record.id === wave.tasks.at(-1)!.id)!;
    expect(await sessionThreads({ dir: closingTask.sessionDir, id: closingTask.sessionId })).toHaveLength(1);
  }, 60_000);

  test("a wave whose plan's other wave ends during its suite still builds the closing task", async () => {
    process.env.FACTORY_FAKE_PI_START_END = "done";
    standInFinalReview();
    standInLanding();
    const [started, go] = [join(caseDir, "suite-started"), join(caseDir, "suite-go")];
    const store = await planWave("reviewing", true, `gates: []\nmerge_gates:\n  - ["sh", "-c", "touch ${started}; until test -e ${go}; do sleep 0.05; done"]\n`);
    const run = runWave(WAVE());
    await until(() => existsSync(started));
    const other = (await listWaves({ plan: store })).find((wave) => wave.declaration.id !== WAVE());
    await appendWaveEvent(other!.declaration.id, { kind: "stage", stage: "merged", reason: null });
    writeFileSync(go, "");
    await run;
    const { fold } = await readWave(WAVE());
    expect([fold.stage, fold.reviews.length, fold.minorsTasks.map((task) => task.points)]).toEqual(["merged", 1, [["m1"]]]);
    expect((await planPoints(store)).map((point) => [point.id, point.state])).toEqual([["m1", "open"]]);
  }, 30_000);

  test("a task that passed unreviewed after the closing one gets the final review, once", async () => {
    standInFinalReview();
    standInLanding();
    const repo = await eachWave(["a"], "done");
    waveCommit(repo, "b.txt", "b\n", "feat: add b");
    await doneClosingMinorsTask(repo);
    const record = taskRecord(repo, "conflict-1", 3);
    await writeTask(record);
    setState("conflict-1", "done");
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "conflict-1", title: "fix: conflict", request: "resolve it", after: [], id: record.id }] });
    await appendWaveEvent(WAVE(), { kind: "task", key: "conflict-1", taskId: record.id, sessionId: record.sessionId });
    await appendWaveEvent(WAVE(), { kind: "task_pass", key: "conflict-1", taskId: record.id, round: 1, tree: git(repo, "rev-parse", `${BRANCH}^{tree}`), base: git(repo, "rev-parse", "main") });
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
    await runWave(WAVE());
    const { fold } = await readWave(WAVE());
    expect([fold.stage, fold.reviews.map((review) => review.verdict)]).toEqual(["merged", ["approved"]]);
  }, 30_000);

  test("the closing task holds the medium finding of the final review that approved", async () => {
    process.env.FACTORY_FAKE_PI_START_END = "done";
    const nit: Finding = { id: "f1", file: "x.txt", line: 2, severity: "medium", claim: "a medium nit", failing_scenario: null, fix: null };
    standInFinalReview({ findings: [nit] });
    standInLanding();
    const store = await planWave("merged");
    await runWave(WAVE());
    const reviewMinor = pointId(WAVE(), { task: null, kind: "minor", file: nit.file, line: nit.line, text: nit.claim });
    const { fold } = await readWave(WAVE());
    const closingTask = fold.tasks.find((task) => task.key === `minors-${WAVE().slice(0, 8)}`);
    expect([fold.stage, fold.minorsTasks.map((task) => task.points)]).toEqual(["merged", [["m1", reviewMinor]]]);
    expect(JSON.stringify(closingTask)).toContain(`[${reviewMinor}]`);
    expect((await planPoints(store)).find((point) => point.id === reviewMinor)?.state).toBe("open");
  }, 30_000);

  const mergingCases: [string, WaveStage, boolean][] = [
    ["not the plan's last wave", "building", true],
    ["no open minor point", "merged", false],
  ];
  for (const [name, earlierStage, isPointOpen] of mergingCases) {
    test(`${name}: it goes on to merging without a minors task`, async () => {
      standInFinalReview();
      standInLanding();
      await planWave(earlierStage, isPointOpen);
      await runWave(WAVE());
      const wave = (await readWave(WAVE())).fold;
      expect([wave.stage, wave.reviews.length, wave.minorsTasks]).toEqual(["merged", 1, []]);
    }, 30_000);
  }
});

describe("the review folder is a pi-slot", () => {
  const suiteLog = () => join(caseDir, "suite-runs");
  /** Each suite run as its folder, branch and commit. */
  const suiteRuns = () => readFileSync(suiteLog(), "utf8").trim().split("\n").map((line) => line.split(" "));

  /** A wave about to be reviewed whose suite logs its run. */
  async function reviewingWave(): Promise<string> {
    const repo = await waveRepo(`gates: []\nmerge_gates:\n  - ["sh", "-c", "echo $(pwd) $(git symbolic-ref HEAD) $(git rev-parse HEAD) >> ${suiteLog()}"]\n`);
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
    return repo;
  }

  test("none is held on the wave's central branch while the reviewer runs; the suite then runs in one, on the branch at the reviewed commit", async () => {
    const reviewGate = join(caseDir, "review-gate");
    process.env.FACTORY_FAKE_REVIEW_GATE = reviewGate;
    const repo = await reviewingWave();
    const run = runWave(WAVE());
    await until(() => noted("reviewing").length > 0);
    const headsWhileReviewing = (await waveHeldSlots()).map((dir) => git(dir, "rev-parse", "--abbrev-ref", "HEAD"));
    writeFileSync(reviewGate, "");
    await run;
    expect(headsWhileReviewing).not.toContain(BRANCH);
    const { fold } = await readWave(WAVE());
    expect([fold.stage, fold.reviews.map((review) => review.verdict)]).toEqual(["merged", ["approved"]]);
    const slotDirs = (await lookPiSlots()).slots.map(({ slot }) => slot.dir);
    expect(suiteRuns()).toEqual([[expect.any(String), `refs/heads/${BRANCH}`, fold.reviews[0]!.commit]]);
    expect(slotDirs).toContain(suiteRuns()[0]![0]!);
    expectLandedAsOne(repo, "init");
    expect(await waveHeldSlots()).toEqual([]);
  }, 30_000);

  test("a branch that moved during the review is reviewed again: the suite runs on the new tip only", async () => {
    const repo = await reviewingWave();
    const reviewedTip = git(repo, "rev-parse", BRANCH);
    let movedTip = "";
    standInFinalReview({}, () => {
      if (movedTip !== "") return;
      waveCommit(repo, "d.txt", "d\n", "feat: add d");
      movedTip = git(repo, "rev-parse", BRANCH);
    });
    standInLanding();
    await runWave(WAVE());
    const { fold } = await readWave(WAVE());
    expect([fold.stage, fold.reviews.map((review) => review.commit)]).toEqual(["merged", [reviewedTip, movedTip]]);
    expect(suiteRuns().map(([, , commit]) => commit)).toEqual([movedTip]);
  }, 30_000);
});

/** The log of a wave whose review approved it: the runner resumes at the merge. */
async function approvedForMerge(repo: string): Promise<void> {
  await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
  await approveBranch(repo);
  await appendWaveEvent(WAVE(), { kind: "stage", stage: "merging", reason: null });
}

describe("a wave whose branch solved a conflict with its target by a merge commit", () => {
  /** Merges `main` into the wave's branch, which conflicts on `a.txt`, and commits `solved` as its content. */
  function solveByMerge(repo: string, solved: string): void {
    const work = join(caseDir, "work-merge");
    git(repo, "worktree", "add", "--quiet", work, BRANCH);
    expect(() => git(work, "merge", "--quiet", "main")).toThrow();
    commit(work, "a.txt", solved, "Merge main into the wave");
    git(repo, "worktree", "remove", work);
  }

  /** Runs the wave from its merge, with `approve: approveBranch` from its review; it lands without a conflict event. */
  async function expectLandsWithoutConflict(repo: string, approve: (repo: string) => Promise<void> = approvedForMerge): Promise<void> {
    await approve(repo);
    await runWave(WAVE());
    const { fold, events } = await readWave(WAVE());
    expect([fold.stage, fold.detail, events.filter((event) => event.kind === "conflict")]).toEqual(["merged", null, []]);
  }

  const changedByLanding = (repo: string): string[] => git(repo, "diff", "--name-only", "main^", "main").split("\n");

  for (const isTargetMoved of [false, true]) {
    test(`lands with the solved content when ${isTargetMoved ? "the target moved on another file since" : "the branch holds the target"}`, async () => {
      const repo = await waveRepo();
      waveCommit(repo, "a.txt", "wave's a\n", "feat: change a");
      commit(repo, "a.txt", "main's a\n", "main: change a");
      solveByMerge(repo, "solved a\n");
      if (isTargetMoved) commit(repo, "d.txt", "d\n", "main: add d");
      const target = git(repo, "rev-parse", "main");
      await expectLandsWithoutConflict(repo);
      expect([git(repo, "rev-parse", "main^"), git(repo, "show", "main:a.txt")]).toEqual([target, "solved a"]);
      expect(changedByLanding(repo)).toEqual(["a.txt", "b.txt", "c.txt"]);
    }, 30_000);
  }
});

describe("the change the final review reads", () => {
  /** Commits `files` on a new branch `name` off `main`'s first commit and answers its tip. */
  function sideBranch(repo: string, name: string, files: Record<string, string>): string {
    git(repo, "checkout", "--quiet", "-b", name, git(repo, "rev-list", "--max-parents=0", "main"));
    for (const [file, text] of Object.entries(files)) commit(repo, file, text, `feat: ${name}'s ${file}`);
    git(repo, "checkout", "--quiet", "main");
    return git(repo, "rev-parse", name);
  }

  /** Merges `branch` into the wave's, the conflicting `a.txt` resolved as `resolved`. */
  function mergeIntoWave(repo: string, branch: string, resolved?: string): void {
    const work = join(caseDir, `merge-${branch}`);
    git(repo, "worktree", "add", "--quiet", work, BRANCH);
    if (resolved === undefined) git(work, "merge", "--quiet", "--no-edit", branch);
    else {
      expect(() => git(work, "merge", "--quiet", branch)).toThrow();
      commit(work, "a.txt", resolved, `Merge ${branch}`);
    }
    git(repo, "worktree", "remove", work);
  }

  test("holds neither what an upstream brought nor what a conflict task's commit did, only how the wave resolved them", async () => {
    const repo = await waveRepo();
    const base = git(repo, "rev-parse", "main");
    const upstream = crypto.randomUUID();
    sideBranch(repo, "main-factory-p0", { "p.txt": "upstream\n" });
    await createWave(declaration(upstream, { repo, tag: "factory/p0", plan: null, branch: "main-factory-p0", base, origin: null }));
    await appendWaveEvent(WAVE(), { kind: "update", after: [upstream] });
    await appendWaveEvent(WAVE(), { kind: "start", base });
    mergeIntoWave(repo, "main-factory-p0");
    // As a fix wave takes in the commit of its plan's target: on neither its own target nor a source.
    waveCommit(repo, "a.txt", "wave's a\n", "feat: change a");
    const head = git(repo, "rev-parse", BRANCH);
    const onto = sideBranch(repo, "elsewhere", { "a.txt": "elsewhere's a\n", "e.txt": "elsewhere\n" });
    mergeIntoWave(repo, "elsewhere", "resolved a\n");
    await appendWaveEvent(WAVE(), { kind: "conflict", phase: "sync", key: "b", head, onto, files: ["a.txt"], from: { kind: "target" } });
    // No reviewer judged the conflict's task: the wave gets its final review.
    await appendWaveEvent(WAVE(), { kind: "task_pass", key: "b", taskId: taskRecord(repo, "b", 2).id, round: 1, tree: head, base: head });
    git(repo, "update-ref", "refs/factory/waves/factory-p0", "main-factory-p0");
    git(repo, "merge", "--quiet", "--no-ff", "-m", "feat: p0", "main-factory-p0");
    await appendWaveEvent(upstream, { kind: "merge", from: base, to: git(repo, "rev-parse", "main"), ref: "refs/factory/waves/factory-p0" });
    await appendWaveEvent(upstream, { kind: "stage", stage: "merged", reason: null });

    await runWave(WAVE());
    const diff = readDiffText(noted<{ diff: string }>("reviewed")[0]!.diff);
    expect([...diff.matchAll(/^diff --git a\/(\S+)/gm)].map(([, file]) => file)).toEqual(["a.txt", "b.txt", "c.txt"]);
    expect(diff).toContain("-elsewhere's a");
    expect(diff).toContain("+resolved a");
  }, 30_000);
});

test("a wave is held until its upstream in another plan merged there; without the link it merges, its review showing the upstream's code it holds", async () => {
  const [ownPlan, otherPlan] = ["p", "q"].map((name) => `${name}-${crypto.randomUUID().slice(0, 8)}`) as [string, string];
  for (const name of [ownPlan, otherPlan]) mkdirSync(join(memoryStoreRoot(), "repo", name), { recursive: true });
  const repo = await waveRepo(undefined, "done", {}, `repo/${ownPlan}`);
  await appendPlanEvent(`repo/${ownPlan}`, { kind: "declared", repo, planName: ownPlan, branch: "main", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
  await (await openBrainstorm(repo)).logs.plan.add({ plan_name: ownPlan, approved: "no" }, "user");
  const upstreamGoal = await addGoal(repo, otherPlan);
  const goal = await addGoal(repo, ownPlan, [upstreamGoal]);
  const upstream = await goalWave(repo, otherPlan, "w1", [upstreamGoal], { target: "main" });
  await setBuilt(upstream);
  await appendWaveEvent(WAVE(), { kind: "update", specifications: [goal] });

  const running = runWave(WAVE());
  await until(async () => (await readWave(WAVE())).fold.isBuilt);
  const held = await getWave();
  expect([held.stage, held.after, held.stackedOn]).toEqual(["building", [upstream], [upstream]]);
  expect(held.detail).toContain(otherPlan);
  const { specification } = (await openBrainstorm(repo)).logs;
  await specification.edit(goal, { after: [] }, "user", (await specification.get(goal))!.seq);
  await pokeWave(WAVE());
  await running;

  expect((await getWave()).stage).toBe("merged");
  const diff = readDiffText(noted<{ diff: string }>("reviewed")[0]!.diff);
  expect(diff).toContain(`${otherPlan}-w1.txt`);
}, 60_000);

test("a merge whose earlier landing cannot be looked up does not land a second time and says why; the retry finds that landing", async () => {
  const repo = await waveRepo();
  await approveBranch(repo);
  await runWave(WAVE());
  forgetLanding();
  const landed = git(repo, "rev-parse", "main");
  git(repo, "branch", BRANCH, waveCommitsRef({ id: WAVE(), tag: TAG }));
  // Without its target branch git cannot tell whether the landing reached it.
  git(repo, "branch", "-m", "main", "moved");

  await runWave(WAVE());
  git(repo, "branch", "-m", "moved", "main");

  const blocked = await getWave();
  expect([blocked.stage, blocked.reason, blocked.detail]).toEqual(["blocked", "infra", expect.stringContaining("earlier landing")]);
  expect(git(repo, "rev-parse", "main")).toBe(landed);

  await callAction("waves.retry", { id: WAVE() });
  await until(async () => (await getWave()).stage === "merged", 20_000);
  expect(git(repo, "rev-parse", "main")).toBe(landed);
  expectLandedAsOne(repo, "init");
}, 30_000);

test("a recorded landing commit the repository no longer holds is no earlier landing: the wave lands", async () => {
  const repo = await waveRepo();
  await approveBranch(repo);
  writeFileSync(landingCommitPath(WAVE()), "d".repeat(40));

  await runWave(WAVE());

  expect((await getWave()).stage).toBe("merged");
  expectLandedAsOne(repo, "init");
}, 30_000);

describe("the merge takes the review folder as it is (invariant 2)", () => {
  test("a merge gate that rewrites a tracked file blocks it as dirty: the gated tree is not the one that would merge", async () => {
    const repo = await waveRepo('gates: []\nmerge_gates:\n  - ["sh", "-c", "echo changed > b.txt"]\n');
    await approvedForMerge(repo);
    await runWave(WAVE());
    const wave = await getWave();
    expect([wave.stage, wave.reason, wave.merge, wave.gates.map((gate) => [gate.phase, gate.passed])]).toEqual(["blocked", "dirty", null, [["merge", true]]]);
    expect(git(repo, "log", "--format=%s", "main")).toBe("init");
    expect(git(repo, "rev-parse", `refs/heads/${BRANCH}`)).not.toBe(git(repo, "rev-parse", "main"));
  });

  test("what a merge gate leaves untracked is removed: the target gets the wave's commits only", async () => {
    const repo = await waveRepo('gates: []\nmerge_gates:\n  - ["sh", "-c", "echo x > out.log"]\n');
    await approvedForMerge(repo);
    expect(await runWave(WAVE())).toBe(0);
    expect([(await getWave()).stage, (await getWave()).gates.map((gate) => [gate.phase, gate.passed])]).toEqual(["merged", [["merge", true]]]);
    expectLandedAsOne(repo, "init");
    expect(git(repo, "ls-tree", "-r", "--name-only", "main")).toBe("a.txt\nb.txt\nc.txt\nfactory.yaml");
    expect(await waveHeldSlots()).toEqual([]);
  });

  test("the merge removes the acceptance test files the wave's tasks name; the lasting ones land", async () => {
    const repo = await waveRepo();
    const proof = { file: "proof.test.ts", kind: "acceptance" as const, proves: "the task is done" };
    const tests = [proof];
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "p", title: "feat: Prove", change: "prove", contracts: [], tests, after: [], id: crypto.randomUUID() }] });
    const work = join(caseDir, "work-tests");
    git(repo, "worktree", "add", "--quiet", work, BRANCH);
    commit(work, "proof.test.ts", "proof\n", "test: add proof");
    commit(work, "lasting.test.ts", "lasting\n", "test: add lasting");
    git(repo, "worktree", "remove", work);
    await approvedForMerge(repo);
    await runWave(WAVE());
    expect((await getWave()).stage).toBe("merged");
    const tree = git(repo, "ls-tree", "-r", "--name-only", "main").split("\n");
    expect([tree.includes("lasting.test.ts"), tree.includes("proof.test.ts")]).toEqual([true, false]);
  });
});
