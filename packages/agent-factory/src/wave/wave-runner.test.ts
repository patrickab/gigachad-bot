/**
 * The wave runner over real git repos in a temp dir: the wave's tasks are records whose sessions say `done`, their
 * work commits on the wave's central branch. `runWave` and the approving reviewer run in this process
 * (`in-process-agents-test-kit.ts`); the tests that call `isolated` start real detached runners, whose reviewer is a
 * thread on harness-bridge's fake native Pi.
 */
import { describe, expect, spyOn } from "bun:test";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import * as spawns from "../base/spawn.ts";
import { callAction } from "../core.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { git, noted, until } from "../base/base-test-kit.ts";
import { runnerHolding } from "../task/core-test-kit.ts";
import { liveWaveRunners, pokeWave, waveLockPath, wavePokePath, waveReviewsDir, appendWaveEvent, createWave, readWave, readWaveSyncs } from "./wave-store.ts";
import { listTasks, writeTask } from "../task/tasks.ts";
import { lookWave } from "./wave-views.ts";
import { runWave } from "./wave-runner.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { BRANCH, caseDir, commit, declaration, expectLandedAsOne, getWave, holding, keepTaskRunners, waveHeldSlots, setState, taskId, taskRecord, timeline, useWaveFixture, WAVE, waveCommit, waveRepo, seedAgentRecord } from "./wave-test-kit.ts";
import { TIERS, type WaveView } from "../answers.ts";
import { busyUntilAborted, callServerTool, fakePiPrompt, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { NO_USAGE } from "../base/util.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";

/** A model the fake Pi harness offers. */
const FAKE_PI_MODEL_ID = "fake/echo";

const agents = useInProcessAgents();
const runners = useInProcessRunners();
const test = useWaveFixture();

// Reviews wait for a file, not on a sleep: an agent's process may keep the environment it started with, so a later
// review would still see a sleep the test has since removed.
const reviewGate = () => join(caseDir, "review-gate");
const holdReviews = () => (process.env.FAKE_REVIEW_GATE = reviewGate());
const openReviews = () => writeFileSync(reviewGate(), "");

describe("the wave runner", () => {

  test("waves.add moves a rejected wave again and pokes the runner", async () => {
    await waveRepo();
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "blocked", reason: "rejected" });
    // A live runner holds the wave (this process): the poke leaves its marker and starts none.
    await holding(async () => {
      const added = ((await callAction("waves.add", { id: WAVE(), tasks: [{ key: "fix", title: "feat: Fix b", request: "fix b", after: ["a"] }] })) as { wave: WaveView }).wave;
      expect([added.stage, added.counts]).toEqual(["building", { total: 3, done: 2 }]);
      expect(existsSync(wavePokePath(WAVE()))).toBe(true);
      expect(await liveWaveRunners(WAVE())).toEqual([]);
    });
  });

  test("a poke during a run does not start a second runner; the running one is the wave's view", async () => {
    runners.isolated();
    // A task still runs: the runner waits for it and lives.
    await waveRepo(undefined, "running");
    await keepTaskRunners();
    expect(await pokeWave(WAVE())).toBe(true);
    await until(async () => (await liveWaveRunners(WAVE())).length === 1);
    expect(await pokeWave(WAVE())).toBe(false);
    expect(await pokeWave(WAVE())).toBe(false);
    // The runner saw the pokes: their marker is gone, and it is still the only one.
    await until(() => !existsSync(wavePokePath(WAVE())));
    expect(await liveWaveRunners(WAVE())).toHaveLength(1);
    expect([(await getWave()).running, (await getWave()).interrupted]).toEqual([true, false]);
  });

});

describe("a moved repository target", () => {
  const ORIGIN = "origin-session";

  /** A building wave of session `ORIGIN` whose one task still runs. */
  const waveOfOrigin = async (): Promise<string> => {
    const repo = join(caseDir, "repo");
    mkdirSync(repo);
    git(repo, "init", "--quiet", "-b", "main");
    const base = commit(repo, "factory.yaml", "gates: []\n", "init");
    git(repo, "branch", BRANCH);
    const record = taskRecord(repo, "a", 1);
    git(repo, "branch", record.branch);
    await createWave(declaration(WAVE(), { repo, plan: null, branch: BRANCH, target: "main", base, origin: ORIGIN }));
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "a", title: "feat: Task a", request: "do a", after: [], id: record.id, files: ["shared.txt"] }] });
    await writeTask(record);
    setState("a", "running");
    await appendWaveEvent(WAVE(), { kind: "task", key: "a", taskId: record.id, sessionId: record.sessionId });
    await keepTaskRunners();
    return repo;
  };

  /** The second look starts only once the first one ended. */
  const lookTwice = async (): Promise<void> => {
    for (let look = 0; look < 2; look++) {
      await pokeWave(WAVE());
      await until(() => !existsSync(wavePokePath(WAVE())));
    }
  };

  test("is reported through the shared trigger with the wave's origin, and not again while nothing changed", async () => {
    const repo = await waveOfOrigin();
    // The kit's own stand-in, which runs the sync in this process.
    const spawned = spyOn(spawns, "spawnDetached");
    const reports = () => spawned.mock.calls.map(([argv]) => argv.slice(1)).filter(([entry]) => basename(entry) === "target-moved-runner.ts").map(([, ...args]) => args);
    const report = [repo, "main", ORIGIN];

    await pokeWave(WAVE());
    await until(() => reports().length > 0);
    await lookTwice();
    expect(reports()).toEqual([report]);

    const moved = commit(repo, "moved.txt", "moved\n", "feat: a commit made outside the factory");
    await lookTwice();
    await until(() => git(repo, "rev-parse", BRANCH) === moved);
    // The sync moved the wave's own branch, which one more report covers.
    await lookTwice();
    const settled = reports();
    await lookTwice();
    expect(reports()).toEqual(settled);
    expect(settled).toEqual([report, report, report]);
  }, 30_000);

  test("a task's merge into the wave's branch alone tells the orchestrator once which sibling tasks it affects", async () => {
    const repo = await waveOfOrigin();
    await lookTwice();
    waveCommit(repo, "shared.txt", "merged\n", "feat: the merged task's change");

    await lookTwice();
    await until(async () => (await readWaveSyncs(WAVE())).length > 0);
    await lookTwice();

    const syncs = await readWaveSyncs(WAVE());
    expect(syncs.map(({ commit }) => commit)).toEqual([git(repo, "rev-parse", BRANCH)]);
    expect(syncs[0].message).toContain("- a: shared.txt");
  }, 30_000);
});

describe("a wave never waits silently (invariant 8)", () => {
  test("waves.add while it reviews kills the review at once: the runner loses its stage change, releases the review folder, builds on", async () => {
    const repo = await waveRepo();
    // A record of the added task already exists (as a crashed launch would leave it): the runner adopts it, so nothing launches.
    const record = taskRecord(repo, "x", 3);
    await writeTask(record);
    setState("x", "done");
    holdReviews();
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
    const run = runWave(WAVE());
    await until(() => noted("reviewing").length > 0);
    // The added task's id is the record's, as the launch that crashed took it.
    const uuid = spyOn(crypto, "randomUUID").mockReturnValue(record.id as ReturnType<typeof crypto.randomUUID>);
    await callAction("waves.add", { id: WAVE(), tasks: [{ key: "x", title: "feat: Fix b", request: "fix b", after: ["a"] }] });
    uuid.mockRestore();
    await until(async () => (await timeline()).some((event) => event.kind === "task" && event.key === "x"), 10_000);
    // The next review, which starts once the killed one ended, answers.
    await until(() => noted("reviewing").length === 2);
    openReviews();
    expect(await run).toBe(0);
    // The killed review recorded no verdict: one review, of the wave with the added task.
    expect((await getWave()).reviews).toHaveLength(1);
    expect((await timeline()).find((event) => event.kind === "task" && event.key === "x")?.taskId).toBe(record.id);
    expect(await waveHeldSlots()).toEqual([]);
    expectLandedAsOne(repo, "init");
  }, 30_000);
});

describe("a final wave whose plan has no record in the brainstorm", () => {
  test("notes the supervisor once that the plan cannot land, and its runner ends", async () => {
    process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
    const store = "repo/p";
    const repo = await waveRepo(undefined, "done", {}, store);
    await openBrainstorm(repo);
    await appendPlanEvent(store, { kind: "declared", repo, planName: "p", branch: "plan", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "merged", reason: null });

    for (let run = 1; run <= 2; run++) expect(await runWave(WAVE())).toBe(0);

    const { events } = await readWave(WAVE());
    const failures = events.flatMap((event) => (event.kind === "note" && event.by === "plan_failed" ? [event.text] : []));
    expect(failures).toEqual([expect.stringContaining("has no plan record p")]);
  }, 30_000);
});

describe("a runner stopped from outside", () => {
  test("SIGTERM while it reviews leaves the wave interrupted, not blocked: nothing recorded, the review folder released; a resume reviews again", async () => {
    runners.isolated();
    agents.isolated();
    const models = Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID]));
    const repo = await waveRepo(undefined, "done", { models });
    // The reviewer's thread gets the wave's request in its prompt, which scripts its turn.
    const askReviewer = (...steps: string[]) => appendWaveEvent(WAVE(), { kind: "update", request: fakePiPrompt(...steps) });
    const reviewStarted = join(caseDir, "review-started");
    await askReviewer(writeFileToolCall(reviewStarted, ""), busyUntilAborted());
    await appendWaveEvent(WAVE(), { kind: "stage", stage: "reviewing", reason: null });
    expect(await pokeWave(WAVE())).toBe(true);
    await until(() => existsSync(reviewStarted));
    const [pid] = await liveWaveRunners(WAVE());
    process.kill(pid, "SIGTERM");
    await until(async () => (await liveWaveRunners(WAVE())).length === 0);
    const wave = await getWave();
    expect([wave.stage, wave.reason, wave.interrupted, wave.reviews, wave.actions.includes("waves.retry")]).toEqual(["reviewing", null, true, [], true]);
    expect(await waveHeldSlots()).toEqual([]);
    await askReviewer(callServerTool("factory", "submit_verdict", { findings: [] }));
    expect(await runWave(WAVE())).toBe(0);
    expect((await getWave()).stage).toBe("merged");
    expectLandedAsOne(repo, "init");
  }, 30_000);
});

describe("a task after one that passed its review", () => {
  /** a rests `reviewing`, approved with a reviewed tree that adds `stacked.txt` to the wave's tip; c after a is declared, not started. */
  const approvedA = async (): Promise<string> => {
    const repo = await waveRepo(undefined, "reviewing");
    const base = git(repo, "rev-parse", BRANCH);
    const work = join(caseDir, "work-reviewed");
    git(repo, "worktree", "add", "--quiet", "--detach", work, BRANCH);
    commit(work, "stacked.txt", "a's\n", "feat: a's change");
    const tree = git(work, "rev-parse", "HEAD^{tree}");
    git(repo, "worktree", "remove", "--force", work);
    const aId = (await getWave()).tasks.find((task) => task.key === "a")?.id as string;
    await appendWaveEvent(WAVE(), { kind: "task_review", key: "a", taskId: aId, round: 1, tree, base, change: "c", contracts: null, sessionId: null, agent: { tier: "small", model: "test/reviewer", thinking: null }, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 0 });
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "c", title: "feat: Task c", request: "do c", after: ["a"], id: crypto.randomUUID() }] });
    return repo;
  };
  const startStep = () => holding(() => startWaveTasks(WAVE()));

  test("starts on a stack commit of a's reviewed change; the wave's central branch stays", async () => {
    const repo = await approvedA();
    const tip = git(repo, "rev-parse", BRANCH);
    expect(await startStep()).toEqual(["c"]);
    const cId = (await getWave()).tasks.find((task) => task.key === "c")?.id;
    const record = (await listTasks()).find((candidate) => candidate.id === cId);
    const stack = git(repo, "log", "--format=%H %s", record?.branch as string).split("\n").find((line) => line.includes("factory: stack"))?.split(" ")[0] as string;
    expect(git(repo, "rev-parse", `${stack}^`)).toBe(tip);
    expect(git(repo, "show", `${stack}:stacked.txt`)).toBe("a's");
    expect(git(repo, "rev-parse", BRANCH)).toBe(tip);
    expect((await getWave()).tasks.find((task) => task.key === "a")?.state).toBe("reviewing");
  }, 30_000);

  test("stays pending while a's change conflicts with the wave's central branch", async () => {
    const repo = await approvedA();
    const work = join(caseDir, "work-extra");
    git(repo, "worktree", "add", "--quiet", work, BRANCH);
    commit(work, "stacked.txt", "wave's\n", "feat: wave's change");
    git(repo, "worktree", "remove", work);
    expect(await startStep()).toEqual([]);
    const wave = await getWave();
    expect([wave.stage, wave.tasks.find((task) => task.key === "c")?.state]).toEqual(["building", "pending"]);
    expect((await timeline()).some((event) => event.kind === "task" && event.key === "c")).toBe(false);
  }, 30_000);
});

describe("the wave's view", () => {
  const stacks = async () => Object.fromEntries((await getWave()).tasks.map((task) => [task.key, task.stackedOn]));
  /** a and b after a started, c after b declared. */
  const chainWave = async (): Promise<string> => {
    const repo = await waveRepo(undefined, "reviewing");
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "c", title: "feat: Task c", request: "do c", after: ["b"], id: taskId(3) }] });
    return repo;
  };
  const startC = async (repo: string) => {
    const record = taskRecord(repo, "c", 3);
    await writeTask(record);
    setState("c", "running");
    await appendWaveEvent(WAVE(), { kind: "task", key: "c", taskId: record.id, sessionId: record.sessionId });
  };

  test("names what a started task is stacked on, predecessors first", async () => {
    const repo = await chainWave();
    setState("a", "merging");
    expect(await stacks()).toEqual({ a: [], b: ["a"], c: [] });
    setState("b", "cancelled");
    await startC(repo);
    expect(await stacks()).toEqual({ a: [], b: [], c: ["a", "b"] });
    setState("b", "reviewing");
    setState("a", "done");
    expect(await stacks()).toEqual({ a: [], b: [], c: ["b"] });
  });

  /** b rests `reviewing` after a merging a; the reviewer's session was written after b came to rest. */
  const reviewerLook = async (isVerdictRecorded: boolean) => {
    await waveRepo(undefined, "reviewing");
    setState("a", "merging");
    const bId = (await getWave()).tasks.find((task) => task.key === "b")?.id as string;
    if (isVerdictRecorded) await appendWaveEvent(WAVE(), { kind: "task_review", key: "b", taskId: bId, round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: null, agent: { tier: "small", model: "test/reviewer", thinking: null }, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 0 });
    mkdirSync(waveReviewsDir(WAVE()), { recursive: true });
    writeFileSync(join(waveReviewsDir(WAVE()), "0_reviewer.jsonl"), "{}\n");
    await seedAgentRecord(`reviewer:${WAVE()}`, "reviewer", { kind: "wave", id: WAVE() }, { dir: waveReviewsDir(WAVE()), id: "reviewer" });
    const end = join(caseDir, "runner-end");
    const runner = await runnerHolding(waveLockPath(WAVE()), WAVE(), { ...process.env, FAKE_RUNNER_END: end });
    try {
      await until(async () => (await liveWaveRunners(WAVE())).length === 1);
      const wave = await getWave();
      expect(wave.stage).toBe("building");
      const reviewer = (await lookWave(WAVE())).agents.find((agent) => agent.type === "reviewer");
      return { silentSince: wave.silentSince, isReviewerActive: reviewer?.active, reviewerSessionIds: reviewer?.sessionIds };
    } finally {
      writeFileSync(end, "");
      await runner.exited;
    }
  };

  const reviewerCases: [name: string, isVerdictRecorded: boolean][] = [
    ["whose verdict is recorded is neither silent nor active", true],
    ["whose verdict is awaited is silent, and active from its launch, before it has written", false],
  ];
  for (const [name, isVerdictRecorded] of reviewerCases) {
    test(`of a building wave whose runner's lock is held: a reviewer ${name}; it names its session`, async () => {
      const { silentSince, isReviewerActive, reviewerSessionIds } = await reviewerLook(isVerdictRecorded);
      expect([silentSince === null, isReviewerActive, reviewerSessionIds]).toEqual([isVerdictRecorded, !isVerdictRecorded, ["reviewer"]]);
    });
  }
});
