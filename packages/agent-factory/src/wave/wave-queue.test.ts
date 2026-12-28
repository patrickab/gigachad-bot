/** Waves that wait for waves (`wave-queue.ts`): queued, started on built ones also of other plans, behind a cancelled one, their sources and their branches, over the fixture of `core-test-kit.ts`. */
import { describe, expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { caseTests, expectError, git, until } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, recordById, spec, taskEntry, taskOf, useCoreFixture, waveId } from "../task/core-test-kit.ts";
import { getWave, registeredRepo, startWave } from "../actions/actions-test-kit.ts";
import { lockHeld } from "../base/lock.ts";
import { pokeWave, waveLockPath, appendWaveEvent, createWave, readWave } from "./wave-store.ts";
import { startQueuedWave, waveSources } from "./wave-queue.ts";
import { waveUpstreams } from "./wave-links.ts";
import { addGoal, beforePlanRecordsLock, editGoal, goalWave, setBuilt } from "./wave-test-kit.ts";
import { declareWave } from "./wave-declare.ts";
import { syncSources } from "./wave-sync.ts";
import { proofsOfCommit, proofView } from "../central-worktree/central.ts";
import { recordProof } from "../central-worktree/central-test-kit.ts";
import { openBrainstorm, withPlanRecordsLock } from "../plan/brainstorm.ts";
import { createPlanStore, WAVE_PLAN_STEPS } from "../plan/plan-store.ts";
import type { WaveReason, WaveView } from "../answers.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { useFakePiModels, useInProcessAgents } from "./in-process-agents-test-kit.ts";

const agents = useInProcessAgents();
const runners = useInProcessRunners();
useCoreFixture();

const test = caseTests();

/** A look of the queued wave's runner at its upstreams; whether it moved on. */
async function startQueued(id: string): Promise<boolean> {
  const { fold } = await readWave(id);
  return startQueuedWave(fold, await waveUpstreams(fold), async () => false);
}

/** A look of the started wave's runner at its sources. */
async function takeSources(id: string): Promise<void> {
  const { fold } = await readWave(id);
  await syncSources(fold, await waveUpstreams(fold), process.env);
}

describe("a wave of a goal that links to a goal of another plan", () => {
  test("stays queued while the goal has no wave or one not built, then starts on its built code, its base proven", async () => {
    const repo = await registeredRepo();
    writeFileSync(join(repo, "factory.yaml"), 'gates: []\nmerge_gates:\n  - ["true"]\n');
    git(repo, "commit", "--quiet", "-am", "chore: gates");
    const plan = await createPlanStore(repo, "p", repo, undefined);
    await createPlanStore(repo, "q", repo, undefined);
    await (await openBrainstorm(repo)).logs.plan.add({ plan_name: "p", approved: "no" }, "user");
    const upstreamGoal = await addGoal(repo, "q");
    const goal = await addGoal(repo, "p", [upstreamGoal]);
    const input = { repo, plan: plan.plan, tag: "p/w1", title: "feat: w1", request: "r", tasks: [spec("a")], specifications: [goal] };
    const { id } = (await declareWave(input, { cwd: undefined, env: undefined, origin: "session-0" }, WAVE_PLAN_STEPS)).wave;
    const restsQueued = async () => {
      await pokeWave(id);
      await until(async () => !(await lockHeld(waveLockPath(id))), 40_000);
      const { stage, after, interrupted, stuck } = await getWave(id);
      return { stage, after, interrupted, stuck };
    };
    expect(await restsQueued()).toEqual({ stage: "queued", after: [], interrupted: false, stuck: false });
    const upstream = await goalWave(repo, "q", "w1", [upstreamGoal]);
    expect(await restsQueued()).toEqual({ stage: "queued", after: [upstream], interrupted: false, stuck: false });

    await setBuilt(upstream);
    await pokeWave(upstream);
    await until(async () => taskOf(await getWave(id), "a").taskId !== null, 40_000);
    const { fold } = await readWave(id);
    const proof = await proofView(fold.proof!);
    expect([fold.base, proof.commit, proof.state]).toEqual([git(repo, "rev-parse", "p"), fold.base, "passed"]);
    const record = await recordById(taskOf(await getWave(id), "a").taskId);
    expect(git(repo, "show", `${record.branch}:q-w1.txt`)).toBe("work");
  }, 60_000);

  test("waits for the merge of one in another repository, whose branch is no source", async () => {
    const repo = await registeredRepo();
    const other = makeRepo(true, "other");
    await createPlanStore(repo, "p", repo, undefined);
    await createPlanStore(other, "q", repo, undefined);
    const upstreamGoal = await addGoal(repo, "q", [], other);
    const id = await goalWave(repo, "p", "w1", [await addGoal(repo, "p", [upstreamGoal])], { isQueued: true });
    const upstream = await goalWave(other, "q", "w1", [upstreamGoal]);
    await setBuilt(upstream);
    expect(await startQueued(id)).toBe(false);
    await appendWaveEvent(upstream, { kind: "stage", stage: "merged", reason: null });
    expect(await startQueued(id)).toBe(true);
    const { fold } = await readWave(id);
    expect([fold.stage, await waveSources(fold)]).toEqual(["building", []]);
  });
});

describe("a queued wave of a goal that changes between its runner's look and its start", () => {
  /** A queued wave free to start, of a goal of plan `p`, and a goal of plan `q` whose wave is not built. */
  async function freeWave(): Promise<{ repo: string; id: string; goal: string; openGoal: string }> {
    const repo = await registeredRepo();
    await createPlanStore(repo, "p", repo, undefined);
    await createPlanStore(repo, "q", repo, undefined);
    const goal = await addGoal(repo, "p");
    const openGoal = await addGoal(repo, "q");
    await goalWave(repo, "q", "w1", [openGoal]);
    return { repo, goal, openGoal, id: await goalWave(repo, "p", "w1", [goal], { isQueued: true }) };
  }

  const changes: [string, (world: { repo: string; goal: string; openGoal: string }) => Promise<void>, WaveView["stage"]][] = [
    ["starts when nothing changed", async () => {}, "building"],
    ["stays queued when the goal was moved to another plan", ({ repo, goal }) => editGoal(repo, goal, { plan_name: "q" }), "queued"],
    ["stays queued when the goal got a link that holds it", ({ repo, goal, openGoal }) => editGoal(repo, goal, { after: [openGoal] }), "queued"],
  ];
  for (const [title, change, stage] of changes) {
    test(title, async () => {
      const world = await freeWave();
      const asked = beforePlanRecordsLock(() => change(world));
      try {
        expect(await startQueued(world.id)).toBe(stage !== "queued");
      } finally {
        asked.restore();
      }
      expect((await readWave(world.id)).fold.stage).toBe(stage);
    });
  }

  test("whose goal was purged is not interrupted and names the goal", async () => {
    const { repo, id, goal } = await freeWave();
    await (await openBrainstorm(repo)).logs.specification.perform("user", "purge", { id: goal }, "user");
    const { interrupted, detail } = await getWave(id);
    expect(interrupted).toBe(false);
    expect(detail).toContain(goal);
  });

  test("ends its wait for a held lock on the stop of its runner, still queued", async () => {
    const { repo, id } = await freeWave();
    const { fold } = await readWave(id);
    const upstreams = await waveUpstreams(fold);
    const stop = new AbortController();
    const asked = beforePlanRecordsLock(async () => void setImmediate(() => stop.abort()));
    let hold!: () => void;
    const held = new Promise<void>((resolve) => { hold = resolve; });
    let letGo!: () => void;
    const holder = withPlanRecordsLock(repo, () => new Promise<void>((resolve) => { letGo = resolve; hold(); }));
    try {
      await held;
      await expect(startQueuedWave(fold, upstreams, async () => false, stop.signal)).rejects.toMatchObject({ code: "busy" });
    } finally {
      letGo();
      await holder;
      asked.restore();
    }
    const after = await readWave(id);
    expect([after.fold.stage, after.events]).toEqual(["queued", []]);
  });
});

describe("waves", () => {
  describe("a wave that waits for waves (after)", () => {
    const WAVE_N = (n: number) => waveId(5, n);

    /** A wave written directly on `repo` with its branch holding one commit (`<n>.txt`), resting `stage`. */
    async function predecessor(repo: string, tag: string, n: number, reason: WaveReason = "rejected"): Promise<string> {
      const id = WAVE_N(n);
      const branch = `main-${tag.replaceAll("/", "-")}`;
      const base = git(repo, "rev-parse", "main");
      git(repo, "checkout", "--quiet", "-b", branch);
      writeFileSync(join(repo, `${n}.txt`), `${n}\n`);
      git(repo, "add", "-A");
      git(repo, "commit", "--quiet", "-m", `feat: ${n}`);
      git(repo, "checkout", "--quiet", "main");
      await createWave({ id, repo, tag, plan: null, title: `feat: wave ${tag}`, request: "r", branch, target: "main", base, origin: null, createdAt: `2026-01-0${n}T00:00:00.000Z`, overrides: {} });
      await appendWaveEvent(id, { kind: "stage", stage: "blocked", reason });
      return id;
    }

    /** The predecessor reaches main and is merged; the poke runs its runner, which pokes the queued waves after it. */
    async function merge(repo: string, id: string): Promise<void> {
      const { declaration } = await readWave(id);
      git(repo, "merge", "--quiet", "--no-edit", declaration.branch);
      await appendWaveEvent(id, { kind: "stage", stage: "merged", reason: null });
      await pokeWave(id);
      await until(async () => !(await lockHeld(waveLockPath(id))), 40_000);
    }

    const restsQueued = async (id: string) => {
      await until(async () => !(await lockHeld(waveLockPath(id))), 40_000);
      return getWave(id);
    };

    test("queued until its one predecessor merged, then its branch moves to the target's tip with that code and its tasks start", async () => {
      runners.isolated();
      agents.isolated();
      const repo = await registeredRepo();
      useFakePiModels(repo);
      const p1 = await predecessor(repo, "factory/p1", 1);
      const queued = await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      expect(queued).toMatchObject({ stage: "queued", branch: "main-factory-w3", after: [p1] });
      expect(queued.detail).toContain("factory/p1");
      expect((await readWave(queued.id)).declaration.after).toEqual([p1]);
      const waiting = await restsQueued(queued.id);
      expect([waiting.stage, waiting.interrupted, waiting.actions]).toEqual(["queued", false, ["waves.add", "waves.cancel", "waves.remove"]]);
      expect(taskOf(waiting, "a").taskId).toBeNull();
      // The predecessor: not removable while a queued wave waits for it.
      expect((await getWave(p1)).actions).not.toContain("waves.remove");
      await expectError(callAction("waves.remove", { id: p1 }), "refused");
      await merge(repo, p1);
      await until(async () => taskOf(await getWave(queued.id), "a").taskId !== null, 40_000);
      const started = await getWave(queued.id);
      const main = git(repo, "rev-parse", "main");
      const file = await readWave(queued.id);
      expect([started.stage, started.branch, file.fold.base]).toEqual(["building", "main-factory-w3", main]);
      expect(git(repo, "rev-parse", "refs/heads/main-factory-w3")).toBe(main);
      expect(git(repo, "show", "main-factory-w3:1.txt")).toBe("1");
      const record = await recordById(taskOf(started, "a").taskId);
      expect(git(repo, "show", `${record.branch}:1.txt`)).toBe("1");
    }, 40_000);

    test("started on a tip recorded red it blocks at once naming that failure, without a second proof", async () => {
      const repo = await registeredRepo();
      writeFileSync(join(repo, "factory.yaml"), 'gates: []\nmerge_gates:\n  - ["true"]\n');
      git(repo, "commit", "--quiet", "-am", "chore: gates");
      const p1 = await predecessor(repo, "factory/p1", 1);
      const queued = await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      await restsQueued(queued.id);
      const red = await recordProof(repo, git(repo, "rev-parse", "main"), "gate");
      await build(p1);

      expect(await startQueued(queued.id)).toBe(true);
      const { fold } = await readWave(queued.id);
      expect([fold.stage, fold.reason, fold.proof, fold.tasks[0].started]).toEqual(["blocked", "gates", red, false]);
      expect(fold.detail).toContain("recorded failure");
      expect(await proofsOfCommit(repo, fold.base)).toHaveLength(1);
    });

    /** The predecessor is built, by a `built` event; it rests blocked after it, as a rejected wave does. */
    const build = (id: string) => appendWaveEvent(id, { kind: "stage", stage: "blocked", reason: "rejected", built: true });

    /** The predecessor lands as a wave does: on `main` as a merge commit, or as an earlier release did, squashed. Its ref keeps its last commit, its branch is gone. */
    async function land(repo: string, id: string, form: "merge-commit" | "squashed"): Promise<string> {
      const { branch, tag } = (await readWave(id)).declaration;
      const ref = `refs/factory/waves/${tag.replaceAll("/", "-")}`;
      const from = git(repo, "rev-parse", "main");
      git(repo, "update-ref", ref, branch);
      git(repo, "merge", "--quiet", form === "squashed" ? "--squash" : "--no-ff", ...(form === "squashed" ? [] : ["-m", tag]), branch);
      if (form === "squashed") git(repo, "commit", "--quiet", "-m", tag);
      git(repo, "branch", "-D", branch);
      await appendWaveEvent(id, { kind: "merge", from, to: git(repo, "rev-parse", "main"), ref });
      await appendWaveEvent(id, { kind: "stage", stage: "merged", reason: null });
      return ref;
    }

    test("it starts on the target's tip once its predecessor is built, whose branch comes in as a source; stackedOn names it until it merged", async () => {
      const repo = await registeredRepo();
      const p1 = await predecessor(repo, "factory/p1", 1);
      const p1Tip = git(repo, "rev-parse", "main-factory-p1");
      await build(p1);
      const declared = await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      await until(async () => taskOf(await getWave(declared.id), "a").taskId !== null, 40_000);
      expect((await readWave(declared.id)).fold.base).toBe(git(repo, "rev-parse", "main"));
      const record = await recordById(taskOf(await getWave(declared.id), "a").taskId);
      expect(git(repo, "merge-base", record.branch, p1Tip)).toBe(p1Tip);
      const sources = async () => waveSources((await readWave(declared.id)).fold);
      expect(await sources()).toEqual([{ id: p1, label: "wave factory/p1", ref: "refs/heads/main-factory-p1" }]);
      expect((await getWave(declared.id)).stackedOn).toEqual([p1]);
      await expectError(callAction("waves.remove", { id: p1 }), "refused");
      const ref = await land(repo, p1, "merge-commit");
      expect(await sources()).toEqual([{ id: p1, label: "wave factory/p1", ref }]);
      expect((await getWave(declared.id)).stackedOn).toEqual([]);
    }, 40_000);

    test("a changed after cuts its branch anew once upstreams were merged into it, but not over a commit of its own", async () => {
      const repo = await registeredRepo();
      const [p1, p2] = [await predecessor(repo, "factory/p1", 1), await predecessor(repo, "factory/p2", 2)];
      for (const id of [p1, p2]) await build(id);
      const id = WAVE_N(9);
      const branch = "main-factory-w3";
      git(repo, "branch", branch);
      await createWave({ id, repo, tag: "factory/w3", plan: null, title: "feat: w3", request: "r", branch, target: "main", base: git(repo, "rev-parse", "main"), after: [p1, p2], origin: null, createdAt: "2026-01-09T00:00:00.000Z", overrides: {} });
      expect(await startQueued(id)).toBe(true);
      await takeSources(id);
      // A merge of both, on neither's branch.
      expect(git(repo, "rev-list", "--merges", "--count", `main..${branch}`)).toBe("1");

      const reorder = async (after: string[]) => {
        await appendWaveEvent(id, { kind: "update", after });
        expect(await startQueued(id)).toBe(true);
        return (await readWave(id)).fold.stage;
      };
      expect(await reorder([p2])).toBe("building");
      expect(git(repo, "rev-parse", branch)).toBe(git(repo, "rev-parse", "main"));

      await takeSources(id);
      const own = git(repo, "commit-tree", `${branch}^{tree}`, "-p", branch, "-m", "feat: its own");
      git(repo, "branch", "--force", branch, own);
      expect(await reorder([])).toBe("blocked");
      expect(git(repo, "rev-parse", branch)).toBe(own);
    });

    test("after a wave in review that never said it is built it waits for the merge and, landed squashed, never lists it", async () => {
      const repo = await registeredRepo();
      const p1 = await predecessor(repo, "factory/p1", 1);
      await appendWaveEvent(p1, { kind: "stage", stage: "reviewing", reason: null });
      const id = WAVE_N(9);
      git(repo, "branch", "main-factory-w3");
      await createWave({ id, repo, tag: "factory/w3", plan: null, title: "feat: w3", request: "r", branch: "main-factory-w3", target: "main", base: git(repo, "rev-parse", "main"), after: [p1], origin: null, createdAt: "2026-01-09T00:00:00.000Z", overrides: {} });
      expect(await startQueued(id)).toBe(false);
      await land(repo, p1, "squashed");
      expect(await startQueued(id)).toBe(true);
      const { fold } = await readWave(id);
      expect([fold.stage, fold.base, await waveSources(fold)]).toEqual(["building", git(repo, "rev-parse", "main"), []]);
    });

    test("one that an earlier release started on a stack commit lists no sources, nor one whose predecessor's ref is gone", async () => {
      const repo = await registeredRepo();
      const p1 = await predecessor(repo, "factory/p1", 1);
      await build(p1);
      const id = WAVE_N(9);
      const main = git(repo, "rev-parse", "main");
      const stack = git(repo, "commit-tree", "main-factory-p1^{tree}", "-p", main, "-m", "factory: stack");
      git(repo, "branch", "main-factory-w3", stack);
      await createWave({ id, repo, tag: "factory/w3", plan: null, title: "feat: w3", request: "r", branch: "main-factory-w3", target: "main", base: main, after: [p1], origin: null, createdAt: "2026-01-09T00:00:00.000Z", overrides: {} });
      const { fold } = await readWave(id);
      expect(await waveSources(fold)).toHaveLength(1);
      expect(await waveSources({ ...fold, base: stack })).toEqual([]);
      git(repo, "branch", "-D", "main-factory-p1");
      expect(await waveSources(fold)).toEqual([]);
    });

    test("a rejected predecessor keeps it queued (waves.add takes tasks and keeps it so); so does a cancelled one, told once", async () => {
      const repo = await registeredRepo();
      const p1 = await predecessor(repo, "factory/p1", 1);
      const queued = await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      await restsQueued(queued.id);
      const added = ((await callAction("waves.add", { id: queued.id, tasks: [spec("b", ["a"])] })) as { wave: WaveView }).wave;
      expect([added.stage, added.tasks.map((task) => task.key)]).toEqual(["queued", ["a", "b"]]);
      const still = await restsQueued(queued.id);
      expect([still.stage, still.tasks.every((task) => task.taskId === null)]).toEqual(["queued", true]);
      expect((await callAction("tasks.wait", { wave: queued.id, timeoutMs: 1000 })) as { attention: string[] }).toMatchObject({ attention: [] });
      await callAction("waves.cancel", { id: p1 });
      const waiting = await getWave(queued.id);
      expect([waiting.stage, waiting.stuck, waiting.attention]).toEqual(["queued", false, false]);
      expect((await readWave(queued.id)).events.at(-1)).toMatchObject({ kind: "note", by: "upstream" });
      // Recorded once: a poke of the queued wave records nothing more.
      const recorded = (await readWave(queued.id)).events.length;
      await pokeWave(queued.id);
      await restsQueued(queued.id);
      expect((await readWave(queued.id)).events).toHaveLength(recorded);
      // A cancelled wave is no name for a new one; the queued one is cancelled and removed (its branch too), then the named one.
      await expectError(startWave(repo, [spec("x")], { tag: "factory/w4", after: [p1] }), "invalid");
      await expectError(callAction("waves.remove", { id: p1 }), "refused");
      expect((await callAction("waves.cancel", { id: queued.id })) as { wave: WaveView }).toMatchObject({ wave: { stage: "cancelled" } });
      expect(await callAction("waves.remove", { id: queued.id })).toEqual({ removed: queued.id });
      expect(git(repo, "branch", "--list", "main-factory-w3")).toBe("");
      expect(await callAction("waves.remove", { id: p1 })).toEqual({ removed: p1 });
    }, 40_000);

    test("waves.remove of a wave that never started keeps its branch when it holds commits the target lacks", async () => {
      const repo = await registeredRepo();
      await predecessor(repo, "factory/p1", 1);
      const queued = await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      git(repo, "worktree", "add", "--quiet", join(caseDir, "w3"), "main-factory-w3");
      writeFileSync(join(caseDir, "w3", "mine.txt"), "mine\n");
      git(join(caseDir, "w3"), "add", "-A");
      git(join(caseDir, "w3"), "commit", "--quiet", "-m", "mine");
      git(repo, "worktree", "remove", join(caseDir, "w3"));
      const tip = git(repo, "rev-parse", "main-factory-w3");
      await callAction("waves.cancel", { id: queued.id });
      expect(await callAction("waves.remove", { id: queued.id })).toEqual({ removed: queued.id });
      expect(git(repo, "rev-parse", "main-factory-w3")).toBe(tip);
    });

    const listedWaves = async (repo: string) => ((await callAction("waves.list", {}, { cwd: repo })) as { waves: WaveView[] }).waves;

    test("waves.start under a cancelled wave's tag frees its empty branch; waves.remove of the cancelled wave keeps the new wave's central branch", async () => {
      const repo = await registeredRepo();
      await predecessor(repo, "factory/p1", 1);
      const cancelled = await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      await callAction("waves.cancel", { id: cancelled.id });
      const again = await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      expect(again.id).not.toBe(cancelled.id);
      expect(git(repo, "rev-parse", "main-factory-w3")).toBe(git(repo, "rev-parse", "main"));
      expect((await listedWaves(repo)).map((wave) => wave.id)).toEqual(expect.arrayContaining([cancelled.id, again.id]));
      await callAction("waves.remove", { id: cancelled.id });
      expect(git(repo, "rev-parse", "main-factory-w3")).toBe(git(repo, "rev-parse", "main"));
    });

    test("waves.start under a cancelled wave's tag keeps the commits of its branch under a renamed branch", async () => {
      const repo = await registeredRepo();
      await predecessor(repo, "factory/p1", 1);
      const cancelled = await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      git(repo, "worktree", "add", "--quiet", join(caseDir, "w3"), "main-factory-w3");
      writeFileSync(join(caseDir, "w3", "mine.txt"), "mine\n");
      git(join(caseDir, "w3"), "add", "-A");
      git(join(caseDir, "w3"), "commit", "--quiet", "-m", "mine");
      git(repo, "worktree", "remove", join(caseDir, "w3"));
      const work = git(repo, "rev-parse", "main-factory-w3");
      await callAction("waves.cancel", { id: cancelled.id });
      await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      expect(git(repo, "rev-parse", "main-factory-w3")).toBe(git(repo, "rev-parse", "main"));
      expect(git(repo, "rev-parse", `main-factory-w3-${cancelled.id.slice(0, 8)}`)).toBe(work);
    });

    test("waves.start under the tag of an open wave is refused", async () => {
      const repo = await registeredRepo();
      await predecessor(repo, "factory/p1", 1);
      await startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] });
      await expectError(startWave(repo, [spec("a")], { tag: "factory/w3", after: ["factory/p1"] }), "refused");
      expect((await listedWaves(repo)).filter((wave) => wave.tag === "factory/w3")).toHaveLength(1);
    });

    test("queued with every named wave merged and no runner (one died before it poked): interrupted, attention in tasks.wait, waves.retry starts it", async () => {
      const repo = await registeredRepo();
      const p1 = await predecessor(repo, "factory/p1", 1);
      const id = WAVE_N(9);
      git(repo, "branch", "main-factory-w3");
      await createWave({ id, repo, tag: "factory/w3", plan: null, title: "feat: w3", request: "r", branch: "main-factory-w3", target: "main", base: git(repo, "rev-parse", "main"), after: [p1], origin: null, createdAt: "2026-01-09T00:00:00.000Z", overrides: {} });
      await appendWaveEvent(id, { kind: "tasks", tasks: [taskEntry("a")] });
      git(repo, "merge", "--quiet", "--no-edit", "main-factory-p1");
      await appendWaveEvent(p1, { kind: "stage", stage: "merged", reason: null });
      const stalled = await getWave(id);
      expect([stalled.stage, stalled.interrupted, stalled.actions.includes("waves.retry")]).toEqual(["queued", true, true]);
      expect(((await callAction("tasks.wait", { wave: id })) as { attention: string[]; timedOut: boolean })).toMatchObject({ attention: [id], timedOut: false });
      await callAction("waves.retry", { id });
      await until(async () => taskOf(await getWave(id), "a").taskId !== null);
      expect(git(repo, "show", "main-factory-w3:1.txt")).toBe("1");
    });

  });
});
