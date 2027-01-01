/** The brainstorm answer of waves.list and brainstorm.get (`brainstorm-answer.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect, spyOn } from "bun:test";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { SessionId } from "harness-bridge";
import { json, line, Log, record as logRecord } from "memory-store";
import { recordSessionThread } from "../agents/agent-runs.ts";
import { closeEngine } from "../base/engine.ts";
import { lockFile, unlockFile } from "../base/lock.ts";
import { agentConfigPath } from "../base/settings.ts";
import { proofKind, proofsDir } from "../central-worktree/central.ts";
import { markBrainstormSession, openBrainstorm } from "../plan/brainstorm.ts";
import { callAction } from "../core.ts";
import { caseTests, fakePiEngine, git } from "../base/base-test-kit.ts";
import { startPlanStore, caseDir, fakeRecord, makeRepo, runnerHolding, spec, TASK_ENTRY, taskEntry, taskId, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { registeredRepo } from "../actions/actions-test-kit.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { createPlanStore } from "../plan/plan-store.ts";
import { ANSWER_VERSIONS, type BrainstormAnswer, type BrainstormGraph } from "../answers.ts";
import { sessionTree } from "./view-fixtures.ts";
import { factoryHome } from "../base/home.ts";
import { removeTask, taskLockPath, writeTask } from "../task/tasks.ts";
import * as taskViews from "../task/task-views.ts";
import { appendWaveEvent, createWave, RECENT_WAVES_MS, waveLockPath } from "../wave/wave-store.ts";
import { declaration, writeStartedTask } from "../wave/wave-test-kit.ts";

useCoreFixture();

const test = caseTests();

const ENGINE_TEST_TIMEOUT_MS = 60_000;

/** A wave of the plan `store` written as `waves.start` declares it, without its branch or runner; its id. */
async function declareWave(repo: string, tag: string, store: string, after: string[] = []): Promise<string> {
  const id = crypto.randomUUID();
  await createWave(declaration(id, { repo, tag, plan: store, specifications: [], title: "feat: Wave", origin: null, after }));
  return id;
}

const inputCacheDir = () => join(factoryHome(), "cache", "brainstorm-waves");
const inputCachePath = (waveId: string) => join(inputCacheDir(), `${waveId}.json`);

/** A brainstorm whose plan has a merged wave with a done task, and an open wave; both waves are declared with the title "feat: Wave". */
async function brainstormWithFinalAndOpenWave() {
  const repo = await registeredRepo();
  const { plan: store } = await startPlanStore(repo);
  const plans = (await openBrainstorm(repo)).logs.plan;
  const plan = await plans.add({ plan_name: "cached", approved: "yes" }, "user");
  await plans.edit(plan.id, { factory_plans: [store] }, "factory", plan.seq);
  const final = await declareWave(repo, "cached/final", store);
  const open = await declareWave(repo, "cached/open", store);
  const task = { ...fakeRecord(taskId(1), repo), wave: final, plan: store };
  const stateEntry = (state: string, timestamp: string) => ({ type: "custom", customType: "factory-state", timestamp, data: { state, round: 1, reason: "test" } });
  const mergeEntry = { type: "custom", customType: "factory-merge", timestamp: "2026-01-01T00:00:05.000Z", data: { ok: true, commit: git(repo, "rev-parse", "HEAD").trim(), error: null, depsSynced: false } };
  await appendWaveEvent(final, { kind: "tasks", tasks: [{ ...spec("done"), id: task.id }] });
  await writeStartedTask(task, "done", [TASK_ENTRY, stateEntry("running", "2026-01-01T00:00:02.000Z"), mergeEntry, stateEntry("done", "2026-01-01T00:00:06.000Z")]);
  await appendWaveEvent(final, { kind: "stage", stage: "merged", reason: null });
  const read = async () => (await callAction("brainstorm.get", { repo })) as BrainstormAnswer;
  return { final, open, task, read };
}

/** Marks the kept input of the wave with another title, so an answer built from it is told from a computed one. */
function markKeptInput(waveId: string, keyChange: object = {}): void {
  const kept = JSON.parse(readFileSync(inputCachePath(waveId), "utf8"));
  writeFileSync(inputCachePath(waveId), JSON.stringify({ key: { ...kept.key, ...keyChange }, input: { ...kept.input, wave: { ...kept.input.wave, title: "kept" } } }));
}

const nodeOf = (answer: BrainstormAnswer, id: string) => answer.graph.nodes.find((node) => node.id === id)!;

describe("the kept input of final waves", () => {
  test("the answer is equal with a cold, a warm and a deleted cache, which holds the final wave alone", async () => {
    const { final, open, read } = await brainstormWithFinalAndOpenWave();
    const cold = await read();
    expect([existsSync(inputCachePath(final)), existsSync(inputCachePath(open))]).toEqual([true, false]);
    expect(await read()).toEqual(cold);
    rmSync(inputCacheDir(), { recursive: true });
    expect(await read()).toEqual(cold);
    markKeptInput(final);
    expect(nodeOf(await read(), final).title).toBe("cached/final: kept");
  });

  test("a final wave whose log got a further entry is computed again", async () => {
    const { final, read } = await brainstormWithFinalAndOpenWave();
    const cold = await read();
    markKeptInput(final);
    await appendWaveEvent(final, { kind: "message", text: "a further entry" });
    expect(await read()).toEqual(cold);
  });

  test("an entry kept under another version is not used", async () => {
    const { final, read } = await brainstormWithFinalAndOpenWave();
    const cold = await read();
    markKeptInput(final, { version: "another" });
    expect(await read()).toEqual(cold);
  });

  test("a final wave is computed again once the record of one of its tasks is removed", async () => {
    const { final, task, read } = await brainstormWithFinalAndOpenWave();
    expect(nodeOf(await read(), task.id).state).toBe("done");
    await removeTask(task.id);
    const removed = await read();
    expect(nodeOf(removed, task.id).state).toBe("cancelled");
    rmSync(inputCachePath(final));
    expect(await read()).toEqual(removed);
  });

  test("a final wave with a task that has not ended is not kept", async () => {
    const { final, task, read } = await brainstormWithFinalAndOpenWave();
    writeSession(task, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:02.000Z", data: { state: "blocked", round: 1, reason: "test" } }]);
    expect(nodeOf(await read(), task.id).state).toBe("blocked");
    expect(existsSync(inputCachePath(final))).toBe(false);
  });

  test("a final wave with a session that could not be read without a service is not kept", async () => {
    const { final, task, read } = await brainstormWithFinalAndOpenWave();
    // A thread the service does not know is read in full once a service answers: it holds no messages.
    await recordSessionThread({ dir: task.sessionDir, id: task.sessionId }, "gone" as SessionId);
    const pi = fakePiEngine(caseDir);
    const isKeptAfterRead = async (agentsYaml: string) => {
      writeFileSync(agentConfigPath(), agentsYaml);
      await closeEngine();
      rmSync(inputCacheDir(), { recursive: true, force: true });
      await read();
      return existsSync(inputCachePath(final));
    };
    const unreachableStateDir = join(caseDir, "not-a-state-dir");
    writeFileSync(unreachableStateDir, "");
    const noService = Bun.YAML.stringify({ engine: { stateDir: unreachableStateDir } });
    try {
      expect(await isKeptAfterRead(noService)).toBe(false);
      expect(await isKeptAfterRead(pi.agentsYaml())).toBe(true);
      // The session's summary is stored by now.
      expect(await isKeptAfterRead(noService)).toBe(true);
    } finally {
      await closeEngine();
      await pi.stop();
    }
  }, ENGINE_TEST_TIMEOUT_MS);

  test("a blocked task's node takes its cause from the task's stored reason", async () => {
    const { task, read } = await brainstormWithFinalAndOpenWave();
    writeSession(task, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:02.000Z", data: { state: "blocked", round: 1, reason: "max_rounds: test" } }]);
    expect((await read()).work.nodes.find((node) => node.id === task.id)!.cause).toBe("rounds_used_up");
  });
});

/** Records a running proof, this process standing in for its runner; its id and lock. */
async function runningProof(repo: string): Promise<{ id: string; lock: string }> {
  const id = crypto.randomUUID();
  const fields = { repo: line(), branch: line(), commit: line(), origin: line(), dependencies: json({ nullable: true }) };
  await new Log(logRecord("proof", { describe: "a proof", fields }), join(proofsDir(), `${id}.jsonl`), {}).add({ repo, branch: "main", commit: "abc", origin: "", dependencies: null }, "factory");
  const { lock } = proofKind.files(id);
  mkdirSync(dirname(lock), { recursive: true });
  await lockFile(lock, "the proof is busy");
  return { id, lock };
}

describe("waves", () => {
  test("a recorded wave whose base's gate proof still runs answers as waiting for the proof", async () => {
    const repo = await registeredRepo();
    const { plan: store } = await startPlanStore(repo);
    const plans = (await openBrainstorm(repo)).logs.plan;
    const plan = await plans.add({ plan_name: "proving", approved: "yes" }, "user");
    await plans.edit(plan.id, { factory_plans: [store] }, "factory", plan.seq);
    const id = await declareWave(repo, "proving/w1", store);
    const proof = await runningProof(repo);
    await appendWaveEvent(id, { kind: "proof", base: "abc", proof: proof.id });
    await appendWaveEvent(id, { kind: "stage", stage: "building", reason: null });
    const runner = waveLockPath(id);
    mkdirSync(dirname(runner), { recursive: true });
    await lockFile(runner, "a runner holds it");
    try {
      const { work } = (await callAction("brainstorm.get", { repo })) as BrainstormAnswer;
      expect(work.nodes.find((node) => node.id === id)).toMatchObject({ state: "waiting", waitingFor: "proof" });
    } finally {
      unlockFile(runner);
      unlockFile(proof.lock);
    }
  });

  test("waves.list {origin} answers the brainstorm of a session marked by brainstorm.open, null for an unmarked one", async () => {
    const repo = makeRepo();
    await openBrainstorm(repo);
    await callAction("brainstorm.call", { repo, record: "idea", op: "add", data: { title: "an idea", text: "t", priority: 1 } }, { origin: "view-session" });
    await callAction("brainstorm.call", { repo, record: "question", op: "add", data: { title: "a question", text: "t" } }, { origin: "view-session" });
    const marked = `marked-${crypto.randomUUID()}`;
    await markBrainstormSession(marked, repo);
    type BrainstormListing = { brainstormRef: unknown; brainstorm: unknown };
    const hasBrainstormRow = async (origin: string) => (await sessionTree(origin)).plans.some((row) => row.kind === "brainstorm");
    const list = async (origin: string, params: object = {}) => (await callAction("waves.list", { origin, ...params }, { cwd: repo })) as BrainstormListing;
    const markedList = await list(marked);
    expect(markedList.brainstorm).toEqual(await callAction("brainstorm.get", { repo }));
    expect(await hasBrainstormRow(marked)).toBe(true);
    const { repo: brainstormRepo, store } = markedList.brainstorm as { repo: string; store: string };
    expect(markedList.brainstormRef).toEqual({ repo: brainstormRepo, store });
    const briefList = await list(marked, { brief: true });
    expect(briefList.brainstormRef).toEqual(markedList.brainstormRef);
    expect(briefList.brainstorm).toBeNull();
    const unmarked = `unmarked-${crypto.randomUUID()}`;
    const unmarkedList = await list(unmarked);
    expect(unmarkedList.brainstormRef).toBeNull();
    expect(unmarkedList.brainstorm).toBeNull();
    expect(await hasBrainstormRow(unmarked)).toBe(false);
  });

  test("waves.list answers a standalone task from an idea in the brainstorm graph", async () => {
    const repo = makeRepo();
    await openBrainstorm(repo);
    await callAction("brainstorm.call", { repo, record: "idea", op: "add", data: { title: "an idea", text: "t", priority: 1 } }, { origin: "view-session" });
    const marked = `marked-${crypto.randomUUID()}`;
    await markBrainstormSession(marked, repo);
    await writeTask({ ...fakeRecord(taskId(1), repo), from: ["idea-1"] });
    type Graph = { nodes: { kind: string; id: string; status: string; from: string[] }[]; roots: string[] };
    const { brainstorm } = (await callAction("waves.list", { origin: marked }, { cwd: repo })) as { brainstorm: { graph: Graph } };
    const task = brainstorm.graph.nodes.find((node) => node.kind === "task")!;
    expect(task.from).toEqual(["idea-1"]);
    expect(brainstorm.graph.nodes.find((node) => node.id === "idea-1")!.status).toBe("building");
    expect(brainstorm.graph.roots).toContain("idea-1");
    expect(brainstorm.graph.roots).not.toContain(task.id);
    expect(brainstorm).toEqual((await callAction("brainstorm.get", { repo })) as typeof brainstorm);
  });

  test("a standalone task from an idea is looked at once per answer", async () => {
    const repo = makeRepo();
    await openBrainstorm(repo);
    await callAction("brainstorm.call", { repo, record: "idea", op: "add", data: { title: "an idea", text: "t", priority: 1 } }, { origin: "view-session" });
    await writeTask({ ...fakeRecord(taskId(1), repo), from: ["idea-1"] });
    const looks = spyOn(taskViews, "taskLook");
    try {
      await callAction("brainstorm.get", { repo });
      expect(looks.mock.calls.map(([record]) => record.id)).toEqual([taskId(1)]);
    } finally {
      looks.mockRestore();
    }
  });

  test("the brainstorm graph shows the waves of a plan in another repository, linked by factory_plans: landed whatever the wave's age, building once started", async () => {
    const brainstormRepo = makeRepo(true, "brainstormed");
    const factoryRepo = await registeredRepo();
    await openBrainstorm(brainstormRepo);
    const { plan: store, target, worktree } = await startPlanStore(factoryRepo);
    const { plan: startedStore } = await startPlanStore(factoryRepo);
    const specification = { plan_name: "idea-plan", title: "s" };
    await callAction("brainstorm.call", { repo: brainstormRepo, record: "specification", op: "add", data: specification }, { origin: "view-session" });
    // Written by the log, not brainstorm.call: this test links stores by hand instead of approving the plans.
    const plans = (await openBrainstorm(brainstormRepo)).logs.plan;
    await plans.add({ plan_name: "idea-plan", approved: "yes" }, "user");
    await plans.edit("plan-1", { factory_plans: [store] }, "factory", 1);
    const startedPlan = await plans.add({ plan_name: "started-plan", approved: "yes" }, "user");
    await plans.edit(startedPlan.id, { factory_plans: [startedStore] }, "factory", startedPlan.seq);
    const id = await declareWave(factoryRepo, "linked/landed", store);
    await appendWaveEvent(id, { kind: "tasks", tasks: [taskEntry("a")] });
    const longAgo = new Date(Date.now() - 2 * RECENT_WAVES_MS).toISOString();
    await appendWaveEvent(id, { at: longAgo, kind: "stage", stage: "merged", reason: null });
    await appendPlanEvent(store, { kind: "landed", target, commit: git(worktree, "rev-parse", "HEAD").trim() });
    type Graph = { nodes: { kind: string; id: string; status: string; from: string[] }[] };
    const { graph } = (await callAction("brainstorm.get", { repo: brainstormRepo })) as { graph: Graph };
    const waveNode = graph.nodes.find((node) => node.kind === "wave")!;
    expect([waveNode.id, waveNode.from.includes("plan-1") || waveNode.from.includes("specification-1")]).toEqual([id, true]);
    const statusOf = (nodeId: string) => graph.nodes.find((node) => node.id === nodeId)!.status;
    expect([statusOf("plan-1"), statusOf("plan-2")]).toEqual(["landed", "building"]);
  });

  test("the graph's timeline: a merged task's commit, a finished agent's span ends, an active one's is open, a queued wave has none", async () => {
    const repo = await registeredRepo();
    const { plan: store } = await startPlanStore(repo);
    const plans = (await openBrainstorm(repo)).logs.plan;
    const planRecord = await plans.add({ plan_name: "timeline", approved: "yes" }, "user");
    await plans.edit(planRecord.id, { factory_plans: [store] }, "factory", planRecord.seq);
    const building = await declareWave(repo, "timeline/building", store);
    const queued = await declareWave(repo, "timeline/queued", store, [building]);
    const merged = git(repo, "rev-parse", "HEAD").trim();
    const subject = git(repo, "log", "-1", "--format=%s").trim();
    const stateEntry = (state: string, timestamp: string) => ({ type: "custom", customType: "factory-state", timestamp, data: { state, round: 1, reason: "test" } });
    const done = { ...fakeRecord(taskId(1), repo), wave: building, plan: store };
    const running = { ...fakeRecord(taskId(2), repo), wave: building, plan: store };
    const mergeEntry = { type: "custom", customType: "factory-merge", timestamp: "2026-01-01T00:00:05.000Z", data: { ok: true, commit: merged, error: null, depsSynced: false } };
    await appendWaveEvent(building, { kind: "tasks", tasks: [{ ...spec("done"), id: done.id }, { ...spec("running"), id: running.id }] });
    await writeStartedTask(done, "done", [TASK_ENTRY, stateEntry("running", "2026-01-01T00:00:02.000Z"), mergeEntry, stateEntry("done", "2026-01-01T00:00:06.000Z")]);
    await writeStartedTask(running, "running", [TASK_ENTRY, stateEntry("running", "2026-01-01T00:00:03.000Z")]);
    const runnerEnd = join(caseDir, "runner-end");
    const runner = await runnerHolding(taskLockPath(running.id), running.sessionId, { ...process.env, FACTORY_FAKE_RUNNER_END: runnerEnd });
    try {
      const { graph } = (await callAction("brainstorm.get", { repo })) as { graph: BrainstormGraph };
      const nodeOf = (id: string) => graph.nodes.find((node) => node.id === id)!;
      expect(nodeOf(done.id).commit).toEqual({ hash: git(repo, "rev-parse", "--short", "HEAD").trim(), title: subject });
      const finished = nodeOf(`coder:${done.id}`).span!;
      expect(finished.end !== null && finished.end >= finished.start).toBe(true);
      expect(nodeOf(`coder:${running.id}`).span!.end).toBeNull();
      expect(nodeOf(queued).span).toBeNull();
    } finally {
      writeFileSync(runnerEnd, "");
      await runner.exited;
    }
  });

  test("waves.list {origin} and the wave's reads still answer once the repository of a merged wave is deleted", async () => {
    const brainstormRepo = makeRepo(true, "brainstormed");
    const factoryRepo = await registeredRepo();
    const { plan: store } = await startPlanStore(factoryRepo);
    const plans = (await openBrainstorm(brainstormRepo)).logs.plan;
    const plan = await plans.add({ plan_name: "gone", approved: "yes" }, "user");
    await plans.edit(plan.id, { factory_plans: [store] }, "factory", plan.seq);
    const id = await declareWave(factoryRepo, "gone/merged", store);
    const merged = git(factoryRepo, "rev-parse", "HEAD").trim();
    const task = { ...fakeRecord(taskId(1), factoryRepo), wave: id, plan: store };
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ ...spec("done"), id: task.id }] });
    await writeStartedTask(task, "done", [TASK_ENTRY, { type: "custom", customType: "factory-merge", timestamp: "2026-01-01T00:00:05.000Z", data: { ok: true, commit: merged, error: null, depsSynced: false } }]);
    await appendWaveEvent(id, { at: new Date().toISOString(), kind: "stage", stage: "merged", reason: null });
    const marked = `marked-${crypto.randomUUID()}`;
    await markBrainstormSession(marked, brainstormRepo);
    rmSync(factoryRepo, { recursive: true });

    const reads: [string, Record<string, string>][] = [["waves.list", { origin: marked }], ["brainstorm.get", { repo: brainstormRepo }], ["waves.get", { id }], ["waves.table", { wave: id }]];
    for (const [action, params] of reads) expect(await callAction(action, params, { cwd: brainstormRepo })).toBeDefined();
  });

  test("a plan reads cancelled once every wave of its stores is cancelled, building while one is not", async () => {
    const brainstormRepo = makeRepo(true, "brainstormed");
    const factoryRepo = await registeredRepo();
    const plans = (await openBrainstorm(brainstormRepo)).logs.plan;
    const planWithWaves = async (planName: string, stages: ("cancelled" | "merged")[]) => {
      const { plan: store } = await startPlanStore(factoryRepo);
      const plan = await plans.add({ plan_name: planName, approved: "yes" }, "user");
      await plans.edit(plan.id, { factory_plans: [store] }, "factory", plan.seq);
      for (const [index, stage] of stages.entries()) {
        const id = await declareWave(factoryRepo, `${planName}/w${index}`, store);
        await appendWaveEvent(id, { at: new Date().toISOString(), kind: "stage", stage, reason: null });
      }
      return plan.id;
    };
    const abandoned = await planWithWaves("abandoned", ["cancelled"]);
    const partlyMerged = await planWithWaves("partly-merged", ["cancelled", "merged"]);
    type Graph = { nodes: { id: string; status: string }[] };
    const { graph } = (await callAction("brainstorm.get", { repo: brainstormRepo })) as { graph: Graph };
    const statusOf = (nodeId: string) => graph.nodes.find((node) => node.id === nodeId)!.status;
    expect([statusOf(abandoned), statusOf(partlyMerged)]).toEqual(["cancelled", "building"]);
  });

  test("`work` holds the plans, their waves and tasks, with a wave's link to a wave of another plan and a goal without a wave in its why", async () => {
    const repo = await registeredRepo();
    const { plan: plans, specification: specifications } = (await openBrainstorm(repo)).logs;
    const startedPlan = async (planName: string) => {
      const { plan: store } = await createPlanStore(repo, planName, repo, undefined);
      const plan = await plans.add({ plan_name: planName, approved: "yes" }, "user");
      await plans.edit(plan.id, { factory_plans: [store] }, "factory", plan.seq);
      return { id: plan.id, store };
    };
    const goal = async (planName: string, after: string[]) => (await specifications.add({ plan_name: planName, title: "feat: a goal", after }, "user")).id;
    const declare = async (tag: string, plan: string, createdAt: string, goalId: string, after: string[] = []) => {
      const id = crypto.randomUUID();
      await createWave(declaration(id, { repo, tag, plan, specifications: [goalId], title: "feat: work", origin: null, createdAt, isQueued: true, after }));
      return id;
    };
    const first = await startedPlan("first");
    const second = await startedPlan("second");
    const upstreamGoal = await goal("first", []);
    const goalWithoutWave = await goal("first", []);
    const dependentGoal = await goal("second", [`${upstreamGoal}: it draws the first`, goalWithoutWave]);
    const firstWave = await declare("first/w1", first.store, "2026-01-01T00:00:00.000Z", upstreamGoal);
    // As an earlier release stored it, beside its goal's links; the answer reads the links.
    const secondWave = await declare("second/w1", second.store, "2026-01-01T00:00:01.000Z", dependentGoal, [firstWave]);
    const done = { ...fakeRecord(taskId(1), repo), wave: firstWave, plan: first.store };
    const pendingId = taskId(2);
    await appendWaveEvent(firstWave, { kind: "tasks", tasks: [{ ...spec("a"), id: done.id }, { ...spec("b", ["a"]), id: pendingId }] });
    await writeStartedTask(done, "a", [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:06.000Z", data: { state: "done", round: 1, reason: "test" } }]);
    // Blocked, so no runner is needed for a settled state.
    await appendWaveEvent(firstWave, { kind: "stage", stage: "blocked", reason: "infra", detail: "the disk is full" });

    const read = async () => (await callAction("brainstorm.get", { repo })) as BrainstormAnswer;
    const { version, work } = await read();
    const node = { why: null, cause: null, waitsFor: [], progress: null, parent: null, after: [], actions: [] };
    // What a plan waits for is its standing's (`plan-standing.test.ts`).
    expect(work.nodes.filter(({ kind }) => kind === "plan").map(({ id, actions }) => [id, actions])).toEqual([[first.id, []], [second.id, []]]);
    expect(work.nodes.filter(({ kind }) => kind !== "plan")).toEqual([
      { ...node, kind: "wave", id: firstWave, title: "first/w1: feat: work", state: "stuck", why: expect.stringContaining("the disk is full"), cause: "infrastructure", progress: { done: 1, total: 2 }, parent: first.id },
      { ...node, kind: "wave", id: secondWave, title: "second/w1: feat: work", state: "stuck", why: expect.stringMatching(new RegExp(`first/w1 of plan first.*${goalWithoutWave} of plan first`)), cause: "dependency_stuck", waitsFor: [firstWave], parent: second.id, after: [{ id: firstWave, reason: "it draws the first", fulfilled: false }] },
      { ...node, kind: "task", id: done.id, title: "feat: Task a", state: "done", parent: firstWave },
      { ...node, kind: "task", id: pendingId, title: "feat: Task b", state: "waiting", cause: "start_pending", parent: firstWave, after: [{ id: done.id, reason: null, fulfilled: true }] },
    ]);
    expect(version).toBe(ANSWER_VERSIONS["brainstorm.get"]);
    expect((await read()).work).toEqual(work);
  });
});
