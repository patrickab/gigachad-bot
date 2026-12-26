/** The brainstorm answer of waves.list and brainstorm.get (`brainstorm-answer.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect, spyOn } from "bun:test";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { json, line, Log, record as logRecord } from "memory-store";
import { lockFile, unlockFile } from "../base/lock.ts";
import { proofKind, proofsDir } from "../central/central.ts";
import { markBrainstormSession, openBrainstorm } from "../plan/brainstorm.ts";
import { callAction } from "../core.ts";
import { caseTests, git } from "../base/base-test-kit.ts";
import { startPlanStore, caseDir, fakeRecord, makeRepo, runnerHolding, spec, TASK_ENTRY, taskEntry, taskId, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { registeredRepo } from "../actions/actions-test-kit.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import type { BrainstormAnswer, BrainstormGraph, FactoryTree } from "../answers.ts";
import { factoryHome } from "../base/home.ts";
import { removeTask, taskLockPath, writeTask } from "../task/tasks.ts";
import * as taskViews from "../task/task-views.ts";
import { appendWaveEvent, createWave, RECENT_WAVES_MS, waveLockPath } from "../wave/wave-store.ts";

useCoreFixture();

const test = caseTests();

/** A wave of the plan `store` written as `waves.start` declares it, without its branch or runner; its id. */
async function declareWave(repo: string, tag: string, store: string, after: string[] = []): Promise<string> {
  const id = crypto.randomUUID();
  await createWave({ id, repo, tag, plan: store, specifications: [], title: "feat: Wave", request: "r", branch: `main-${tag.replace("/", "-")}`, target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {}, after });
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
  await writeTask(task);
  const stateEntry = (state: string, timestamp: string) => ({ type: "custom", customType: "factory-state", timestamp, data: { state, round: 1, reason: "test" } });
  const mergeEntry = { type: "custom", customType: "factory-merge", timestamp: "2026-01-01T00:00:05.000Z", data: { ok: true, commit: git(repo, "rev-parse", "HEAD").trim(), error: null, depsSynced: false } };
  writeSession(task, [TASK_ENTRY, stateEntry("running", "2026-01-01T00:00:02.000Z"), mergeEntry, stateEntry("done", "2026-01-01T00:00:06.000Z")]);
  await appendWaveEvent(final, { kind: "tasks", tasks: [{ ...spec("done"), id: task.id }] });
  await appendWaveEvent(final, { kind: "task", key: "done", taskId: task.id, sessionId: task.sessionId });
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
    type BrainstormListing = { brainstormRef: unknown; brainstorm: unknown; tree: FactoryTree };
    const list = async (origin: string, params: object = {}) => (await callAction("waves.list", { origin, ...params }, { cwd: repo })) as BrainstormListing;
    const markedList = await list(marked);
    expect(markedList.brainstorm).toEqual(await callAction("brainstorm.get", { repo }));
    expect(markedList.tree.plans.some((row) => row.kind === "brainstorm")).toBe(true);
    const { repo: brainstormRepo, store } = markedList.brainstorm as { repo: string; store: string };
    expect(markedList.brainstormRef).toEqual({ repo: brainstormRepo, store });
    const briefList = await list(marked, { brief: true });
    expect(briefList.brainstormRef).toEqual(markedList.brainstormRef);
    expect(briefList.brainstorm).toBeNull();
    expect(briefList.tree.plans.some((row) => row.kind === "brainstorm")).toBe(false);
    const unmarkedList = await list(`unmarked-${crypto.randomUUID()}`);
    expect(unmarkedList.brainstormRef).toBeNull();
    expect(unmarkedList.brainstorm).toBeNull();
    expect(unmarkedList.tree.plans.some((row) => row.kind === "brainstorm")).toBe(false);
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
    mkdirSync(join(caseDir, "stores"));
    Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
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
    mkdirSync(join(caseDir, "stores"));
    Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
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
    await writeTask(done);
    await writeTask(running);
    const mergeEntry = { type: "custom", customType: "factory-merge", timestamp: "2026-01-01T00:00:05.000Z", data: { ok: true, commit: merged, error: null, depsSynced: false } };
    writeSession(done, [TASK_ENTRY, stateEntry("running", "2026-01-01T00:00:02.000Z"), mergeEntry, stateEntry("done", "2026-01-01T00:00:06.000Z")]);
    writeSession(running, [TASK_ENTRY, stateEntry("running", "2026-01-01T00:00:03.000Z")]);
    await appendWaveEvent(building, { kind: "tasks", tasks: [{ ...spec("done"), id: done.id }, { ...spec("running"), id: running.id }] });
    for (const [key, record] of [["done", done], ["running", running]] as const) await appendWaveEvent(building, { kind: "task", key, taskId: record.id, sessionId: record.sessionId });
    const runnerEnd = join(caseDir, "runner-end");
    const runner = await runnerHolding(taskLockPath(running.id), running.sessionId, { ...process.env, FAKE_RUNNER_END: runnerEnd });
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
    mkdirSync(join(caseDir, "stores"));
    Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
    const brainstormRepo = makeRepo(true, "brainstormed");
    const factoryRepo = await registeredRepo();
    const { plan: store } = await startPlanStore(factoryRepo);
    const plans = (await openBrainstorm(brainstormRepo)).logs.plan;
    const plan = await plans.add({ plan_name: "gone", approved: "yes" }, "user");
    await plans.edit(plan.id, { factory_plans: [store] }, "factory", plan.seq);
    const id = await declareWave(factoryRepo, "gone/merged", store);
    const merged = git(factoryRepo, "rev-parse", "HEAD").trim();
    const task = { ...fakeRecord(taskId(1), factoryRepo), wave: id, plan: store };
    await writeTask(task);
    writeSession(task, [TASK_ENTRY, { type: "custom", customType: "factory-merge", timestamp: "2026-01-01T00:00:05.000Z", data: { ok: true, commit: merged, error: null, depsSynced: false } }]);
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ ...spec("done"), id: task.id }] });
    await appendWaveEvent(id, { kind: "task", key: "done", taskId: task.id, sessionId: task.sessionId });
    await appendWaveEvent(id, { at: new Date().toISOString(), kind: "stage", stage: "merged", reason: null });
    const marked = `marked-${crypto.randomUUID()}`;
    await markBrainstormSession(marked, brainstormRepo);
    rmSync(factoryRepo, { recursive: true });

    const reads: [string, Record<string, string>][] = [["waves.list", { origin: marked }], ["brainstorm.get", { repo: brainstormRepo }], ["waves.get", { id }], ["waves.table", { wave: id }]];
    for (const [action, params] of reads) expect(await callAction(action, params, { cwd: brainstormRepo })).toBeDefined();
  });

  test("a plan reads cancelled once every wave of its stores is cancelled, building while one is not", async () => {
    mkdirSync(join(caseDir, "stores"));
    Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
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

  test("`work` holds a plan waiting for a building one, and that plan's waves and tasks", async () => {
    mkdirSync(join(caseDir, "stores"));
    Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
    const repo = await registeredRepo();
    const { plan: store } = await startPlanStore(repo);
    const { plan: plans, specification: specifications } = (await openBrainstorm(repo)).logs;
    const building = await plans.add({ plan_name: "first", approved: "yes" }, "user");
    await plans.edit(building.id, { factory_plans: [store] }, "factory", building.seq);
    const specification = await specifications.add({ plan_name: "first", title: "feat: first" }, "user");
    const waiting = await plans.add({ plan_name: "second", approved: "yes", after: [`${building.id}: it draws the first`] }, "user");
    const declare = async (tag: string, createdAt: string, after: string[]) => {
      const id = crypto.randomUUID();
      await createWave({ id, repo, tag, plan: store, specifications: [specification.id], title: "feat: work", request: "r", branch: `main-${tag.replace("/", "-")}`, target: "main", base: "abc", origin: null, createdAt, overrides: {}, after });
      return id;
    };
    const firstWave = await declare("work/w1", "2026-01-01T00:00:00.000Z", []);
    const secondWave = await declare("work/w2", "2026-01-01T00:00:01.000Z", [firstWave]);
    const done = { ...fakeRecord(taskId(1), repo), wave: firstWave, plan: store };
    const pendingId = taskId(2);
    await writeTask(done);
    writeSession(done, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:06.000Z", data: { state: "done", round: 1, reason: "test" } }]);
    await appendWaveEvent(firstWave, { kind: "tasks", tasks: [{ ...spec("a"), id: done.id }, { ...spec("b", ["a"]), id: pendingId }] });
    await appendWaveEvent(firstWave, { kind: "task", key: "a", taskId: done.id, sessionId: done.sessionId });
    // Blocked, so no runner is needed for a settled state.
    await appendWaveEvent(firstWave, { kind: "stage", stage: "blocked", reason: "infra", detail: "the disk is full" });

    const read = async () => ((await callAction("brainstorm.get", { repo })) as BrainstormAnswer).work;
    const work = await read();
    const node = { why: null, progress: null, parent: null, after: [], actions: [] };
    expect(work.nodes).toEqual([
      { ...node, kind: "plan", id: building.id, title: "first", state: "running", progress: { done: 0, total: 1 } },
      { ...node, kind: "plan", id: waiting.id, title: "second", state: "waiting", why: expect.stringContaining(building.id), after: [{ id: building.id, reason: "it draws the first", fulfilled: false }], actions: ["withdraw", "edit_links"] },
      { ...node, kind: "wave", id: firstWave, title: "work/w1: feat: work", state: "stuck", why: expect.stringContaining("the disk is full"), progress: { done: 1, total: 2 }, parent: building.id },
      { ...node, kind: "wave", id: secondWave, title: "work/w2: feat: work", state: "stuck", why: expect.stringContaining("work/w1"), parent: building.id, after: [{ id: firstWave, reason: null, fulfilled: false }] },
      { ...node, kind: "task", id: done.id, title: "feat: Task a", state: "done", parent: firstWave },
      { ...node, kind: "task", id: pendingId, title: "feat: Task b", state: "waiting", parent: firstWave, after: [{ id: done.id, reason: null, fulfilled: true }] },
    ]);
    expect(await read()).toEqual(work);
  });
});
