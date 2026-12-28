/** The wave as clients see it: lookWave (`wave-views.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect } from "bun:test";
import { noteWait } from "../agents/rate-limit-wait.ts";
import { mkdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { callAction } from "../core.ts";
import { lockFile } from "../base/lock.ts";
import { agentConfigPath } from "../base/settings.ts";
import { caseTests, commitSettings, fakePiEngine, git, until } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, hangingThread, makeRepo, runnerHolding, setMachine, stateEntry, taskId, TASK_AGENTS, TASK_ENTRY, useCoreFixture, waveId, writeSession } from "../task/core-test-kit.ts";
import { getWave } from "../actions/actions-test-kit.ts";
import { ORCHESTRATOR_TURN_LOCK, orchestratorHome } from "./orchestrator.ts";
import { lookWave, waveTaskViews } from "./wave-views.ts";
import { sessionAgents } from "../views/tree-input.ts";
import { recordScoutState, scoutDir, writeScoutDeclaration } from "../agents/scouts.ts";
import type { AgentCaller } from "../agents/agent-runs.ts";
import { taskLockPath, tasksDir, writeTask } from "../task/tasks.ts";
import type { TaskView } from "../answers.ts";
import { isWaitingForCores, runBooked } from "../pool/core-budget.ts";
import { taskCard, waveCard } from "../views/cards.ts";
import { waveLockPath, waveReviewsDir, appendWaveEvent, createWave, listWaves, readWave } from "./wave-store.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { createPlanStore } from "../plan/plan-store.ts";
import { addGoal, goalWave, seedAgentRecord, seedOrchestratorRecord, sessionCall, writeJsonl, writeScoutSession } from "./wave-test-kit.ts";

useCoreFixture();

const test = caseTests();

describe("waves", () => {
  test("a wave's look answers each of its agents with its own usage, when it began and when it ended; waves.get its task reviews", async () => {
    const repo = makeRepo();
    const id = waveId(7, 3);
    const at = (second: number) => `2026-01-01T00:00:0${second}.000Z`;
    const usage = (input: number, cacheRead: number, cost: number) => ({ input, output: 1, cacheRead, cacheWrite: 0, cost });
    const piMessage = (timestamp: string, text: string, role: string, cost?: { input: number; cacheRead: number; cost: number }) => ({
      type: "message",
      timestamp,
      message: { role, content: [{ type: "text", text }], ...(cost === undefined ? {} : { usage: { input: cost.input, output: 1, cacheRead: cost.cacheRead, cost: { total: cost.cost } } }) },
    });
    await createWave({ id, repo, tag: "plan/w3", plan: "plan-store", goal: "GOAL", title: "feat: w", request: "r", branch: "main-plan-w3", target: "main", base: "abc", origin: null, createdAt: at(0), overrides: {} });
    const record = { ...fakeRecord(taskId(1), repo), wave: id, createdAt: at(2) };
    await writeTask(record);
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ key: "t", title: record.title, request: "r", after: [], id: record.id }] });
    await appendWaveEvent(id, { kind: "task", key: "t", taskId: record.id, sessionId: record.sessionId });
    await appendWaveEvent(id, { kind: "stage", stage: "building", reason: null });
    const review = { round: 1, at: at(3), sessionId: id, agent: { tier: "small" as const, model: "test/reviewer", thinking: null }, verdict: "approved" as const, status: "ok", findings: [], usage: usage(100, 0, 2), wallMs: 1000 };
    await appendWaveEvent(id, { kind: "task_review", ...review, key: "t", taskId: record.id, tree: "tree", base: "abc", change: "change", contracts: null });
    writeSession(record, [
      TASK_ENTRY,
      piMessage(at(2), "work", "assistant", { input: 10, cacheRead: 30, cost: 0.5 }),
      piMessage(at(2), "more", "assistant", { input: 10, cacheRead: 0, cost: 0.5 }),
      { type: "custom", customType: "factory-review", timestamp: at(3), data: { ...review, sessionFile: null } },
      { type: "custom", customType: "factory-state", timestamp: at(3), data: { state: "blocked", round: 1, reason: "gates" } },
    ]);
    const orchestrator = orchestratorHome(id);
    mkdirSync(orchestrator.dir, { recursive: true });
    const orchestratorTurn = [piMessage(at(1), "A wave needs orchestrating: its brief is in /x/brief.md, read it", "user"), piMessage(at(1), "done", "assistant", { input: 1, cacheRead: 0, cost: 0.5 })];
    writeFileSync(join(orchestrator.dir, `0_${orchestrator.sessionId}.jsonl`), orchestratorTurn.map((entry) => JSON.stringify(entry)).join("\n"));
    mkdirSync(waveReviewsDir(id), { recursive: true });
    writeFileSync(join(waveReviewsDir(id), `0_${id}.jsonl`), `${JSON.stringify(piMessage(at(3), "approved", "assistant", { input: 100, cacheRead: 0, cost: 2 }))}\n`);
    await seedOrchestratorRecord(id);
    await seedAgentRecord(`reviewer:${id}`, "reviewer", { kind: "wave", id }, { dir: waveReviewsDir(id), id });
    const scout = async (caller: AgentCaller, createdAt: string, cost: number) => {
      const scoutId = crypto.randomUUID();
      const dir = scoutDir(caller, scoutId);
      await writeScoutDeclaration(dir, { id: scoutId, role: "scout", answerContract: null, caller, repo, cwd: repo, concern: "c", params: { writes: ["map/a/b"] }, mapStore: "map", plan: null, commit: "c", agent: { tier: "small", model: "test/scout", thinking: null }, createdAt });
      await writeScoutSession(dir, caller, usage(1, 0, cost));
      await recordScoutState(dir, "done");
    };
    await scout({ kind: "wave", id }, at(4), 0.1);
    await scout({ kind: "task", id: record.id }, at(5), 0.25);

    const building = await lookWave(id);
    expect(building.agents.map((agent) => [agent.type, agent.tag, agent.agent?.tier ?? null, agent.usage?.cost, agent.active])).toEqual([
      ["orchestrator", "plan/w3", null, 0.5, false],
      ["coder", "plan/w3", TASK_AGENTS.coder.tier, 1, false],
      ["reviewer", "plan/w3", "small", 2, false],
      ["scout", "plan/w3", "small", 0.1, false],
      ["scout", "plan/w3", "small", 0.25, false],
    ]);
    expect(building.agents.map((agent) => [agent.type, agent.sessionIds])).toEqual([
      ["orchestrator", [orchestrator.sessionId]],
      ["coder", [record.sessionId]],
      ["reviewer", [id]],
      ["scout", ["scout"]],
      ["scout", ["scout"]],
    ]);
    const coder = building.agents[1]!;
    expect([coder.status, coder.cacheHit]).toEqual(["blocked", 30 / (20 + 30)]);
    expect([building.began, building.ended]).toEqual([at(0), null]);
    expect([building.view.usage?.cost, building.view.tasks[0]!.usage?.cost]).toEqual([3.85, 3.25]);
    const { wave } = (await callAction("waves.get", { id })) as { wave: { taskReviews: { key: string; usage: { cost: number } }[] } };
    expect(wave.taskReviews).toMatchObject([{ key: "t", usage: { cost: 2 } }]);

    await appendWaveEvent(id, { kind: "stage", stage: "cancelled", reason: null });
    const cancelled = await lookWave(id);
    expect(cancelled.ended).not.toBeNull();
    expect(cancelled.agents.filter((agent) => agent.type === "orchestrator" || agent.type === "reviewer").map((agent) => agent.status)).toEqual(["done", "done"]);
  });

  test("the wave's reviewer is one row over all its sessions: usage and cost summed, every session id listed", async () => {
    const repo = makeRepo();
    const id = waveId(7, 5);
    await createWave({ id, repo, tag: "plan/w5", plan: null, title: "feat: w", request: "r", branch: "main-plan-w5", target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    const reviewerMessage = (timestamp: string, input: number, cost: number) => ({ type: "message", timestamp, message: { role: "assistant", content: [{ type: "text", text: "ok" }], usage: { input, output: 1, cacheRead: 0, cost: { total: cost } } } });
    // One session per reviewed task, as each task's review runs in its own.
    const sessions = [{ id: taskId(1), input: 100, cost: 2 }, { id: taskId(2), input: 200, cost: 3 }];
    mkdirSync(waveReviewsDir(id), { recursive: true });
    for (const [index, session] of sessions.entries()) {
      writeFileSync(join(waveReviewsDir(id), `${index}_${session.id}.jsonl`), `${JSON.stringify(reviewerMessage(`2026-01-01T00:00:0${index + 1}.000Z`, session.input, session.cost))}\n`);
      await seedAgentRecord(`reviewer:${id}`, "reviewer", { kind: "wave", id }, { dir: waveReviewsDir(id), id: session.id });
    }

    const reviewers = (await lookWave(id)).agents.filter((agent) => agent.type === "reviewer");
    expect(reviewers.map((agent) => [agent.id, agent.usage?.input, agent.usage?.cost, agent.sessionIds])).toEqual([[`reviewer:${id}`, 300, 5, [taskId(1), taskId(2)]]]);
  });

  test("lookWave(id).agents and sessionAgents(origin) answer each agent's recorded launch, never the tier the current settings name", async () => {
    const repo = makeRepo();
    commitSettings(repo, { roles: { coder: ["small", "big"], orchestrator: "huge", reviewer: "big", scout: "small" } });
    const id = waveId(7, 4);
    const at = (second: number) => `2026-01-01T00:00:0${second}.000Z`;
    const assistant = (timestamp: string) => ({ type: "message", timestamp, message: { role: "assistant", content: [{ type: "text", text: "ok" }], usage: { input: 1, output: 1, cost: { total: 0.1 } } } });
    await createWave({ id, repo, tag: "plan/w4", plan: "plan-store", goal: "GOAL", title: "feat: w", request: "r", branch: "main-plan-w4", target: "main", base: "abc", origin: null, createdAt: at(0), overrides: {} });
    const orchestratorLaunch = { tier: "big" as const, model: "x/o", thinking: "low" as const };
    await appendWaveEvent(id, { kind: "orchestrator_launch", agent: orchestratorLaunch });
    const orchestrator = orchestratorHome(id);
    mkdirSync(orchestrator.dir, { recursive: true });
    const orchestratorTurn = [{ type: "message", timestamp: at(1), message: { role: "user", content: [{ type: "text", text: "A wave needs orchestrating" }] } }, assistant(at(1))];
    writeFileSync(join(orchestrator.dir, `0_${orchestrator.sessionId}.jsonl`), orchestratorTurn.map((entry) => JSON.stringify(entry)).join("\n"));
    const record = { ...fakeRecord(taskId(1), repo), wave: id, createdAt: at(2) };
    await writeTask(record);
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ key: "t", title: record.title, request: "r", after: [], id: record.id }] });
    await appendWaveEvent(id, { kind: "task", key: "t", taskId: record.id, sessionId: record.sessionId });
    const reviewerLaunch = { tier: "small" as const, model: "x/r", thinking: null };
    const review = { round: 1, at: at(3), sessionId: id, agent: reviewerLaunch, verdict: "approved" as const, status: "ok", findings: [], usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 0.1 }, wallMs: 1000 };
    await appendWaveEvent(id, { kind: "task_review", ...review, key: "t", taskId: record.id, tree: "tree", base: "abc", change: "change", contracts: null });
    mkdirSync(waveReviewsDir(id), { recursive: true });
    writeFileSync(join(waveReviewsDir(id), `0_${id}.jsonl`), `${JSON.stringify(assistant(at(3)))}\n`);
    await seedOrchestratorRecord(id);
    await seedAgentRecord(`reviewer:${id}`, "reviewer", { kind: "wave", id }, { dir: waveReviewsDir(id), id });
    const coderLaunch = { tier: "small" as const, model: "x/c", thinking: "high" as const };
    writeSession(record, [{ ...TASK_ENTRY, data: { ...TASK_ENTRY.data, agents: { ...TASK_AGENTS, coder: coderLaunch } } }, assistant(at(2))]);
    const scoutLaunch = { tier: "mini" as const, model: "x/s", thinking: null };
    const scoutId = crypto.randomUUID();
    await writeScoutDeclaration(scoutDir({ kind: "wave", id }, scoutId), { id: scoutId, role: "scout", answerContract: null, caller: { kind: "wave", id }, repo, cwd: repo, concern: "c", params: { writes: ["map/a/b"] }, mapStore: "map", plan: null, commit: "c", agent: scoutLaunch, createdAt: at(4) });
    const sessionTask = { ...fakeRecord(taskId(2), repo), origin: "session-launch", createdAt: at(5) };
    await writeTask(sessionTask);
    const fastCoder = { tier: "small" as const, model: "x/f", thinking: null };
    const fastSettings = { ...TASK_ENTRY.data.settings, lane: "fast" };
    writeSession(sessionTask, [{ ...TASK_ENTRY, data: { ...TASK_ENTRY.data, settings: fastSettings, agents: { ...TASK_AGENTS, coder: fastCoder } } }]);

    const { agents } = await lookWave(id);
    const agentOf = (type: string) => agents.find((agent) => agent.type === type)?.agent;
    expect([agentOf("orchestrator"), agentOf("reviewer"), agentOf("coder"), agentOf("scout")]).toEqual([orchestratorLaunch, reviewerLaunch, coderLaunch, scoutLaunch]);
    const sessionRows = await sessionAgents("session-launch");
    expect(sessionRows.map((row) => [row.type, row.agent])).toEqual([["coder", fastCoder]]);
  });

  test("a started task whose record is gone or invalid counts as cancelled and is missing, the wave's others show their state", async () => {
    const repo = makeRepo();
    const id = waveId(7, 6);
    await createWave({ id, repo, tag: "plan/w6", plan: null, title: "feat: w", request: "r", branch: "main-plan-w6", target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    const [kept, removed, invalid] = [1, 2, 3].map((n) => ({ ...fakeRecord(taskId(n), repo), wave: id }));
    const started = { kept, removed, invalid };
    await appendWaveEvent(id, { kind: "tasks", tasks: Object.entries(started).map(([key, record]) => ({ key, title: record.title, request: "r", after: [], id: record.id })) });
    for (const [key, record] of Object.entries(started)) await appendWaveEvent(id, { kind: "task", key, taskId: record.id, sessionId: record.sessionId });
    await writeTask(kept);
    writeSession(kept, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:01.000Z", data: { state: "done", round: 1 } }]);
    writeFileSync(join(tasksDir(), `${invalid.id}.json`), "{");

    const { states, missing } = await waveTaskViews((await readWave(id)).fold);
    expect(Object.fromEntries(states)).toEqual({ kept: "done", removed: "cancelled", invalid: "cancelled" });
    expect(missing.map((task) => task.key)).toEqual(["removed", "invalid"]);
    const { view, unknown } = await lookWave(id);
    expect(view.tasks.map((task) => task.state)).toEqual(["done", "cancelled", "cancelled"]);
    expect(unknown).toHaveLength(2);
  });

  test("a wave's view names the pending tasks behind a cancelled one as unreachable, directly or not, none behind a blocked one, also once final", async () => {
    const repo = makeRepo();
    const id = waveId(7, 9);
    await createWave({ id, repo, tag: "plan/w9", plan: null, title: "feat: w", request: "r", branch: "main-plan-w9", target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    const [cancelled, blocked] = [1, 2].map((n) => ({ ...fakeRecord(taskId(n), repo), wave: id }));
    const spec = (key: string, after: string[], taskNumber: number) => ({ key, title: `feat: ${key}`, request: "r", after, id: taskId(taskNumber) });
    await appendWaveEvent(id, { kind: "tasks", tasks: [spec("cancelled", [], 1), spec("blocked", [], 2), spec("direct", ["cancelled"], 3), spec("indirect", ["direct"], 4), spec("waiting", ["blocked"], 5)] });
    for (const [key, record] of Object.entries({ cancelled, blocked })) {
      await writeTask(record);
      await appendWaveEvent(id, { kind: "task", key, taskId: record.id, sessionId: record.sessionId });
      writeSession(record, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:01.000Z", data: { state: key, round: 1 } }]);
    }

    expect((await getWave(id)).unreachable).toEqual(["direct", "indirect"]);

    await appendWaveEvent(id, { kind: "stage", stage: "cancelled", reason: null });
    expect((await getWave(id)).unreachable).toEqual(["direct", "indirect"]);
  });

  const BLOCKED_AT = "2026-01-01T00:00:01.000Z";
  /** A wave with one task without a runner, whose last state entry is `state` at `BLOCKED_AT`. */
  const waveWithRestingTask = async (id: string, repo: string, goal?: string, state: "blocked" | "running" = "blocked") => {
    await createWave({ id, repo, tag: "plan/w10", plan: null, title: "feat: w", request: "r", branch: "main-plan-w10", target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {}, ...(goal === undefined ? {} : { goal }) });
    const record = { ...fakeRecord(taskId(1), repo), wave: id };
    await writeTask(record);
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ key: "t", title: record.title, request: "r", after: [], id: record.id }] });
    await appendWaveEvent(id, { kind: "task", key: "t", taskId: record.id, sessionId: record.sessionId });
    await appendWaveEvent(id, { kind: "stage", stage: "building", reason: null });
    writeSession(record, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: BLOCKED_AT, data: { state, round: 1, ...(state === "blocked" ? { reason: "gates" } : {}) } }]);
  };

  for (const { name, goal } of [{ name: "without an orchestrator", goal: undefined }, { name: "whose orchestrator was told", goal: "GOAL" }]) {
    test(`a wave ${name} whose runner and task runner died is interrupted and takes waves.retry, although it stands still`, async () => {
      const id = waveId(7, 13);
      await waveWithRestingTask(id, makeRepo(), goal, "running");
      await appendWaveEvent(id, { kind: "told", count: 0, standstill: BLOCKED_AT });
      const { view } = await lookWave(id);
      expect([view.standstill?.cause, view.stuck, view.interrupted]).toEqual(["task_interrupted", true, true]);
      expect(view.actions).toContain("waves.retry");
    });
  }

  test("a wave whose runner recorded an interrupted task and rested on it stands still and is not interrupted", async () => {
    const id = waveId(7, 14);
    await waveWithRestingTask(id, makeRepo(), undefined, "running");
    await appendWaveEvent(id, { kind: "stage", stage: "building", reason: null, standstill: "task_interrupted" });
    const { view } = await lookWave(id);
    expect([view.standstill?.cause, view.stuck, view.interrupted]).toEqual(["task_interrupted", true, false]);
  });

  for (const { name, goal, isStuckAtOnce } of [
    { name: "with an orchestrator, once it was told", goal: "GOAL", isStuckAtOnce: false },
    { name: "without an orchestrator, at once", goal: undefined, isStuckAtOnce: true },
  ]) {
    test(`a wave with a blocked last task stands still and is the supervisor's ${name}`, async () => {
      const repo = makeRepo();
      const [id, stacked] = [waveId(7, 10), waveId(7, 11)];
      await waveWithRestingTask(id, repo, goal);
      await createWave({ id: stacked, repo, tag: "plan/w11", plan: null, title: "feat: w", request: "r", branch: "main-plan-w11", target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {}, after: [id] });
      const runnerEnd = join(caseDir, "runner-end");
      const runner = await runnerHolding(waveLockPath(id), id, { ...process.env, FAKE_RUNNER_END: runnerEnd });

      const { view } = await lookWave(id);
      expect(view.standstill).toMatchObject({ cause: "task_blocked", tasks: ["t"], since: BLOCKED_AT, waiting: [{ id: stacked, tag: "plan/w11" }] });
      expect([view.stuck, view.attention]).toEqual([isStuckAtOnce, isStuckAtOnce]);

      await appendWaveEvent(id, { kind: "told", count: 0, standstill: BLOCKED_AT });
      const { view: toldView } = await lookWave(id);
      expect([toldView.stuck, toldView.attention]).toEqual([true, true]);
      writeFileSync(runnerEnd, "");
      await runner.exited;
    });
  }

  test("a wave does not stand still while a turn of its orchestrator runs", async () => {
    const id = waveId(7, 12);
    await waveWithRestingTask(id, makeRepo(), "GOAL");
    const { dir, sessionId } = orchestratorHome(id);
    writeJsonl(join(dir, `0_${sessionId}.jsonl`), [sessionCall("2026-01-01T00:00:02.000Z", 0.1)]);
    await seedOrchestratorRecord(id);
    await appendWaveEvent(id, { kind: "orchestrator_launch", agent: { tier: "big", model: "x/o", thinking: null }, turn: "relaying" });
    expect((await lookWave(id)).view.standstill).not.toBeNull();

    await lockFile(join(dir, ORCHESTRATOR_TURN_LOCK), "a turn runs");
    const { view, standstillKeys } = await lookWave(id);
    expect(view.standstill).toBeNull();
    expect(standstillKeys).toEqual(["t"]);
  });

  test("a waiting wave names the wave and the plan it waits for, or the goal that has no wave", async () => {
    const repo = makeRepo();
    for (const name of ["p", "q"]) await createPlanStore(repo, name, repo, undefined);
    const upstreamGoal = await addGoal(repo, "q");
    const queued = await goalWave(repo, "p", "w1", [await addGoal(repo, "p", [upstreamGoal])], { isQueued: true });
    const waiting = async () => {
      const { after, detail, stuck } = await getWave(queued);
      return { after, detail, stuck };
    };
    expect(await waiting()).toEqual({ after: [], detail: expect.stringMatching(new RegExp(`${upstreamGoal} of plan q`)), stuck: false });
    const upstream = await goalWave(repo, "q", "w7", [upstreamGoal]);
    expect(await waiting()).toEqual({ after: [upstream], detail: expect.stringMatching(/q\/w7 of plan q/), stuck: false });
    // The upstream's record is still needed: by a goal of a plan that has not landed.
    await appendWaveEvent(upstream, { kind: "stage", stage: "merged", reason: null });
    await appendWaveEvent(queued, { kind: "stage", stage: "merged", reason: null });
    expect((await getWave(upstream)).actions).not.toContain("waves.remove");
    await appendPlanEvent(`${basename(repo)}/p`, { kind: "landed", target: "main", commit: git(repo, "rev-parse", "main") });
    expect((await getWave(upstream)).actions).toContain("waves.remove");
  });

  test("a wave's look without a handed list judges what it waits for and what blocks its removal as with every recent wave", async () => {
    const repo = makeRepo();
    const declare = async (n: number, end: "open" | "merged" | "cancelled", after: string[] = [], isStarted = true) => {
      const id = waveId(7, n);
      await createWave({ id, repo, tag: `plan/w${n}`, plan: null, title: "feat: w", request: "r", branch: `main-plan-w${n}`, target: "main", base: "abc", origin: null, createdAt: new Date().toISOString(), overrides: {}, after });
      if (after.length > 0 && isStarted) await appendWaveEvent(id, { kind: "start", base: "abc" });
      if (end !== "open") await appendWaveEvent(id, { kind: "stage", stage: end, reason: null });
      return id;
    };
    const mergedAwaited = await declare(20, "merged");
    const mergedFree = await declare(21, "merged");
    const cancelled = await declare(22, "cancelled");
    const building = await declare(23, "open");
    const queued = await declare(24, "open", [mergedAwaited, building], false);
    const stacked = await declare(25, "open", [mergedFree, building]);
    const behindCancelled = await declare(26, "open", [cancelled], false);
    const finalAfter = await declare(27, "merged", [mergedFree]);
    const cancelledAfter = await declare(28, "cancelled", [mergedFree, stacked], false);

    const recentWaves = await listWaves();
    expect(recentWaves).toHaveLength(9);
    const shown = async (id: string, known?: typeof recentWaves) => {
      const { stackedOn, stuck, interrupted, attention, actions } = (await lookWave(id, known)).view;
      return { stackedOn, stuck, interrupted, attention, actions };
    };
    const removable: string[] = [];
    for (const { declaration } of recentWaves) {
      const alone = await shown(declaration.id);
      expect(alone).toEqual(await shown(declaration.id, recentWaves));
      if (alone.actions.includes("waves.remove")) removable.push(declaration.id);
    }
    expect(removable.sort()).toEqual([mergedFree, queued, stacked, behindCancelled, finalAfter, cancelledAfter].sort());
    expect((await shown(stacked)).stackedOn).toEqual([building]);
    expect([(await shown(queued)).stuck, (await shown(behindCancelled)).stuck]).toEqual([false, false]);
  });

  test("a task or wave whose runner waits for cores says so in its view and on its card, the other does not", async () => {
    const repo = makeRepo();
    const id = waveId(7, 8);
    const record = { ...fakeRecord(taskId(1), repo), wave: id };
    await createWave({ id, repo, tag: "plan/w8", plan: null, title: "feat: w", request: "r", branch: "main-plan-w8", target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ key: "t", title: record.title, request: "r", after: [], id: record.id }] });
    await appendWaveEvent(id, { kind: "task", key: "t", taskId: record.id, sessionId: record.sessionId });
    await writeTask(record);
    writeSession(record, [TASK_ENTRY]);

    // As many cores as a suite books: the machine's live browsers take none of them.
    setMachine({ cores: 4, reserved: 0, suiteCores: 4 });
    delete process.env.FACTORY_SLOT_HELD;
    const request = { use: "measurement", by: "agent" } as const;
    const bookingRunner = `import { runBooked } from ${JSON.stringify(join(import.meta.dir, "..", "pool", "core-budget.ts"))};
      await runBooked(["true"], ${JSON.stringify(request)}, { cwd: "/" });`;
    const shownWaits = async () => {
      const task = (await callAction("tasks.get", { id: record.id })) as TaskView;
      const wave = await getWave(id);
      const cards = [taskCard(task, "task"), waveCard(wave, "wave")];
      const cardTexts = cards.map(({ rows }) => rows?.find(({ label }) => label === "now")?.text);
      return { task: [task.waitingForSlot, cardTexts[0]], wave: [wave.waitingForSlot, cardTexts[1]] };
    };
    /** What the views show while the runner holding `lock` waits for the cores this process holds. */
    const shownWhileWaiting = async (lock: string, runnerId: string) => {
      const { promise: shown, resolve } = Promise.withResolvers<Awaited<ReturnType<typeof shownWaits>>>();
      let runner: Bun.Subprocess | undefined;
      const exec = async () => {
        runner = await runnerHolding(lock, runnerId, process.env, bookingRunner);
        const { pid } = runner;
        await until(() => isWaitingForCores([pid]));
        resolve(await shownWaits());
        return { exitCode: 0, killed: false, timedOut: false, durationMs: 0, stdout: "", stdoutTruncated: false, output: "" };
      };
      await runBooked(["holder"], request, { cwd: caseDir, exec });
      await runner?.exited;
      return shown;
    };

    const waiting = ["cores", "waits for cores"];
    const none = [undefined, undefined];
    expect(await shownWhileWaiting(taskLockPath(record.id), record.sessionId)).toEqual({ task: waiting, wave: none });
    expect(await shownWhileWaiting(waveLockPath(id), id)).toEqual({ task: none, wave: waiting });
    expect(await shownWaits()).toEqual({ task: none, wave: none });
  });

  test(
    "a wave whose thread reviewer hangs is silent since that thread's last entry, in a task's review and in the final one",
    async () => {
      const id = waveId(7, 8);
      const record = { ...fakeRecord(taskId(1), makeRepo()), wave: id };
      const pi = fakePiEngine(caseDir);
      const runnerEnd = join(caseDir, "runner-end");
      await createWave({ id, repo: record.repo, tag: "plan/w8", plan: null, title: "feat: w", request: "r", branch: "main-plan-w8", target: "main", base: "abc", origin: null, createdAt: record.createdAt, overrides: {} });
      await writeTask(record);
      await appendWaveEvent(id, { kind: "tasks", tasks: [{ key: "t", title: record.title, request: "r", after: [], id: record.id, review: true }] });
      await appendWaveEvent(id, { kind: "task", key: "t", taskId: record.id, sessionId: record.sessionId });
      await appendWaveEvent(id, { kind: "stage", stage: "building", reason: null });
      writeSession(record, [TASK_ENTRY, stateEntry("reviewing")]);
      const launchHangingReviewer = async (sessionId: string) => {
        const session = { dir: waveReviewsDir(id), id: sessionId };
        await seedAgentRecord(`reviewer:${id}`, "reviewer", { kind: "wave", id }, session);
        return hangingThread(session);
      };
      const runner = await runnerHolding(waveLockPath(id), id, { ...process.env, FAKE_RUNNER_END: runnerEnd });
      try {
        writeFileSync(agentConfigPath(), pi.agentsYaml());
        const taskReviewLast = await launchHangingReviewer("task-review");
        expect((await getWave(id)).silentSince).toBe(taskReviewLast);

        await appendWaveEvent(id, { kind: "stage", stage: "reviewing", reason: null });
        expect((await getWave(id)).silentSince).toBeNull();
        const finalReviewLast = await launchHangingReviewer("final-review");
        expect((await getWave(id)).silentSince).toBe(finalReviewLast);

        const finalReview = { dir: waveReviewsDir(id), id: "final-review" };
        await noteWait(finalReview, new Date(Date.now() + 3_600_000));
        expect((await getWave(id)).silentSince).toBeNull();
        const waitEnd = new Date();
        await noteWait(finalReview, waitEnd);
        expect((await getWave(id)).silentSince).toBe(waitEnd.toISOString());
      } finally {
        writeFileSync(runnerEnd, "");
        await runner.exited;
        await pi.stop();
      }
    },
    60_000,
  );
});
