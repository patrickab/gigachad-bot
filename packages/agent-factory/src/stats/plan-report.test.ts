/** `plans.report` and the plan's document `run/report.md` (`plan-report.ts`), over the fixture of `core-test-kit.ts`. */
import { expect, setSystemTime } from "bun:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { approvedPlanStore, caseDir, caseTests, fakeRecord, git, makeRepo, TASK_AGENTS, TASK_ENTRY, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { decisionsFactText } from "../wave/contracts.ts";
import { waveContractName, writePlanContract } from "../wave/contracts.ts";
import { type PlanMachine, writePlanReport } from "./plan-report.ts";
import { appendPlanEvent, readPlanState } from "../plan/plan-state.ts";
import type { AgentLaunch, MachineUsage } from "../answers.ts";
import { orchestratorHome } from "../wave/orchestrator.ts";
import { seedOrchestratorRecord } from "../wave/wave-test-kit.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { writeTask } from "../task/tasks.ts";
import { recordToolFailures } from "../agents/tool-failures.ts";
import { appendToolFailure, recordRunFact, type RunFactInput } from "../base/run-facts.ts";
import { readMapReport, recordMapUse, type MapReport, type MapUse } from "../agents/map-use.ts";
import { appendWaveEvent, createWave } from "../wave/wave-store.ts";
import { appendArchitectEvent } from "../plan/architect.ts";
import { scoutDir, writeScoutDeclaration } from "../agents/scouts.ts";
import { storeFeedback } from "../plan/feedback.ts";
import { appendPoints } from "../plan/plan-points.ts";

useCoreFixture();

const test = caseTests();
const ORCHESTRATOR_OUTPUT = 4321;
const ORCHESTRATOR_COST = 0.75;
const WAVE_DECLARING_SESSION = "session-that-declared-a-wave";

/**
 * A plan with an orchestrated wave (level low, one pending task, one orchestrator turn) and a wave without a goal, which
 * `WAVE_DECLARING_SESSION` declared.
 * Their `createdAt` is set one millisecond apart: two calls of `new Date()` may fall in one millisecond, and waves
 * that tie are ordered by their random ids.
 */
async function planWithTwoWaves(): Promise<{ repo: string; store: string; orchestrated: string; plain: string; lone: string }> {
  mkdirSync(join(caseDir, "stores"));
  Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
  const repo = makeRepo();
  await callAction("repos.add", {}, { cwd: repo });
  const { plan: store } = (await approvedPlanStore(repo)).plan;
  const declaredAt = Date.now();
  const declare = async (n: number, extra: Record<string, unknown>) => {
    const id = crypto.randomUUID();
    await createWave({ id, repo, tag: `plan/w${n}`, plan: store, title: "feat: w", request: "r", branch: `main-plan-w${n}`, target: "main", base: "abc", origin: null, createdAt: new Date(declaredAt + n).toISOString(), overrides: {}, ...extra });
    return id;
  };
  const orchestrated = await declare(1, { goal: "GOAL", thinking: "low" });
  const plain = await declare(2, { origin: WAVE_DECLARING_SESSION });
  const lone = crypto.randomUUID();
  await appendWaveEvent(orchestrated, { kind: "tasks", tasks: [{ key: "lone", title: "feat: Lone", request: "r", after: [], id: lone }] });
  const timestamp = new Date().toISOString();
  const session = [
    { type: "message", timestamp, message: { role: "user", content: [{ type: "text", text: "orchestrate" }] } },
    { type: "message", timestamp, message: { role: "assistant", content: [{ type: "text", text: "done" }], usage: { input: 1, output: ORCHESTRATOR_OUTPUT, cost: { total: ORCHESTRATOR_COST } } } },
  ];
  const home = orchestratorHome(orchestrated);
  mkdirSync(home.dir, { recursive: true });
  writeFileSync(join(home.dir, `0_${home.sessionId}.jsonl`), session.map((entry) => JSON.stringify(entry)).join("\n"));
  await seedOrchestratorRecord(orchestrated);
  return { repo, store, orchestrated, plain, lone };
}

test("plans.report answers each wave's orchestrator output and cost, reviews and every task with its state", async () => {
  const { store, orchestrated, plain } = await planWithTwoWaves();
  type Wave = { id: string; orchestrator: { output: number | null; cost: number | null }; reviews: number; tasks: { key: string; state: string; questions: number }[] };
  const report = (await callAction("plans.report", { plan: store })) as { waves: Wave[] };
  const waveOf = (id: string) => report.waves.find((wave) => wave.id === id);
  expect(waveOf(orchestrated)).toMatchObject({ orchestrator: { output: ORCHESTRATOR_OUTPUT, cost: ORCHESTRATOR_COST }, reviews: 0, tasks: [{ key: "lone", state: "pending", questions: 0 }] });
  expect(waveOf(plain)).toMatchObject({ orchestrator: { output: null, cost: null } });
});

test("plans.report answers the distinct recorded launches of orchestrator, reviewer and architect, the scouts and the tasks' agents", async () => {
  const { store, orchestrated, lone } = await planWithTwoWaves();
  const launch = (tier: string, model: string, thinking: string | null) => ({ tier, model, thinking }) as AgentLaunch;
  const [huge, big] = [launch("huge", "m1", "high"), launch("big", "m2", "medium")];
  for (const agent of [huge, huge, big]) await appendWaveEvent(orchestrated, { kind: "orchestrator_launch", agent });
  const [firstReviewer, secondReviewer] = [launch("small", "r1", null), launch("big", "r2", null)];
  const review = (agent: AgentLaunch, round: number) => ({ round, sessionId: null, agent, verdict: "approved", status: "ok", findings: [], usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 }, wallMs: 1 });
  const taskReview = { key: "lone", taskId: crypto.randomUUID(), tree: "t", base: "b", change: "c", contracts: null };
  await appendWaveEvent(orchestrated, { kind: "task_review", ...review(firstReviewer, 1), ...taskReview } as Parameters<typeof appendWaveEvent>[1]);
  await appendWaveEvent(orchestrated, { kind: "review", ...review(secondReviewer, 1) } as Parameters<typeof appendWaveEvent>[1]);
  const record = { ...fakeRecord(lone, makeRepo(true, "coded")), wave: orchestrated, plan: store };
  await writeTask(record);
  writeSession(record, [TASK_ENTRY]);
  await appendWaveEvent(orchestrated, { kind: "task", key: "lone", taskId: record.id, sessionId: record.sessionId });
  const scoutAgent = launch("mini", "m3", null);
  const scoutId = crypto.randomUUID();
  const caller = { kind: "wave" as const, id: orchestrated };
  await writeScoutDeclaration(scoutDir(caller, scoutId), { id: scoutId, caller, repo: caseDir, cwd: caseDir, concern: "CONCERN", questions: [], mapStore: "s", plan: store, writes: ["map/a/b"], length: "normal", commit: "abc", agent: scoutAgent, createdAt: new Date().toISOString() });
  for (const id of ["t1", "t2"]) await appendArchitectEvent(store, { kind: "launch", id, agent: huge });
  type Wave = { id: string; orchestrator: { launches: AgentLaunch[] }; reviewer: { launches: AgentLaunch[] }; scouts: unknown[]; tasks: { agents: unknown }[] };
  const report = (await callAction("plans.report", { plan: store })) as { waves: Wave[]; architect: { launches: AgentLaunch[] } };
  const wave = report.waves.find((candidate) => candidate.id === orchestrated)!;
  expect(wave.orchestrator.launches).toEqual([huge, big]);
  expect(wave.reviewer.launches).toEqual([firstReviewer, secondReviewer]);
  expect(wave.scouts).toEqual([{ id: scoutId, concern: "CONCERN", agent: scoutAgent }]);
  expect(wave.tasks[0]!.agents).toEqual(TASK_AGENTS);
  expect(report.architect.launches).toEqual([huge]);
  expect(report.waves.some((candidate) => "thinking" in candidate)).toBe(false);
});

test("plans.report answers per role the cache reads over all input tokens of its agents' whole sessions", async () => {
  const { store, orchestrated, lone } = await planWithTwoWaves();
  const assistant = (usage: object) => ({ type: "message", timestamp: new Date().toISOString(), message: { role: "assistant", content: [{ type: "text", text: "done" }], usage: { output: 1, cost: { total: 0 }, ...usage } } });
  const home = orchestratorHome(orchestrated);
  const orchestratorSession = [assistant({ input: 10, cacheRead: 30, cacheWrite: 10 }), assistant({ input: 90, cacheRead: 0, cacheWrite: 10 })];
  writeFileSync(join(home.dir, `0_${home.sessionId}.jsonl`), orchestratorSession.map((entry) => JSON.stringify(entry)).join("\n"));
  const record = { ...fakeRecord(lone, makeRepo(true, "coded")), wave: orchestrated, plan: store };
  await writeTask(record);
  writeSession(record, [TASK_ENTRY, assistant({ input: 20, cacheRead: 60, cacheWrite: 20 })]);
  await appendWaveEvent(orchestrated, { kind: "task", key: "lone", taskId: record.id, sessionId: record.sessionId });
  const { cache } = (await callAction("plans.report", { plan: store })) as { cache: Record<string, number | null> };
  expect(cache).toEqual({ orchestrator: expect.closeTo(0.2), coder: expect.closeTo(0.6), reviewer: null, architect: null, scout: null });
});
test("writePlanReport records each cold resume once and plans.report and run/report.md answer them per role", async () => {
  const { store, orchestrated } = await planWithTwoWaves();
  const idleMs = 61 * 60_000; // beyond the orchestrator's one-hour cache lifetime
  const start = Date.now() - 2 * idleMs;
  const at = (offsetMs: number) => new Date(start + offsetMs).toISOString();
  const user = (offsetMs: number) => ({ type: "message", id: `u${offsetMs}`, timestamp: at(offsetMs), message: { role: "user", content: [{ type: "text", text: "orchestrate" }] } });
  const request = (offsetMs: number) => ({
    type: "message",
    id: `a${offsetMs}`,
    timestamp: at(offsetMs),
    message: { role: "assistant", provider: "test", model: "m", content: [{ type: "text", text: "done" }], usage: { input: 10, output: 1, cacheRead: 0, cacheWrite: 1000, cost: { input: 0.01, cacheWrite: 1, cacheRead: 0, total: 1.01 } } },
  });
  const session = [{ type: "session", id: "orchestrator-session", timestamp: at(0) }, user(0), request(1), user(idleMs), request(idleMs + 1)];
  const home = orchestratorHome(orchestrated);
  writeFileSync(join(home.dir, `0_${home.sessionId}.jsonl`), session.map((entry) => JSON.stringify(entry)).join("\n"));
  mkdirSync(join(memoryStoreRoot(), store), { recursive: true });

  await writePlanReport(store);
  await writePlanReport(store);

  const lines = readFileSync(join(memoryStoreRoot(), store, "run", "cold-resumes.jsonl"), "utf8").split("\n").filter((line) => line.includes(`a${idleMs + 1}`));
  expect(lines).toHaveLength(1);
  expect(JSON.parse(lines[0]).data).toMatchObject({ role: "orchestrator", wave: "plan/w1" });
  const { coldResumes } = (await callAction("plans.report", { plan: store })) as { coldResumes: unknown[] };
  expect(coldResumes).toEqual([{ role: "orchestrator", count: 1, extraCost: 1 }]);
  expect(readFileSync(join(memoryStoreRoot(), store, "run", "report.md"), "utf8")).toContain("cold resumes: orchestrator 1");
});

test("plans.report and run/report.md answer per role the plan's tool failures and the supervisor's while its waves ran", async () => {
  const { store, orchestrated, plain } = await planWithTwoWaves();
  mkdirSync(join(memoryStoreRoot(), store), { recursive: true });
  type Handler = (event: object, ctx: object) => Promise<void> | void;
  const handlers = new Map<string, Handler>();
  let attribution: { role: string; plan: string | null } = { role: "coder", plan: store };
  recordToolFailures({ on: (event: string, handler: Handler) => handlers.set(event, handler) } as unknown as ExtensionAPI, async () => attribution);
  const fail = async (role: string, plan: string | null, error: string) => {
    attribution = { role, plan };
    const toolCallId = crypto.randomUUID();
    const ctx = { sessionManager: { getSessionId: () => WAVE_DECLARING_SESSION } };
    await handlers.get("tool_execution_start")!({ toolCallId, toolName: "factory", args: { action: "waves.get" } }, ctx);
    await handlers.get("tool_execution_end")!({ toolCallId, toolName: "factory", result: { content: [{ type: "text", text: `${error}\ndetail` }] }, isError: true }, ctx);
  };
  const at = (minute: number) => setSystemTime(new Date(Date.UTC(2030, 0, 1, 0, minute)));
  try {
    at(0);
    await fail("supervisor", null, "BEFORE");
    at(1);
    for (const id of [orchestrated, plain]) await appendWaveEvent(id, { kind: "start", base: "abc" });
    at(2);
    await fail("coder", store, "CODER-A");
    await fail("orchestrator", store, "ORCH");
    await fail("coder", store, "CODER-B");
    await fail("supervisor", null, "INSIDE");
    at(3);
    for (const id of [orchestrated, plain]) await appendWaveEvent(id, { kind: "stage", stage: "merged", reason: null });
  } finally {
    setSystemTime();
  }
  type Summary = { role: string; count: number; failures: { error: string }[] }[];
  const { toolFailures } = (await callAction("plans.report", { plan: store })) as { toolFailures: Summary };
  expect(toolFailures.map(({ role, count }) => [role, count])).toEqual([["coder", 2], ["orchestrator", 1], ["supervisor", 1]]);
  expect(toolFailures.flatMap((entry) => entry.failures.map((failure) => failure.error.split("\n")[0]))).toEqual(["CODER-A", "CODER-B", "ORCH", "INSIDE"]);

  await writePlanReport(store);
  const document = readFileSync(join(memoryStoreRoot(), store, "run", "report.md"), "utf8");
  for (const error of ["CODER-A", "CODER-B", "ORCH", "INSIDE"]) expect(document).toContain(error);
  expect(document).not.toContain("BEFORE");
});

test("plans.report and run/report.md hold the supervisor failures of the sessions that declared the plan or a wave of it, not a foreign session's", async () => {
  const { store, plain } = await planWithTwoWaves();
  const { repo, branch, worktree, target, brainstormRepo } = (await readPlanState(store))!;
  await appendPlanEvent(store, { kind: "declared", repo, planName: "plan", branch, worktree, target, brainstormRepo, origin: "session-that-declared-the-plan" });
  await appendWaveEvent(plain, { kind: "start", base: "abc" });
  const fail = (agent: string, error: string) => appendToolFailure(null, { tool: "edit", action: "", error, agent }, "supervisor");
  await fail("session-that-declared-the-plan", "OF-PLAN");
  await fail(WAVE_DECLARING_SESSION, "OF-WAVE");
  await fail("session-of-another-project", "FOREIGN");

  const { toolFailures } = (await callAction("plans.report", { plan: store })) as { toolFailures: { role: string; failures: { error: string }[] }[] };
  expect(toolFailures.map(({ role, failures }) => [role, failures.map(({ error }) => error)])).toEqual([["supervisor", ["OF-PLAN", "OF-WAVE"]]]);

  await writePlanReport(store);
  const document = readFileSync(join(memoryStoreRoot(), store, "run", "report.md"), "utf8");
  for (const error of ["OF-PLAN", "OF-WAVE"]) expect(document).toContain(error);
  expect(document).not.toContain("FOREIGN");
});

test("plans.report and run/report.md carry the plan's stage from its plan log: open, landed with its commit, landing failed with its reason", async () => {
  const { store } = await planWithTwoWaves();
  const commit = "0123456789abcdef";
  const minorsWave = crypto.randomUUID();
  const cases: { event: Parameters<typeof appendPlanEvent>[1] | null; stage: string; text: string }[] = [
    { event: null, stage: "open", text: "stage: open" },
    { event: { kind: "landed", target: "main", commit }, stage: "landed", text: `stage: landed ${commit.slice(0, 8)} on main` },
    { event: { kind: "landing_failed", reason: "REASON" }, stage: "landing_failed", text: "stage: landing failed: REASON" },
  ];
  await appendPlanEvent(store, { kind: "minors_declared", wave: minorsWave });
  for (const { event, stage, text } of cases) {
    if (event !== null) await appendPlanEvent(store, event);
    const report = (await callAction("plans.report", { plan: store })) as { stage: string; minorsWaves: string[] };
    expect([report.stage, report.minorsWaves]).toEqual([stage, [minorsWave]]);
    await writePlanReport(store);
    const document = readFileSync(join(memoryStoreRoot(), store, "run", "report.md"), "utf8");
    expect(document).toContain(text);
    expect(document).toContain(minorsWave.slice(0, 8));
  }
});

test("plans.report and run/report.md answer the plan's map use: log counts, cited pages and orchestrator reads before its first task; no map without a map-use line", async () => {
  const { store, orchestrated } = await planWithTwoWaves();
  mkdirSync(join(memoryStoreRoot(), store), { recursive: true });
  expect("map" in ((await callAction("plans.report", { plan: store })) as object)).toBe(false);
  expect(await readMapReport(store)).toBeNull();

  const page = (kind: "delivered" | "read", directory: string, overview: "current" | "stale" | "none"): MapUse => ({ kind, role: "coder", session: "s", directory, overview });
  const write = (outcome: "confirm" | "replace" | "refused"): MapUse => ({ kind: "write", role: "coder", session: "s", author: "t", directory: "src", outcome });
  // The root's path plus `/` is in every decision naming a directory: it must never count as cited.
  const uses = [page("delivered", "", "current"), page("delivered", "src", "current"), page("delivered", "src/pi", "stale"), page("delivered", "scripts", "none"), page("read", "docs", "stale"), write("confirm"), write("replace"), write("replace"), write("refused")];
  await recordMapUse(store, uses);
  const decisionsFact = { op: "add", path: "decisions", description: "d", text: decisionsFactText([{ decision: "keep docs/ apart", reason: "why" }]) };
  await writePlanContract(store, waveContractName("plan/w1"), decisionsFact);
  const home = orchestratorHome(orchestrated);
  const read = (path: string) => ({ type: "toolCall", name: "read", arguments: { path } });
  const calls = [read(join(home.dir, "brief.md")), read("src/a.ts"), read("src/b.ts"), { type: "toolCall", name: "factory", arguments: { action: "waves.add", tasks: [{ key: "k", title: "t" }] } }, read("src/c.ts")];
  const timestamp = new Date().toISOString();
  const session = [
    { type: "message", timestamp, message: { role: "user", content: [{ type: "text", text: "orchestrate" }] } },
    { type: "message", timestamp, message: { role: "assistant", content: calls, usage: { input: 1, output: 1, cost: { total: 0 } } } },
  ];
  writeFileSync(join(home.dir, `0_${home.sessionId}.jsonl`), session.map((entry) => JSON.stringify(entry)).join("\n"));

  const { map } = (await callAction("plans.report", { plan: store })) as { map: unknown };
  expect(map).toEqual({ pagesDelivered: 3, pagesCurrent: 2, confirms: 1, replacements: 2, refusedWrites: 1, pagesCited: 1, orchestratorReadsBeforeFirstTask: [{ wave: "plan/w1", reads: 2 }] });
  await writePlanReport(store);
  expect(await readMapReport(store)).toEqual(map as MapReport);
  expect(readFileSync(join(memoryStoreRoot(), store, "run", "report.md"), "utf8")).toContain("## Map");
});

test("plans.report answers the wave's time to first task, average coders running and approval-to-merge waits", async () => {
  const { store, orchestrated, lone } = await planWithTwoWaves();
  const minute = (n: number) => new Date(Date.parse("2026-01-01T00:00:00.000Z") + n * 60_000).toISOString();
  const record = { ...fakeRecord(lone, makeRepo(true, "coded")), wave: orchestrated, plan: store };
  await writeTask(record);
  const state = (n: number, name: string) => ({ type: "custom", customType: "factory-state", timestamp: minute(n), data: { state: name, round: 1, reason: "" } });
  writeSession(record, [{ ...TASK_ENTRY, timestamp: minute(10) }, state(40, "reviewing"), state(50, "done")]);
  await appendWaveEvent(orchestrated, { kind: "stage", stage: "orchestrating", reason: null, at: minute(0) });
  await appendWaveEvent(orchestrated, { kind: "task", key: "lone", taskId: record.id, sessionId: record.sessionId, at: minute(10) });
  const review = { round: 1, sessionId: null, agent: { tier: "small", model: "r", thinking: null }, verdict: "approved", status: "ok", findings: [], usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 }, wallMs: 1 };
  const taskReview = { key: "lone", taskId: record.id, tree: "t", base: "b", change: "c", contracts: null };
  await appendWaveEvent(orchestrated, { kind: "task_review", ...review, ...taskReview, at: minute(45) } as Parameters<typeof appendWaveEvent>[1]);
  await appendWaveEvent(orchestrated, { kind: "stage", stage: "reviewing", reason: null, at: minute(60) });

  type Wave = { id: string; timeToFirstTaskMs: number | null; averageCodersRunning: number | null; approvalToMergeMs: number | null; tasks: { approvalToMergeMs: number | null }[] };
  const report = (await callAction("plans.report", { plan: store })) as { waves: Wave[] };
  const waveOf = (id: string) => report.waves.find((wave) => wave.id === id)!;
  expect(waveOf(orchestrated)).toMatchObject({ timeToFirstTaskMs: 10 * 60_000, averageCodersRunning: 30 / 50, approvalToMergeMs: 5 * 60_000, tasks: [{ approvalToMergeMs: 5 * 60_000 }] });
  const untouched = report.waves.find((wave) => wave.id !== orchestrated)!;
  expect(untouched).toMatchObject({ timeToFirstTaskMs: null, averageCodersRunning: null, approvalToMergeMs: null });
});

test("plans.report and run/report.md hold the plan's summary: the last closings, migrations, each distinct decision, frictions and open points", async () => {
  const { repo, store, orchestrated, plain } = await planWithTwoWaves();
  const closing = (value: string) => ({ kind: "orchestrated", summary: "s", goal: "g", deviations: [`DEVIATION-${value}`], owner_changes: [`OWNER-${value}`], breaking: [`BREAKING-${value}`], limits: [`LIMIT-${value}`], follow_ups: [`FOLLOW-${value}`] }) as Parameters<typeof appendWaveEvent>[1];
  await appendWaveEvent(orchestrated, closing("OLD"));
  await appendWaveEvent(orchestrated, closing("NEW"));
  const mergedFrom = git(repo, "rev-parse", "HEAD");
  mkdirSync(join(repo, "scripts"));
  writeFileSync(join(repo, "scripts", "migrate-x.ts"), "\n");
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "chore: migrate");
  await appendWaveEvent(orchestrated, { kind: "merge", from: mergedFrom, to: git(repo, "rev-parse", "HEAD"), subjects: [] } as Parameters<typeof appendWaveEvent>[1]);
  const decisionsFact = (decisions: string[]) => ({ op: "add", path: "decisions", description: "d", text: decisionsFactText(decisions.map((decision) => ({ decision, reason: "why" }))) });
  await writePlanContract(store, waveContractName("plan/w1"), decisionsFact(["DECISION-A"]));
  await writePlanContract(store, waveContractName("plan/w1"), decisionsFact(["DECISION-A", "DECISION-B"]));
  await writePlanContract(store, waveContractName("plan/w2"), decisionsFact(["DECISION-B", "DECISION-C"]));
  for (const what of ["slow", "slower"]) await storeFeedback(store, { kind: "runtime", what, cost: null, suggestion: null, task: null, wave: plain, role: "coder" });
  const point = (id: string, state: "open" | "closed", file: string | null) => ({ id, kind: "risk" as const, state, text: `text-${id}`, file, line: file === null ? null : 7, waveId: orchestrated, wave: "plan/w1", task: null, why: null });
  await appendPoints(store, [point("p1", "open", "src/a.ts"), point("p2", "closed", null)]);

  const expected = [
    { title: "deviations", items: ["DEVIATION-NEW"] },
    { title: "owner changes", items: ["OWNER-NEW"] },
    { title: "breaking changes", items: ["BREAKING-NEW"] },
    { title: "limits", items: ["LIMIT-NEW"] },
    { title: "migrations", items: ["run once at deploy: bun scripts/migrate-x.ts"] },
    { title: "follow-ups", items: ["FOLLOW-NEW"] },
    { title: "decisions", items: ["DECISION-A", "DECISION-B", "DECISION-C"] },
    { title: "frictions", items: ["feedback: runtime 2"] },
    { title: "open points", items: ["risk: text-p1 (src/a.ts:7)"] },
  ];
  const { summary } = (await callAction("plans.report", { plan: store })) as { summary: unknown };
  expect(summary).toEqual(expected);
  await writePlanReport(store);
  const document = readFileSync(join(memoryStoreRoot(), store, "run", "report.md"), "utf8");
  for (const item of expected.flatMap((section) => section.items)) expect(document).toContain(`- ${item}\n`);
  expect(document).not.toContain("OLD");
});

/** `n` minutes after the machine cases' plan started. */
const machineMinute = (n: number) => new Date(Date.parse("2026-01-01T00:00:00.000Z") + n * 60_000).toISOString();
const launchFact = (agent: string, role: "coder" | "architect", wave: string | null, plan: string): Extract<RunFactInput, { fact: "launch" }> => ({
  fact: "launch", at: machineMinute(1), agent, role, wave, plan, model: null, provider: null, session: `session of ${agent}`, tier: null, thinking: null, release: null, parts: [],
});

test("plans.report and run/report.md answer what the plan cost each machine within its window, and its tasks' times with their discarded rounds", async () => {
  const { store, orchestrated, plain, lone } = await planWithTwoWaves();
  const minute = machineMinute;
  const usage = (cpuUserMs: number, memoryPeakBytes: number): MachineUsage => ({ cpuUserMs, cpuSystemMs: 0, cpuStalledMs: null, memoryPeakBytes, pidsPeak: 5 });
  const gibibyte = 2 ** 30;

  // One task whose first round, one dollar, was rejected by its gates.
  const record = { ...fakeRecord(lone, makeRepo(true, "coded")), wave: orchestrated, plan: store };
  await writeTask(record);
  const custom = (n: number, customType: string, data: object) => ({ type: "custom", customType, timestamp: minute(n), data });
  const modelCall = (n: number, total: number) => ({ type: "message", timestamp: minute(n), message: { role: "assistant", timestamp: Date.parse(minute(n - 5)), content: [{ type: "text", text: "done" }], usage: { input: 1, output: 1, cost: { total } } } });
  writeSession(record, [
    { ...TASK_ENTRY, timestamp: minute(1) },
    custom(2, "factory-round", { round: 1, trigger: "start" }), modelCall(10, 1),
    custom(20, "factory-round", { round: 2, trigger: "gates" }), modelCall(30, 2),
    custom(40, "factory-state", { state: "done", round: 2, reason: "" }),
  ]);
  await appendWaveEvent(orchestrated, { kind: "start", base: "abc", at: minute(0) } as Parameters<typeof appendWaveEvent>[1]);
  await appendWaveEvent(orchestrated, { kind: "task", key: "lone", taskId: record.id, sessionId: record.sessionId, at: minute(1) });

  const coder = launchFact(`coder:${lone}`, "coder", orchestrated, store);
  const architect = launchFact("architect:a", "architect", null, store);
  const foreign = launchFact("coder:other", "coder", crypto.randomUUID(), "another-plan");
  const reading = (session: string, n: number, cpuUserMs: number): RunFactInput => ({ fact: "agent_usage", at: minute(n), session, usage: usage(cpuUserMs, gibibyte) });
  const command = (startedAt: number, changes: object = {}): RunFactInput => ({
    fact: "command", wave: orchestrated, plan: store, task: "lone", agent: null, use: "check", command: "types", booking: { cores: 2, askedAt: minute(startedAt - 1), gotAt: minute(startedAt) },
    startedAt: minute(startedAt), endedAt: minute(startedAt + 1), exit: 0, limited: true, usage: usage(120_000, 2 * gibibyte), ...changes,
  });
  const sample = (n: number, cpuStalledShare: number): RunFactInput => ({
    fact: "machine_sample", at: minute(n), cpuStalledShare, memoryStalledShare: 0, memoryAvailableBytes: (n + 1) * gibibyte, heavy: { cpuStalledShare: 0.25, commands: 3 }, agents: { cpuStalledShare: null, running: 4 }, recorderCpuMs: 500,
  });
  const facts = [
    coder, reading(coder.session, 15, 10_000), reading(coder.session, 35, 25_000),
    architect, foreign, reading(foreign.session, 15, 99_000),
    command(5), command(25, { usage: usage(60_000, gibibyte) }), command(10, { machine: "beta", task: null }),
    command(130), command(5, { wave: foreign.wave, plan: foreign.plan }),
    sample(10, 0.2), sample(60, 0.6), sample(130, 1),
  ];
  for (const fact of facts) await recordRunFact({ machine: "alpha", ...fact });
  setSystemTime(new Date(minute(120)));
  try {
    await appendPlanEvent(store, { kind: "landed", target: "main", commit: "0123456789abcdef" });
  } finally {
    setSystemTime();
  }

  const { machine } = (await callAction("plans.report", { plan: store })) as { machine: PlanMachine };
  expect([machine.from, machine.to]).toEqual([minute(0), minute(120)]);
  expect(machine.machines.map((one) => one.machine).sort()).toEqual(["alpha", "beta"]);
  const alpha = machine.machines.find((one) => one.machine === "alpha")!;
  expect(alpha.commands).toMatchObject([{ use: "check", command: "types", runs: 2, runsPerHour: 1, cpuUserMs: 180_000, coresUsed: { median: 1.5 }, coreWaitMs: { median: 60_000 }, memoryPeakBytes: 2 * gibibyte, pidsPeak: 5 }]);
  expect(alpha.roles).toMatchObject({ coder: { count: 1, usage: { cpuUserMs: 25_000 } }, architect: { count: 1, unmeasured: 1 } });
  const subjectUsage = { agents: { usage: { cpuUserMs: 25_000 } }, commands: { count: 2, usage: { cpuUserMs: 180_000 } } };
  expect(alpha.tasks).toMatchObject([{ key: "lone", ...subjectUsage }]);
  expect(alpha.waves).toMatchObject([{ wave: orchestrated, tag: "plan/w1", ...subjectUsage }]);
  expect(alpha).toMatchObject({ stalled: { cpu: 0.4, heavyCpu: 0.25, agentsCpu: null, memory: 0 }, samples: 2, recorderCpuMs: 1000 });
  expect(machine.taskTimes).toMatchObject([{
    wave: orchestrated, key: "lone", modelMs: 10 * 60_000, testsMs: 2 * 60_000,
    rounds: [{ cause: "start", agentCpuMs: 10_000, commandCpuMs: 120_000, discarded: true }, { cause: "gates", agentCpuMs: 15_000, commandCpuMs: 60_000, discarded: false }],
    discarded: { rounds: 1, agentCpuMs: 10_000, commandCpuMs: 120_000, cost: 1 },
  }]);

  await writePlanReport(store);
  const document = readFileSync(join(memoryStoreRoot(), store, "run", "report.md"), "utf8");
  const figures = [
    "| check | types | 2 | 1.00 | 180.0 s | 1.50 / 1.95 | 60.0 s / 60.0 s | 2.00 GiB | 5 |",
    "| architect | 1 (1 unmeasured) | unknown | unknown | unknown |",
    "| plan/w1 lone | 1 | 25.0 s | 1.00 GiB | 5 | 2 | 180.0 s | 2.00 GiB | 5 |",
    `worst span: from ${minute(60)}: machine 60.0%, heavy commands 25.0%, agents unknown`,
    "lowest available memory: 11.00 GiB",
    "sampler: 1.0 s CPU over 2 samples",
    "plan/w1 lone: 2 rounds, 1 discarded (agent CPU 10.0 s, command CPU 120.0 s, cost $1.00)",
  ];
  for (const figure of figures) expect(document).toContain(figure);
  expect(document).toContain(`## plan/w2 (${plain.slice(0, 8)})`);
});

test("a plan without machine facts gets one line that says so, whatever else ran on the machine", async () => {
  const { store, orchestrated } = await planWithTwoWaves();
  await appendWaveEvent(orchestrated, { kind: "start", base: "abc", at: machineMinute(0) } as Parameters<typeof appendWaveEvent>[1]);
  await recordRunFact(launchFact("coder:other", "coder", crypto.randomUUID(), "another-plan"));
  await recordRunFact({ fact: "machine_sample", at: machineMinute(5), cpuStalledShare: 1, memoryStalledShare: null, memoryAvailableBytes: null, heavy: null, agents: null });

  expect(((await callAction("plans.report", { plan: store })) as { machine: unknown }).machine).toBeNull();
  await writePlanReport(store);
  const document = readFileSync(join(memoryStoreRoot(), store, "run", "report.md"), "utf8");
  expect(document).toContain("## Machine\n\n- unknown: no machine facts are recorded for this plan\n\n## plan/w1");
  for (const heading of ["Commands", "Task times", "Rounds"]) expect(document).not.toContain(heading);
});
