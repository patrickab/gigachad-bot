/**
 * The orchestrator's turns (`orchestrator.ts`) with the kit's fake `pi` as the child: the messages they are given and the
 * brief. The last test runs a turn as an engine thread (the Pi engine on harness-bridge's fake native Pi): a connected engine stays cached
 * per process, so it must stay last.
 */
import { beforeEach, expect } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, readlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { ORCHESTRATION_DONE_TOOL, ORCHESTRATOR_TURN_LOCK, orchestrationClosing, orchestratorHome, answerQuestion, relayChanges, ruleOn, runOrchestrator, untoldItems, writeChangelog, type OrchestratingSituation } from "./orchestrator.ts";
import { caseDir, caseTests, commitSettings, fakePiEngine, git, makeRepo, noted, TASK_ENTRY, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { writeTask } from "../task/tasks.ts";
import { lookReadingFolders } from "../pool/reading-folders.ts";
import { writeStore } from "../base/store-test-kit.ts";
import { lockFile, lockHeld } from "../base/lock.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { callAction } from "../core.ts";
import type { State, ThinkingLevel, Tier } from "../answers.ts";
import type { NewWaveEvent, WaveEvent } from "./wave-record.ts";
import { appendWaveEvent, appendWaveSync, createWave, readWave } from "./wave-store.ts";
import { fakePiPrompt, outsideReply, reply } from "../../../harness-bridge/test/support/fakePi.ts";
import { recordOrchestration, type OrchestrationDoneParams } from "../pi/reviewer-tool.ts";
import { agentConfigPath, resolveSettings, roleTier } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import { facts } from "../base/store.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { CONTRACT_DIR, waveContractName } from "./contracts.ts";
import { relayReason } from "./wave-build.ts";

useCoreFixture();
beforeEach(() => {
  Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores"), FAKE_ORCHESTRATION: "orchestrated" });
});

const test = caseTests();
const deps = { cancelled: () => false, signal: new AbortController().signal, log: () => {}, recordClosing: (handoff: unknown, ids: { wave: string; plan: string }) => recordOrchestration(handoff as OrchestrationDoneParams, ids) };

/**
 * A wave of the plan `plan` (default: its own) with goal `goal`, `events` in its log, declared `after` those waves; its
 * worktree a fresh repo whose base holds a file in each of `directories`.
 */
async function orchestrateableWave(goal: string, events: NewWaveEvent[], plan?: string, after?: string[], thinking?: ThinkingLevel, tag = "plan/w1", directories: string[] = []) {
  const id = crypto.randomUUID();
  const repo = makeRepo(true, `repo-${id}`);
  for (const directory of directories) {
    mkdirSync(join(repo, directory), { recursive: true });
    writeFileSync(join(repo, directory, "file.ts"), "");
    git(repo, "add", "-A");
    git(repo, "commit", "--quiet", "-m", directory);
  }
  const base = git(repo, "rev-parse", "main");
  git(repo, "branch", "main-plan-w1");
  const store = plan ?? `plan-${id}`;
  writeStore(join(caseDir, "stores"), store, { memories: {}, docs: {} });
  await createWave({ id, repo, tag, plan: store, title: "feat: w", request: "r", goal, branch: "main-plan-w1", target: "main", base, origin: null, createdAt: new Date().toISOString(), overrides: {}, ...(after === undefined ? {} : { after }), ...(thinking === undefined ? {} : { thinking }) });
  for (const event of events) await appendWaveEvent(id, event);
  return { id, repo };
}

async function orchestrate(id: string, repo: string, situation: Partial<OrchestratingSituation> = {}, planDocument: string | null = null) {
  const { fold } = await readWave(id);
  return runOrchestrator({ ...fold, plan: fold.plan as string }, planDocument, deps, { before: null, tasks: [], running: [], ...situation });
}

const briefOf = (id: string) => readFileSync(join(orchestratorHome(id).dir, "brief.md"), "utf8");

const lastPrompt = () => noted<{ prompt: string }>("reviewed").at(-1)?.prompt as string;
const toldEvents = async (id: string) => (await readWave(id)).events.filter((event): event is Extract<WaveEvent, { kind: "told" }> => event.kind === "told");
const lastLaunchedTurn = async (id: string) => (await readWave(id)).events.findLast((event): event is Extract<WaveEvent, { kind: "orchestrator_launch" }> => event.kind === "orchestrator_launch")?.turn;

test("messages reach the next turn once, with the question they answer", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", [
    { kind: "note", text: "QUESTION-1", taskId: null, by: "orchestrator" },
    { kind: "message", text: "ANSWER-1" },
  ]);
  await orchestrate(id, repo);
  const prompt = lastPrompt();
  for (const text of ["ANSWER-1", "QUESTION-1"]) expect(prompt).toContain(text);
  expect(await lastLaunchedTurn(id)).toBe("orchestrating");
  expect((await readWave(id)).events.at(-1)).toMatchObject({ kind: "told", count: 1 });
  await orchestrate(id, repo);
  expect(lastPrompt()).not.toContain("ANSWER-1");
  expect(await toldEvents(id)).toHaveLength(1);
}, 30_000);

test("a failed turn tells its messages again", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", [{ kind: "message", text: "ANSWER-2" }]);
  process.env.FAKE_PI_EXIT = "1";
  await orchestrate(id, repo);
  expect(await toldEvents(id)).toHaveLength(0);
  delete process.env.FAKE_PI_EXIT;
  await orchestrate(id, repo);
  expect(lastPrompt()).toContain("ANSWER-2");
}, 30_000);

/** A wave whose log holds a change by another wave's orchestrator (`FACT-OTHER`) and one by its own (`FACT-OWN`). */
async function waveWithContractChanges() {
  const change = (text: string) => [{ path: "run/contract/api/fact", old: null, new: text }];
  const wave = await orchestrateableWave("GOAL", []);
  await appendWaveEvent(wave.id, { kind: "contract", name: "api", paths: ["run/contract/api/fact"], changes: change("FACT-OTHER"), done: [], orchestrator: "other-wave" });
  await appendWaveEvent(wave.id, { kind: "contract", name: "api", paths: ["run/contract/api/fact"], changes: change("FACT-OWN"), done: [], orchestrator: wave.id });
  return wave;
}

test("contract changes of others reach the next turn once, its own never", async () => {
  const { id, repo } = await waveWithContractChanges();
  await orchestrate(id, repo);
  expect(lastPrompt()).toContain("FACT-OTHER");
  expect(lastPrompt()).not.toContain("FACT-OWN");
  expect((await toldEvents(id)).at(-1)).toMatchObject({ contracts: 1 });
  const { fold } = await readWave(id);
  await answerQuestion({ ...fold, plan: fold.plan as string }, { id: "task-1", key: "a", question: "Which?" }, deps);
  for (const text of ["FACT-OTHER", "FACT-OWN"]) expect(lastPrompt()).not.toContain(text);
}, 30_000);

test("a failed turn tells its contract changes again", async () => {
  const { id, repo } = await waveWithContractChanges();
  process.env.FAKE_PI_EXIT = "1";
  await orchestrate(id, repo);
  delete process.env.FAKE_PI_EXIT;
  await orchestrate(id, repo);
  expect(lastPrompt()).toContain("FACT-OTHER");
}, 30_000);

/** relayChanges on a wave whose log holds a message and another wave's contract change, neither told. */
const relay = async () => {
  const { id, repo } = await waveWithContractChanges();
  await appendWaveEvent(id, { kind: "message", text: "RELAY-MESSAGE" });
  const { fold } = await readWave(id);
  const relayed = await relayChanges({ ...fold, plan: fold.plan as string }, [{ key: "api-task", title: "t", state: "running" }], "REASON", deps);
  return { id, relayed };
};

test("relayChanges: a turn that ran tells the message and the contract change", async () => {
  const { id, relayed } = await relay();
  expect(relayed).toBe(true);
  const prompt = lastPrompt();
  for (const text of ["RELAY-MESSAGE", "FACT-OTHER", "api-task"]) expect(prompt).toContain(text);
  expect(await lastLaunchedTurn(id)).toBe("relaying");
  expect((await toldEvents(id)).at(-1)).toMatchObject({ count: 1, contracts: 1 });
  expect((await readWave(id)).events.findLast((event) => event.kind === "orchestrated")).toMatchObject({ summary: "orchestrated", goal: "GOAL" });
}, 30_000);

test("relayChanges: a failed turn answers false and tells nothing", async () => {
  process.env.FAKE_PI_EXIT = "1";
  const { id, relayed } = await relay();
  delete process.env.FAKE_PI_EXIT;
  expect(relayed).toBe(false);
  expect(await toldEvents(id)).toHaveLength(0);
}, 30_000);

/** Adds to the wave `waveId` the started task `key`, resting `state`, its coder's report `report`; `later` entries follow in its session. */
async function reportedTask(waveId: string, repo: string, key: string, report: string, state: State, later: object[] = []): Promise<void> {
  const id = crypto.randomUUID();
  const record = { id, repo, branch: `task-${key}`, title: `feat: ${key}`, sessionId: `session-${id}`, sessionDir: join(caseDir, "sessions"), createdAt: new Date().toISOString(), tag: "plan/w1", plan: null, wave: waveId, origin: null, start: "" };
  await writeTask(record);
  const rested = { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:01:00.000Z", data: { state, round: 1, reason: null } };
  const reported = { type: "message", timestamp: "2026-01-01T00:00:30.000Z", message: { role: "assistant", content: [{ type: "text", text: report }], stopReason: "stop" } };
  writeSession(record, [TASK_ENTRY, reported, rested, ...later]);
  await appendWaveEvent(waveId, { kind: "tasks", tasks: [{ key, title: record.title, request: "r", after: [], id }] });
  await appendWaveEvent(waveId, { kind: "task", key, taskId: id, sessionId: record.sessionId });
}

const SINCE_HEADING = "## Since your last turn (oldest first)";

/** relayChanges on a wave whose only untold item is the handoff `HANDOFF-TEXT` of `api-task`, whose review still runs. */
const relayHandoff = async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await reportedTask(id, repo, "api-task", "Done.\n## Handoff\nHANDOFF-TEXT", "reviewing");
  const { fold } = await readWave(id);
  const relayed = await relayChanges({ ...fold, plan: fold.plan as string }, [{ key: "api-task", title: "t", state: "reviewing" }], "REASON", deps);
  return { id, fold, relayed };
};

test("relayChanges: a reviewing task's handoff reaches the turn under its heading once", async () => {
  const { id, fold, relayed } = await relayHandoff();
  expect(relayed).toBe(true);
  const prompt = lastPrompt();
  const headingAt = prompt.indexOf(SINCE_HEADING);
  expect(headingAt).toBeGreaterThan(-1);
  expect(prompt.indexOf("HANDOFF-TEXT")).toBeGreaterThan(headingAt);
  expect((await toldEvents(id)).at(-1)).toMatchObject({ handoffs: ["api-task"] });
  await answerQuestion({ ...fold, plan: fold.plan as string }, { id: "task-1", key: "a", question: "Which?" }, deps);
  expect(lastPrompt()).not.toContain("HANDOFF-TEXT");
}, 30_000);

test("a turn opens with everything untold, oldest first, before its own text", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await reportedTask(id, repo, "api-task", "Done.\n## Handoff\nHANDOFF-TEXT", "reviewing");
  await appendWaveSync(id, { at: "2026-01-01T00:00:10.000Z", commit: "c", message: "SYNC-TEXT" });
  await appendWaveEvent(id, { kind: "message", text: "MESSAGE-TEXT" });
  const { fold } = await readWave(id);
  await answerQuestion({ ...fold, plan: fold.plan as string }, { id: "task-1", key: "a", question: "WHICH-TABLE" }, deps);
  const prompt = lastPrompt();
  const positions = [SINCE_HEADING, "SYNC-TEXT", "HANDOFF-TEXT", "MESSAGE-TEXT", "WHICH-TABLE"].map((text) => prompt.indexOf(text));
  expect(positions[0]).toBeGreaterThan(-1);
  expect(positions).toEqual(positions.toSorted((left, right) => left - right));
}, 30_000);

test("a handoff's limit runs from its first report, through every later round", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  const reportedAt = Date.parse("2026-01-01T00:00:30.000Z");
  const at = (minutes: number) => new Date(reportedAt + minutes * 60_000).toISOString();
  const state = (minutes: number, name: State, round: number) => ({ type: "custom", customType: "factory-state", timestamp: at(minutes), data: { state: name, round, reason: null } });
  const report = (minutes: number, text: string) => ({ type: "message", timestamp: at(minutes), message: { role: "assistant", content: [{ type: "text", text }], stopReason: "stop" } });
  // Rejected at 8, its round ended at 16, rejected again at 24: the coder is in its third round.
  const rounds = [state(8, "running", 2), report(16, "Fixed.\nHandoff: NEW"), state(16, "reviewing", 2), state(24, "running", 3), { ...report(25, ""), message: { role: "user", content: "Fix it" } }];
  await reportedTask(id, repo, "a", "Done.\nHandoff: OLD", "reviewing", rounds);
  await reportedTask(id, repo, "b", "Working.", "running");
  const { fold, events } = await readWave(id);
  const untold = await untoldItems(fold, events);
  expect(untold.handoffs).toMatchObject([{ key: "a", handoff: "NEW", at: at(0) }]);
  const states = new Map<string, State>([["a", "running"], ["b", "running"]]);
  const reasonAt = (minutes: number) => relayReason(fold, states, events, untold, reportedAt + minutes * 60_000);
  expect(reasonAt(9)).toBeNull();
  expect(reasonAt(10)).toContain("long enough");
}, 30_000);

test("a done task without a handoff is told as (no handoff); a running one without and a cancelled one are not", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await reportedTask(id, repo, "done-task", "Done.", "done");
  await reportedTask(id, repo, "running-task", "Working.", "running");
  await reportedTask(id, repo, "cancelled-task", "Stopped.\n## Handoff\nCANCELLED-HANDOFF", "cancelled");
  await orchestrate(id, repo);
  const handoffSection = lastPrompt().slice(lastPrompt().indexOf(SINCE_HEADING));
  expect(handoffSection).toContain("(no handoff)");
  expect(handoffSection).not.toContain("CANCELLED-HANDOFF");
  expect((await toldEvents(id)).at(-1)?.handoffs).toEqual(["done-task"]);
}, 30_000);

test("relayChanges: a failed turn gives the handoff again", async () => {
  process.env.FAKE_PI_EXIT = "1";
  const { id, fold, relayed } = await relayHandoff();
  delete process.env.FAKE_PI_EXIT;
  expect([relayed, await toldEvents(id)]).toEqual([false, []]);
  await answerQuestion({ ...fold, plan: fold.plan as string }, { id: "task-1", key: "a", question: "Which?" }, deps);
  expect(lastPrompt()).toContain("HANDOFF-TEXT");
}, 30_000);

test("a sync with a message makes a relay due and reaches one turn's prompt exactly once; a null message makes no turn", async () => {
  const { id } = await orchestrateableWave("GOAL", []);
  const isRelayDue = async () => {
    const { fold, events } = await readWave(id);
    return !(await untoldItems(fold, events)).isEmpty;
  };
  const sync = (message: string | null) => appendWaveSync(id, { at: new Date().toISOString(), commit: "c", message });
  await sync(null);
  expect(await isRelayDue()).toBe(false);
  await sync("SYNC-MESSAGE");
  expect(await isRelayDue()).toBe(true);
  const { fold } = await readWave(id);
  const planned = { ...fold, plan: fold.plan as string };
  expect(await relayChanges(planned, [{ key: "api-task", title: "t", state: "pending" }], "REASON", deps)).toBe(true);
  expect(lastPrompt()).toContain("SYNC-MESSAGE");
  expect(await isRelayDue()).toBe(false);
  await answerQuestion(planned, { id: "task-1", key: "a", question: "Which?" }, deps);
  expect(lastPrompt()).not.toContain("SYNC-MESSAGE");
}, 30_000);

test("a question turn is given the messages too", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", [{ kind: "message", text: "ANSWER-3" }]);
  const { fold } = await readWave(id);
  await answerQuestion({ ...fold, plan: fold.plan as string }, { id: "task-1", key: "a", question: "Which?" }, deps);
  const prompt = lastPrompt();
  expect(prompt).toContain("ANSWER-3");
  expect(await lastLaunchedTurn(id)).toEqual({ task: "a", question: "Which?" });
}, 30_000);
test("each wave of a plan has its own orchestrator session and brief, none in the plan's store", async () => {
  const a = await orchestrateableWave("GOAL-A", [], "plan-shared");
  const b = await orchestrateableWave("GOAL-B", [], "plan-shared");
  await orchestrate(a.id, a.repo);
  const { fold } = await readWave(a.id);
  await answerQuestion({ ...fold, plan: "plan-shared" }, { id: "task-1", key: "a", question: "Which?" }, deps);
  await orchestrate(b.id, b.repo);
  for (const id of [a.id, b.id]) {
    const files = readdirSync(orchestratorHome(id).dir);
    expect(files.filter((name) => name.endsWith(".jsonl"))).toHaveLength(1);
    expect(files).toContain("brief.md");
  }
  expect(existsSync(join(memoryStoreRoot(), "plan-shared", "run", "orchestrator"))).toBe(false);
}, 30_000);

test("a wave's orchestrating turn does not wait for another wave's running turn", async () => {
  const a = await orchestrateableWave("GOAL-A", [], "plan-shared");
  const b = await orchestrateableWave("GOAL-B", [], "plan-shared");
  await lockFile(join(orchestratorHome(a.id).dir, ORCHESTRATOR_TURN_LOCK), "a turn of A runs");
  expect(await orchestrate(b.id, b.repo)).toMatchObject({ closing: { summary: "orchestrated" } });
}, 30_000);
/** The system prompt file of the orchestrator of wave `id`. */
const systemPromptFile = (id: string): string => join(orchestratorHome(id).dir, "system-prompt.md");
test("two waves of one repository from the same base run in its reading folder with byte-identical system prompt files", async () => {
  const first = await orchestrateableWave("GOAL", []);
  const { fold } = await readWave(first.id);
  const secondId = crypto.randomUUID();
  await createWave({ ...fold, id: secondId, tag: "plan/w2", plan: fold.plan as string, origin: null, createdAt: new Date().toISOString(), overrides: {} });
  const files: string[] = [];
  for (const id of [first.id, secondId]) {
    await orchestrate(id, first.repo);
    files.push(systemPromptFile(id));
    const { dir } = orchestratorHome(id);
    const session = readdirSync(dir).find((name) => name.endsWith(".jsonl")) as string;
    const header = JSON.parse(readFileSync(join(dir, session), "utf8").split("\n")[0]);
    expect((await lookReadingFolders()).slots.map((entry) => entry.slot.dir)).toEqual([readlinkSync(header.cwd)]);
    expect(files.at(-1)?.startsWith(dir)).toBe(true);
  }
  expect(readFileSync(files[0], "utf8")).toContain("## The map's index");
  expect(readFileSync(files[0], "utf8")).toBe(readFileSync(files[1], "utf8"));
}, 30_000);
test("the brief puts the parts shared by the plan's waves first and the wave's own part last", async () => {
  const store = `plan-${crypto.randomUUID()}`;
  const before = await orchestrateableWave("GOAL", [{ kind: "contract", name: "api", paths: ["run/contract/api/f"], changes: [], done: [] }], store);
  const { id, repo } = await orchestrateableWave("OWN-GOAL", [{ kind: "contract", name: "own", paths: ["run/contract/own/f"], changes: [], done: [] }], store, [before.id], undefined, "plan/w2");
  await appendWaveEvent(id, { at: new Date().toISOString(), kind: "update", specifications: ["g1"] });
  writeStore(join(caseDir, "stores"), store, { memories: { "run/contract/api/f": ["PRED-FACT"], "run/contract/own/f": ["OWN-FACT"] }, docs: {} });
  await orchestrate(id, repo, {}, "PLAN-DOC");
  const brief = briefOf(id);
  const waveStart = brief.indexOf("# Wave plan/w2");
  const shared = brief.slice(0, waveStart);
  const sharedOrder = ["## The plan", "PLAN-DOC", "## The contracts of the waves you come after", "PRED-FACT", "## Your contracts", "OWN-FACT"].map((text) => shared.indexOf(text));
  expect(sharedOrder.every((position, index) => position >= 0 && (index === 0 || position > sharedOrder[index - 1]))).toBe(true);
  for (const text of ["plan/w2", repo, "The wave serves the specifications"]) expect(shared).not.toContain(text);
  for (const text of ["OWN-GOAL", "The wave serves the specifications: g1", "## What runs now", "## The plan's scouts", "The wave's own contract"]) expect(brief.indexOf(text)).toBeGreaterThan(waveStart);
}, 30_000);
test("the brief's free pi-slots count no slot for the orchestrator's own turn", async () => {
  process.env.FACTORY_PI_SLOTS = "3";
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await orchestrate(id, repo);
  expect(briefOf(id)).toContain("Free pi-slots: 3 of 3.\n");
}, 30_000);
test("the changelog turn answers the orchestrator's text as the entry", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await orchestrate(id, repo);
  const { fold } = await readWave(id);

  const entry = await writeChangelog({ ...fold, plan: fold.plan as string }, deps);

  expect(lastPrompt()).toContain("Write its changelog entry");
  expect(await lastLaunchedTurn(id)).toBe("changelog");
  expect(typeof entry).toBe("string");
}, 30_000);

test("every kind of turn runs at its wave's level", async () => {
  const cases: [ThinkingLevel | undefined, string][] = [["low", "low"], ["high", "high"], [undefined, "medium"]];
  const lastThinking = () => noted<{ type: string; level: string }>("rpc").findLast((command) => command.type === "set_thinking_level")?.level as string;
  for (const [thinking, expected] of cases) {
    const { id, repo } = await orchestrateableWave("GOAL", [], undefined, undefined, thinking);
    const { fold } = await readWave(id);
    const planned = { ...fold, plan: fold.plan as string };
    const levels: string[] = [];
    await orchestrate(id, repo);
    levels.push(lastThinking());
    await answerQuestion(planned, { id: "task-1", key: "a", question: "Which?" }, deps);
    levels.push(lastThinking());
    await ruleOn(planned, { id: "task-1", key: "a" }, "blocked", deps);
    levels.push(lastThinking());
    await ruleOn(planned, null, "rejected", deps);
    levels.push(lastThinking());
    expect(levels).toEqual([expected, expected, expected, expected]);
  }
}, 60_000);
test("a turn runs on the orchestrator role tier when the goal names a path of the map, else on huge, and records that tier and model", async () => {
  const defaults = resolveSettings([]);
  const cases: [string, Partial<Record<"orchestrator", Tier>>, Tier][] = [
    ["Change src/app/main.ts", {}, roleTier(defaults, "orchestrator")],
    ["Change src/app/", { orchestrator: "small" }, "small"],
    ["Make it faster", {}, "huge"],
    ["Make it faster, see docs/missing.md", { orchestrator: "small" }, "huge"],
  ];
  expect(roleTier(defaults, "orchestrator")).toBe("big");
  const lastModel = () => noted<{ type: string; provider: string; modelId: string }>("rpc").findLast((command) => command.type === "set_model");
  for (const [goal, roles, tier] of cases) {
    const { id, repo } = await orchestrateableWave(goal, [], undefined, undefined, undefined, "plan/w1", ["src/app"]);
    if (roles.orchestrator !== undefined) commitSettings(repo, { roles: { orchestrator: roles.orchestrator } });
    const { fold } = await readWave(id);
    const planned = { ...fold, plan: fold.plan as string };
    await orchestrate(id, repo);
    await answerQuestion(planned, { id: "task-1", key: "a", question: "Which?" }, deps);
    await ruleOn(planned, null, "rejected", deps);
    const model = defaults.models[tier];
    const launches = (await readWave(id)).events.filter((event): event is Extract<WaveEvent, { kind: "orchestrator_launch" }> => event.kind === "orchestrator_launch");
    expect(launches.map((launch) => [launch.agent?.tier, launch.agent?.model])).toEqual([[tier, model], [tier, model], [tier, model]]);
    const launched = lastModel();
    expect(`${launched?.provider}/${launched?.modelId}`).toBe(model);
  }
}, 60_000);
test("orchestrationClosing answers the last successful orchestration_done, missing lists (an older closing's limits and owner_notes too) as []", () => {
  const done = (details: object, isError = false) => ({ type: "tool_execution_end", toolName: ORCHESTRATION_DONE_TOOL, isError, result: { details } });
  const full = { summary: "s1", deviations: ["d"], owner_changes: ["o"], breaking: ["b"], follow_ups: ["f"], limits: ["l"], owner_notes: [{ section: "limits" as const, text: "l" }] };
  expect(orchestrationClosing([])).toBeNull();
  expect(orchestrationClosing([done({ summary: "s0", deviations: ["old"] }), done(full), done({ summary: "bad" }, true)] as never)).toEqual(full);
  expect(orchestrationClosing([done({ summary: "s" })] as never)).toEqual({ summary: "s", deviations: [], owner_changes: [], breaking: [], follow_ups: [], limits: [], owner_notes: [] });
});

/** A model the fake Pi harness offers. */
const FAKE_PI_MODEL_ID = "fake/echo";

async function stopToolServer(): Promise<void> {
  const { lock } = toolServerPaths();
  const pid = Number(readFileSync(lock, "utf8").split(" ")[0]);
  await stopProcesses(async () => ((await lockHeld(lock)) ? [pid] : []), "the tool server");
}

// Last in the file: from here on this process's engine stays connected (see the header).
test("an orchestrating turn as a thread ends with its closing handoff, its decisions in the wave contract", async () => {
  const pi = fakePiEngine(caseDir);
  try {
    writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: true }));
    const handoff = {
      summary: "THREAD-SUMMARY",
      decisions: [{ decision: "THREAD-DECISION", reason: "THREAD-REASON" }],
      limits: [{ text: "OWNER-LIMIT", audience: "owner" }],
      deviations: [{ text: "INTERNAL-DEVIATION", audience: "internal" }],
    };
    const heldBy = join(caseDir, "answer-released");
    // A supervisor's message reaches the turn's prompt, so it carries the fake harness's script.
    const { id, repo } = await orchestrateableWave("GOAL", [{ kind: "message", text: fakePiPrompt(reply(JSON.stringify(handoff)), outsideReply("- ASIDE-ENTRY", { heldBy })) }]);
    const { fold } = await readWave(id);
    // A plan's store, as `plans` declares it: its contracts live under run/.
    writeStore(join(caseDir, "stores"), fold.plan as string, { memories: {}, docs: {}, dirs: ["run"] });
    // "GOAL" names no path of the map, so the turn runs on huge.
    commitSettings(repo, { models: { huge: FAKE_PI_MODEL_ID } });
    const run = await orchestrate(id, repo);

    expect(run?.closing).toEqual({ summary: "THREAD-SUMMARY", deviations: ["INTERNAL-DEVIATION"], owner_changes: [], breaking: [], follow_ups: [], limits: ["OWNER-LIMIT"], owner_notes: [{ section: "limits", text: "OWNER-LIMIT" }] });
    const decisions = await facts(fold.plan as string, `${CONTRACT_DIR}/${waveContractName(fold.tag)}/decisions`);
    expect(decisions.map((fact) => fact.text).join("\n")).toContain("THREAD-DECISION");

    const { fold: orchestrated } = await readWave(id);
    const planned = { ...orchestrated, plan: orchestrated.plan as string };
    const stop = new AbortController();
    const cutShort = writeChangelog(planned, { ...deps, signal: stop.signal });
    while (!existsSync(`${heldBy}.asked`)) await Bun.sleep(20);
    stop.abort();
    expect(await cutShort).toBeNull();

    writeFileSync(heldBy, "");
    expect(await writeChangelog(planned, deps)).toBe("- ASIDE-ENTRY");
    expect(await lastLaunchedTurn(id)).toBe("orchestrating");
  } finally {
    await stopToolServer();
    await pi.stop();
  }
}, 120_000);
