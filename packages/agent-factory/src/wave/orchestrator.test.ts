/**
 * The orchestrator's turns (`orchestrator.ts`): the messages they are given and the brief. The agent is played in the test
 * process (`in-process-agents-test-kit.ts`), but for the last test, whose turns run on harness-bridge's fake native Pi.
 */
import { beforeEach, describe, expect, spyOn } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, readlinkSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { ORCHESTRATOR_TURN_LOCK, orchestratorHome, relayChanges, ruleOn, runOrchestrator, untoldItems, writeChangelog, type OrchestratingSituation, type WaveTexts } from "./orchestrator.ts";
import { caseTests, commitSettings, git, noted, playQuota, prompts } from "../base/base-test-kit.ts";
import { caseDir, handOverEntry, makeRepo, setMachine, TASK_ENTRY, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { writeTask } from "../task/tasks.ts";
import { lookReadingFolders } from "../pool/reading-folders.ts";
import { writeStore } from "../base/store-test-kit.ts";
import { sessionThreads } from "../agents/agent-runs.ts";
import { RULE_ON_FINDINGS, type Finding, type WaveChangelog } from "agent-definitions/contracts";
import { openHandOver, takeHandOver } from "../agents/hand-over.ts";
import { readThreadRecord, threadRecordPath } from "../agents/tool-server.ts";
import * as threadTranscript from "../agents/thread-transcript.ts";
import { agentSessionEntries } from "../agents/thread-transcript.ts";
import { messageText, reviewFeedback, type RecordedReview } from "../task/state.ts";
import { isRecord, NO_USAGE } from "../base/util.ts";
import { lockFile } from "../base/lock.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { ACTIONS } from "../core.ts";
import { ROLES } from "../agents/agent-roles.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { isActingCall } from "./orchestrator-session.ts";
import type { Standstill, State, ThinkingLevel, Tier, WaveOverrides } from "../answers.ts";
import type { NewWaveEvent, WaveEvent } from "./wave-record.ts";
import { appendWaveEvent, appendWaveSync, createWave, readWave, wavePokePath } from "./wave-store.ts";
import { callServerTool, failingTurn, fakePiPrompt, outsideReply, readFileToolCall, reply, toolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { resolveSettings, roleTier } from "../base/settings.ts";
import { runWave } from "./wave-runner.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { surroundingsText } from "../views/plan-answer.ts";
import { addGoal, goalWave, REVIEWER, setBuilt } from "./wave-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { facts } from "../base/store.ts";
import { CONTRACT_DIR, decisionsFactText, waveContractName, writeWaveContract } from "./contracts.ts";
import * as orchestrationClosing from "./orchestration-closing.ts";
import { checkOrchestration, recordOrchestration } from "./orchestration-closing.ts";
import { relayReason } from "./wave-build.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";

const agents = useInProcessAgents();
useInProcessRunners();
useCoreFixture();
beforeEach(() => {
  Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores"), FAKE_ORCHESTRATION: "orchestrated" });
});

const test = caseTests();
const deps = { cancelled: () => false, signal: new AbortController().signal, log: () => {} };

/**
 * A wave of the plan `plan` (default: its own) with goal `goal`, `events` in its log, declared `after` those waves; its
 * worktree a fresh repo whose base holds a file in each of `directories`; `overrides`: the settings stored with it.
 */
async function orchestrateableWave(goal: string, events: NewWaveEvent[], plan?: string, after?: string[], thinking?: ThinkingLevel, tag = "plan/w1", directories: string[] = [], overrides: WaveOverrides = {}, declared: object = {}) {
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
  // The orchestrator's closing writes its decisions under `run/`.
  writeStore(join(caseDir, "stores"), store, { memories: {}, docs: {}, dirs: ["run"] });
  await createWave({ id, repo, tag, plan: store, title: "feat: w", request: "r", goal, branch: "main-plan-w1", target: "main", base, origin: null, createdAt: new Date().toISOString(), overrides, ...(after === undefined ? {} : { after }), ...(thinking === undefined ? {} : { thinking }), ...declared });
  for (const event of events) await appendWaveEvent(id, event);
  return { id, repo };
}

async function orchestrate(id: string, repo: string, situation: Partial<OrchestratingSituation> = {}) {
  const { fold } = await readWave(id);
  const planned = { ...fold, plan: fold.plan as string };
  return runOrchestrator(planned, await surroundingsText(planned), deps, { reason: "started", before: null, tasks: [], running: [], ...situation });
}

/** A relay turn on the wave `id` as it is now. */
async function relay(id: string, because = "REASON") {
  const { fold } = await readWave(id);
  return relayChanges({ ...fold, plan: fold.plan as string }, [], { reason: "pool_message", because }, deps);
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

/** A wave whose log holds a change by another wave's orchestrator (`FACT-OTHER`) and one by its own (`FACT-OWN`). */
async function waveWithContractChanges() {
  const change = (text: string) => [{ path: "run/contract/api/fact", old: null, new: text }];
  const wave = await orchestrateableWave("GOAL", []);
  await appendWaveEvent(wave.id, { kind: "contract", name: "api", paths: ["run/contract/api/fact"], changes: change("FACT-OTHER"), done: [], orchestrator: "other-wave" });
  await appendWaveEvent(wave.id, { kind: "contract", name: "api", paths: ["run/contract/api/fact"], changes: change("FACT-OWN"), done: [], orchestrator: wave.id });
  return wave;
}

/** The coder's last message `text`. */
const prose = (text: string, timestamp = "2026-01-01T00:00:30.000Z") => ({ type: "message", timestamp, message: { role: "assistant", content: [{ type: "text", text }], stopReason: "stop" } });

/** Adds to the wave `waveId` the started task `key`, resting `state`, its coder's report the entry `reported`; `later` entries follow in its session. */
async function reportedTask(waveId: string, repo: string, key: string, reported: object, state: State, later: object[] = []): Promise<void> {
  const id = crypto.randomUUID();
  const record = { id, repo, branch: `task-${key}`, title: `feat: ${key}`, sessionId: `session-${id}`, sessionDir: join(caseDir, "sessions"), createdAt: new Date().toISOString(), tag: "plan/w1", plan: null, wave: waveId, origin: null, start: "" };
  await writeTask(record);
  const rested = { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:01:00.000Z", data: { state, round: 1, reason: null } };
  writeSession(record, [TASK_ENTRY, reported, rested, ...later]);
  await appendWaveEvent(waveId, { kind: "tasks", tasks: [{ key, title: record.title, request: "r", after: [], id }] });
  await appendWaveEvent(waveId, { kind: "task", key, taskId: id, sessionId: record.sessionId });
}

const SINCE_HEADING = "## Since your last turn (oldest first)";

/** What a relay turn on the wave of `relayUntold` tells. */
const UNTOLD_TEXTS = ["RELAY-MESSAGE", "FACT-OTHER", "HANDOFF-TEXT"];

/** relayChanges on a wave with an untold message, contract change of another wave and handoff of `api-task`, whose review still runs. */
const relayUntold = async () => {
  const { id, repo } = await waveWithContractChanges();
  await appendWaveEvent(id, { kind: "stage", stage: "building", reason: null });
  await appendWaveEvent(id, { kind: "message", text: "RELAY-MESSAGE" });
  await reportedTask(id, repo, "api-task", handOverEntry({ done: "HANDOFF-TEXT" }), "reviewing");
  const { fold } = await readWave(id);
  const relayed = await relayChanges({ ...fold, plan: fold.plan as string }, [{ key: "api-task", title: "t", state: "reviewing" }], { reason: "supervisor_message", because: "REASON" }, deps);
  return { id, relayed };
};

test("relayChanges: a message, another wave's contract change and a reviewing task's handoff reach the turn under its heading once, the wave's own change never", async () => {
  const { id, relayed } = await relayUntold();
  expect(relayed).toBe(true);
  const prompt = lastPrompt();
  const headingAt = prompt.indexOf(SINCE_HEADING);
  expect(headingAt).toBeGreaterThan(-1);
  for (const text of UNTOLD_TEXTS) expect(prompt.indexOf(text)).toBeGreaterThan(headingAt);
  expect(prompt).not.toContain("FACT-OWN");
  expect(prompt.slice(prompt.indexOf("## This turn"))).toContain("api-task");
  expect(await lastLaunchedTurn(id)).toBe("relaying");
  expect((await toldEvents(id)).at(-1)).toMatchObject({ count: 1, contracts: 1, handoffs: ["api-task"] });
  expect((await readWave(id)).events.findLast((event) => event.kind === "orchestrated")).toMatchObject({ summary: "orchestrated", goal: "GOAL" });
  await relay(id);
  for (const text of [...UNTOLD_TEXTS, "FACT-OWN"]) expect(lastPrompt()).not.toContain(text);
}, 30_000);

test("a turn opens with everything untold, oldest first, before its own text", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await reportedTask(id, repo, "api-task", handOverEntry({ done: "HANDOFF-TEXT" }), "reviewing");
  await appendWaveSync(id, { at: "2026-01-01T00:00:10.000Z", commit: "c", message: "SYNC-TEXT" });
  await appendWaveEvent(id, { kind: "message", text: "MESSAGE-TEXT" });
  await relay(id, "WHY-WOKEN");
  const prompt = lastPrompt();
  const positions = [SINCE_HEADING, "SYNC-TEXT", "HANDOFF-TEXT", "MESSAGE-TEXT", "WHY-WOKEN"].map((text) => prompt.indexOf(text));
  expect(positions[0]).toBeGreaterThan(-1);
  expect(positions).toEqual(positions.toSorted((left, right) => left - right));
}, 30_000);

test("a handoff's limit runs from its first report, through every later round", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  const reportedAt = Date.parse("2026-01-01T00:00:30.000Z");
  const at = (minutes: number) => new Date(reportedAt + minutes * 60_000).toISOString();
  const state = (minutes: number, name: State, round: number) => ({ type: "custom", customType: "factory-state", timestamp: at(minutes), data: { state: name, round, reason: null } });
  // Rejected at 8, its round ended at 16, rejected again at 24: the coder is in its third round.
  const rounds = [state(8, "running", 2), handOverEntry({ done: "NEW" }, at(16)), state(16, "reviewing", 2), state(24, "running", 3), { type: "message", timestamp: at(25), message: { role: "user", content: "Fix it" } }];
  await reportedTask(id, repo, "a", handOverEntry({ done: "OLD" }), "reviewing", rounds);
  await reportedTask(id, repo, "b", prose("Working."), "running");
  const { fold, events } = await readWave(id);
  const untold = await untoldItems(fold, events);
  expect(untold.handoffs.map(({ key, handoff, at }) => [key, handoff.includes("NEW"), handoff.includes("OLD"), at])).toEqual([["a", true, false, at(0)]]);
  const states = new Map<string, State>([["a", "running"], ["b", "running"]]);
  const reasonAt = (minutes: number) => relayReason(fold, states, events, untold, reportedAt + minutes * 60_000);
  expect(reasonAt(9)).toBeNull();
  expect(reasonAt(10)).toMatchObject({ reason: "handoff_overdue", because: expect.stringContaining("long enough") });
}, 30_000);

test("a done task is told with its coder's hand-over, without one with its whole final message, or as (no handoff) when it wrote nothing; a running one in prose and a cancelled one are not", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await reportedTask(id, repo, "prose-task", prose("VERDICT\n\nHandoff: MEASUREMENT"), "done");
  await reportedTask(id, repo, "later-message-task", handOverEntry({ done: "BUILT", open_points: ["UNDECIDED"], findings: [{ finding: "p1", answer: "rejected", reason: "NOT-VALID" }] }), "done", [prose("FINAL-MESSAGE", "2026-01-01T00:02:00.000Z")]);
  await reportedTask(id, repo, "silent-task", prose(""), "done");
  await reportedTask(id, repo, "running-task", prose("Working.\nHandoff: EARLY"), "running");
  await reportedTask(id, repo, "cancelled-task", handOverEntry({ done: "CANCELLED-HANDOFF" }), "cancelled");
  await orchestrate(id, repo);
  const handoffSection = lastPrompt().slice(lastPrompt().indexOf(SINCE_HEADING));
  for (const text of ["VERDICT\n\nHandoff: MEASUREMENT", "BUILT", "UNDECIDED", "p1", "NOT-VALID", "FINAL-MESSAGE"]) expect(handoffSection).toContain(text);
  expect(handoffSection.split("(no handoff)")).toHaveLength(2);
  expect(handoffSection).not.toContain("Working.");
  expect(handoffSection).not.toContain("CANCELLED-HANDOFF");
  expect((await toldEvents(id)).at(-1)?.handoffs).toEqual(["prose-task", "later-message-task", "silent-task"]);
}, 30_000);

test("a hand-over too long for a turn is cut, yet keeps all it leaves open", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  const long = "x".repeat(20_000);
  const handOver = handOverEntry({
    done: `${long}DONE-END${long}`,
    open_points: ["UNDECIDED"],
    findings: [{ finding: "p1", answer: "fixed", reason: long }, { finding: "p2", answer: "left_open", reason: "TOO-LARGE" }],
    unfinished: { files: [{ path: "a.ts", state: "HALF-DONE" }], next_steps: ["NEXT-STEP"] },
  });
  await reportedTask(id, repo, "long-task", handOver, "done", [prose(long, "2026-01-01T00:02:00.000Z")]);
  await orchestrate(id, repo);
  for (const text of ["UNDECIDED", "TOO-LARGE", "HALF-DONE", "NEXT-STEP", "report-long-task.md"]) expect(lastPrompt()).toContain(text);
  expect(lastPrompt()).not.toContain("DONE-END");
}, 30_000);

test("relayChanges: a failed turn answers false and tells nothing: the next turn is given the message, the contract change and the handoff again", async () => {
  process.env.FAKE_PI_EXIT = "1";
  const { id, relayed } = await relayUntold();
  delete process.env.FAKE_PI_EXIT;
  expect([relayed, await toldEvents(id)]).toEqual([false, []]);
  await relay(id);
  for (const text of UNTOLD_TEXTS) expect(lastPrompt()).toContain(text);
}, 30_000);

test("relayChanges: only a turn that settles is told of the wave's standstill, whatever woke it", async () => {
  const { id } = await orchestrateableWave("goal", [{ kind: "stage", stage: "building", reason: null }]);
  const { fold } = await readWave(id);
  const standstill: Standstill = { cause: "task_blocked", tasks: ["api-task"], since: "SINCE", reason: "THE-REASON", next: "WHAT-HELPS", waiting: [{ id: crypto.randomUUID(), tag: "plan/w2" }] };
  const relayStanding = () => relayChanges({ ...fold, plan: fold.plan as string }, [], { reason: "pool_message", because: "REASON" }, deps, standstill);
  process.env.FAKE_PI_EXIT = "1";
  await relayStanding();
  delete process.env.FAKE_PI_EXIT;
  expect(await toldEvents(id)).toEqual([]);

  await relayStanding();
  for (const text of ["THE-REASON", "WHAT-HELPS", "api-task", "plan/w2"]) expect(lastPrompt()).toContain(text);
  expect(await toldEvents(id)).toMatchObject([{ standstill: "SINCE" }]);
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
  expect(await relayChanges(planned, [{ key: "api-task", title: "t", state: "pending" }], { reason: "handoff_overdue", because: "REASON" }, deps)).toBe(true);
  expect(lastPrompt()).toContain("SYNC-MESSAGE");
  expect(await isRelayDue()).toBe(false);
  await relay(id);
  expect(lastPrompt()).not.toContain("SYNC-MESSAGE");
}, 30_000);

test("each wave of a plan has its own orchestrator session and brief, none in the plan's store", async () => {
  const a = await orchestrateableWave("GOAL-A", [], "plan-shared");
  const b = await orchestrateableWave("GOAL-B", [], "plan-shared");
  await orchestrate(a.id, a.repo);
  await relay(a.id);
  await orchestrate(b.id, b.repo);
  for (const id of [a.id, b.id]) {
    expect(await orchestratorThreads(id)).toHaveLength(1);
    expect(readdirSync(orchestratorHome(id).dir)).toContain("brief.md");
  }
  expect(await orchestratorThreads(a.id)).not.toEqual(await orchestratorThreads(b.id));
  expect(existsSync(join(memoryStoreRoot(), "plan-shared", "run", "orchestrator"))).toBe(false);
}, 30_000);

test("a wave's orchestrating turn does not wait for another wave's running turn", async () => {
  const a = await orchestrateableWave("GOAL-A", [], "plan-shared");
  const b = await orchestrateableWave("GOAL-B", [], "plan-shared");
  await lockFile(join(orchestratorHome(a.id).dir, ORCHESTRATOR_TURN_LOCK), "a turn of A runs");
  expect(await orchestrate(b.id, b.repo)).toMatchObject({ closing: { summary: "orchestrated" } });
}, 30_000);
/** The engine threads of the orchestrator of wave `id`, oldest first. */
async function orchestratorThreads(id: string) {
  const { dir, sessionId } = orchestratorHome(id);
  return sessionThreads({ dir, id: sessionId });
}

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
    const [thread] = await orchestratorThreads(id);
    const workspace = (await readThreadRecord(thread!))!.workspace;
    expect((await lookReadingFolders()).slots.map((entry) => entry.slot.dir)).toEqual([readlinkSync(workspace)]);
    expect(files.at(-1)?.startsWith(dir)).toBe(true);
  }
  expect(readFileSync(files[0], "utf8")).toContain("## The map's index");
  expect(readFileSync(files[0], "utf8")).toBe(readFileSync(files[1], "utf8"));
}, 30_000);
test("the brief puts the parts shared by the plan's waves first and the wave's own part last; of an earlier wave's contracts it holds the names", async () => {
  const { id, repo } = await orchestrateableWave("OWN-GOAL", [{ kind: "contract", name: "own", paths: ["run/contract/own/f"], changes: [], done: [] }], undefined, undefined, undefined, "plan/w2");
  const store = (await readWave(id)).fold.plan!;
  await appendPlanEvent(store, { kind: "declared", repo, planName: "p", branch: "main", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
  const earlierGoal = await addGoal(repo, "q");
  const goal = await addGoal(repo, "p", [earlierGoal]);
  await appendWaveEvent(id, { at: new Date().toISOString(), kind: "update", specifications: [goal] });
  writeStore(join(caseDir, "stores"), store, { memories: { "run/contract/api/f": ["SAME-NAME-FACT"], "run/contract/own/f": ["OWN-FACT"] }, docs: {}, dirs: ["run"] });
  writeStore(join(caseDir, "stores"), `${basename(repo)}/q`, { memories: { "run/contract/api/f": ["PRED-FACT"] }, docs: {}, dirs: ["run"] });
  const earlier = await goalWave(repo, "q", "w1", [earlierGoal], { target: "main" });
  await appendWaveEvent(earlier, { kind: "contract", name: "api", paths: ["run/contract/api/f"], changes: [], done: [] });
  await orchestrate(id, repo);
  const brief = briefOf(id);
  const waveStart = brief.indexOf("# Wave plan/w2");
  const shared = brief.slice(0, waveStart);
  const sharedOrder = ["## The waves around yours", earlierGoal, "## Your contracts", "OWN-FACT"].map((text) => shared.indexOf(text));
  expect(sharedOrder.every((position, index) => position >= 0 && (index === 0 || position > sharedOrder[index - 1]))).toBe(true);
  for (const text of ["plan/w2", repo, "The wave serves the specifications"]) expect(shared).not.toContain(text);
  for (const text of ["SAME-NAME-FACT", "PRED-FACT"]) expect(brief).not.toContain(text);
  for (const text of ["OWN-GOAL", `The wave serves the specifications: ${goal}`, "## What runs now", "## The plan's scouts", "The wave's own contract"]) expect(brief.indexOf(text)).toBeGreaterThan(waveStart);
}, 30_000);

/** Declares the plan `planName` of `repo`, its central branch at main's tip; answers its store. */
async function declaredPlan(repo: string, planName: string): Promise<string> {
  const store = `${basename(repo)}/${planName}`;
  git(repo, "branch", planName, "main");
  await appendPlanEvent(store, { kind: "declared", repo, planName, branch: planName, worktree: repo, target: "main", brainstormRepo: repo, origin: null });
  const { plan } = (await openBrainstorm(repo)).logs;
  await plan.add({ plan_name: planName, approved: "yes", factory_plans: [store] }, "user");
  return store;
}

/** Writes the contract `name` into `store`, its text `TEXT-<name>`. */
function writeContract(store: string, name: string): void {
  const path = join(memoryStoreRoot(), store, CONTRACT_DIR, `${name}.md`);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `TEXT-${name}\n`);
}

/** The lines of the section `heading` of `brief`, up to the next heading. */
const sectionOf = (brief: string, heading: string): string => brief.split(`${heading}\n`)[1]?.split(/^#/m)[0] ?? "";

test("the brief names the waves linked to its own through the chain, across plans, by goal, state and contract names, without their texts", async () => {
  const repo = makeRepo(true, "chain-repo");
  const [baseStore, ownStore, laterStore] = [await declaredPlan(repo, "base"), await declaredPlan(repo, "own"), await declaredPlan(repo, "later")];
  const farGoal = await addGoal(repo, "base");
  const nearGoal = await addGoal(repo, "own", [farGoal]);
  const goal = await addGoal(repo, "own", [nearGoal]);
  const siblingGoal = await addGoal(repo, "own");
  const dependentGoal = await addGoal(repo, "later", [goal]);
  await setBuilt(await goalWave(repo, "base", "far", [farGoal]));
  await goalWave(repo, "later", "dependent", [dependentGoal], { isQueued: true });
  const id = await goalWave(repo, "own", "mine", [goal]);
  await appendWaveEvent(id, { kind: "update", goal: "OWN-GOAL" });
  for (const [store, name] of [[baseStore, "wave-base-far"], [ownStore, "wave-own-mine"], [laterStore, "wave-later-dependent"]] as const) writeContract(store, name);

  await orchestrate(id, repo);

  const brief = briefOf(id);
  const near = sectionOf(brief, "### You come after directly");
  const far = sectionOf(brief, "### You come after through the chain");
  const dependent = sectionOf(brief, "### Come after you");
  expect(near).toContain(nearGoal);
  for (const text of [farGoal, "feat: a goal", "plan base", "base/far, blocked", "wave-base-far"]) expect(far).toContain(text);
  for (const text of [dependentGoal, "plan later", "later/dependent, queued", "wave-later-dependent"]) expect(dependent).toContain(text);
  expect(sectionOf(brief, "### The rest of your plan")).toContain(siblingGoal);
  expect(brief).not.toContain("TEXT-");
}, 30_000);

test("a wave without a goal lists the goals linked through the waves it comes after, across plans", async () => {
  const repo = makeRepo(true, "after-repo");
  await declaredPlan(repo, "base");
  await declaredPlan(repo, "own");
  const farGoal = await addGoal(repo, "base");
  const nearGoal = await addGoal(repo, "own", [farGoal]);
  const served = await goalWave(repo, "own", "served", [nearGoal]);
  const first = await goalWave(repo, "own", "first-fix", []);
  await appendWaveEvent(first, { kind: "update", after: [served] });
  const id = await goalWave(repo, "own", "second-fix", []);
  await appendWaveEvent(id, { kind: "update", goal: "OWN-GOAL", after: [first] });

  await orchestrate(id, repo);

  expect(sectionOf(briefOf(id), "### You come after through the chain")).toContain(farGoal);
  expect(sectionOf(briefOf(id), "### You come after through the chain")).toContain(nearGoal);
}, 30_000);

test("a wave without a goal lists the other waves of its plan, neither itself nor a cancelled one without a goal", async () => {
  const repo = makeRepo(true, "fix-repo");
  await declaredPlan(repo, "own");
  const id = await goalWave(repo, "own", "fix", []);
  await appendWaveEvent(id, { kind: "update", goal: "OWN-GOAL" });
  await goalWave(repo, "own", "other-fix", []);
  const cancelled = await goalWave(repo, "own", "dropped-fix", []);
  await appendWaveEvent(cancelled, { kind: "stage", stage: "cancelled", reason: null });

  await orchestrate(id, repo);

  const index = briefOf(id).split("# Wave own/fix")[0]!;
  expect(index).toContain("own/other-fix");
  expect(index).not.toContain("own/fix");
  expect(index).not.toContain("own/dropped-fix");
}, 30_000);

test("the brief's free pi-slots count no slot for the orchestrator's own turn", async () => {
  setMachine({ agentSlots: 3 });
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await orchestrate(id, repo);
  expect(briefOf(id)).toContain("Free pi-slots: 3 of 3.\n");
}, 30_000);
test("the changelog turn answers the entry of wave_changelog", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await orchestrate(id, repo);
  const { fold } = await readWave(id);
  process.env.FAKE_ORCHESTRATION = JSON.stringify({ entry: "CHANGELOG-ENTRY" });

  const texts = await writeChangelog({ ...fold, plan: fold.plan as string }, deps);

  expect(lastPrompt()).toContain("Write its changelog entry");
  expect(await lastLaunchedTurn(id)).toBe("changelog");
  expect(texts).toEqual({ entry: "CHANGELOG-ENTRY" });
}, 30_000);

/** The planned wave `id` as it is now, and an `askThreadFor` that answers `answer`. */
async function askedWave(id: string, answer: WaveChangelog | null) {
  const { fold } = await readWave(id);
  return { planned: { ...fold, plan: fold.plan as string }, asked: spyOn(threadTranscript, "askThreadFor").mockResolvedValue(answer) };
}

test("the changelog question holds the reviews' reports beside the untold handoffs; its answer yields entry and summary", async () => {
  const review = (round: number, report?: string) => ({ kind: "review", round, sessionId: null, agent: null, verdict: "approved", status: "approved", findings: [], usage: null, wallMs: 1, ...(report === undefined ? {} : { report }) }) as unknown as NewWaveEvent;
  const { id, repo } = await orchestrateableWave("GOAL", [review(1, "REPORT-OF-ROUND-1"), review(2), review(3, "REPORT-OF-ROUND-3")]);
  await reportedTask(id, repo, "api-task", handOverEntry({ done: "HANDOFF-TEXT" }), "done");
  const { planned, asked } = await askedWave(id, { entry: "- ENTRY\n", summary: "\n# Story\n\nIt is faster.\n" });
  try {
    expect(await writeChangelog(planned, deps)).toEqual({ entry: "- ENTRY", summary: "# Story\n\nIt is faster." });
    const question = asked.mock.calls[0]![3];
    for (const part of ["REPORT-OF-ROUND-1", "REPORT-OF-ROUND-3", "HANDOFF-TEXT"]) expect(question).toContain(part);
  } finally {
    asked.mockRestore();
  }
}, 30_000);

test("a used-up limit gives an empty entry at once instead of holding the merge until its reset", async () => {
  const { id } = await orchestrateableWave("GOAL", []);
  const { planned, asked } = await askedWave(id, null);
  process.env.FAKE_RATE_LIMIT = "1";
  const resetsAt = new Date(Date.now() + 3 * 3_600_000).toISOString();
  // A goal that names no path runs on another tier than the role's: every provider in use is used up.
  const providers = new Set(Object.values(resolveSettings([]).models).map((model) => model.split("/", 1)[0]!));
  const quota = playQuota({ reports: [...providers].map((provider) => ({ provider, limits: [{ window: "5h", usedPercent: 100, resetsAt }] })) });
  try {
    expect(await writeChangelog(planned, deps)).toEqual({ entry: "" });
    expect(await lastLaunchedTurn(id)).toBe("changelog");
    expect(quota.mock.calls.some(([input]) => String(input).endsWith("/usage"))).toBe(true);
  } finally {
    quota.mockRestore();
    asked.mockRestore();
  }
}, 30_000);

test("no missing summary starts a turn", async () => {
  const { id } = await orchestrateableWave("GOAL", []);
  const cases: [name: string, answer: WaveChangelog | null, keepsChangelog: boolean, texts: WaveTexts][] = [
    ["an entry alone", { entry: "- ENTRY" }, true, { entry: "- ENTRY" }],
    ["an empty summary", { entry: "- ENTRY", summary: "\n" }, true, { entry: "- ENTRY" }],
    ["no answer where no changelog is kept", null, false, { entry: "" }],
    ["an entry where no changelog is kept", { entry: "- ENTRY", summary: "# Story" }, false, { entry: "", summary: "# Story" }],
  ];
  for (const [name, answer, keepsChangelog, texts] of cases) {
    const { planned, asked } = await askedWave(id, answer);
    try {
      expect([name, await writeChangelog(planned, deps, keepsChangelog)]).toEqual([name, texts]);
    } finally {
      asked.mockRestore();
    }
  }
  expect(await launchesOf(id)).toEqual([]);
}, 30_000);

test("the changelog question holds an untold handoff and leaves it untold; the turn that replaces it holds the handoff once", async () => {
  const { id, repo } = await orchestrateableWave("GOAL", []);
  await reportedTask(id, repo, "api-task", handOverEntry({ done: "HANDOFF-TEXT" }), "done");
  const { fold } = await readWave(id);
  const planned = { ...fold, plan: fold.plan as string };
  const asked = spyOn(threadTranscript, "askThreadFor").mockResolvedValue({ entry: "- ENTRY" });
  try {
    expect(await writeChangelog(planned, deps)).toEqual({ entry: "- ENTRY" });
    expect(asked.mock.calls[0]![3]).toContain("HANDOFF-TEXT");
    const { fold: now, events } = await readWave(id);
    expect((await untoldItems(now, events)).handoffs.map(({ key }) => key)).toEqual(["api-task"]);

    asked.mockResolvedValue(null);
    process.env.FAKE_ORCHESTRATION = JSON.stringify({ entry: "- ENTRY-OF-TURN" });
    expect(await writeChangelog(planned, deps)).toEqual({ entry: "- ENTRY-OF-TURN" });
    expect(lastPrompt().split("HANDOFF-TEXT")).toHaveLength(2);
    expect((await toldEvents(id)).at(-1)?.handoffs).toEqual(["api-task"]);
  } finally {
    asked.mockRestore();
  }
}, 30_000);

const launchesOf = async (id: string) => (await readWave(id)).events.filter((event): event is Extract<WaveEvent, { kind: "orchestrator_launch" }> => event.kind === "orchestrator_launch");

// Each turn takes its launch from the wave alone, whatever its kind: every kind runs on one wave, every other case on one turn.
test("every kind of turn runs at its wave's level, medium without one, and on huge when the goal names no path", async () => {
  const lastThinking = () => noted<{ type: string; level: string }>("rpc").findLast((command) => command.type === "set_thinking_level")?.level;
  const { id, repo } = await orchestrateableWave("GOAL", [], undefined, undefined, "high");
  const { fold } = await readWave(id);
  const planned = { ...fold, plan: fold.plan as string };
  const turns = [
    () => orchestrate(id, repo),
    () => relay(id),
    () => ruleOn(planned, { id: "task-1", key: "a" }, "blocked", deps),
    () => ruleOn(planned, null, "rejected", deps),
  ];
  const levels: (string | undefined)[] = [];
  for (const turn of turns) {
    await turn();
    levels.push(lastThinking());
  }
  expect(levels).toEqual(["high", "high", "high", "high"]);
  expect((await launchesOf(id)).map((launch) => launch.agent?.tier)).toEqual(["huge", "huge", "huge", "huge"]);

  const unset = await orchestrateableWave("GOAL", []);
  await orchestrate(unset.id, unset.repo);
  expect(lastThinking()).toBe("medium");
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
    const { id, repo } = await orchestrateableWave(goal, [], undefined, undefined, undefined, "plan/w1", ["src/app"], { roles });
    const { fold } = await readWave(id);
    const planned = { ...fold, plan: fold.plan as string };
    await orchestrate(id, repo);
    const runsEveryKind = tier === "small";
    if (runsEveryKind) {
      await relay(id);
      await ruleOn(planned, null, "rejected", deps);
    }
    const model = defaults.models[tier];
    const launches = (await launchesOf(id)).map((launch) => [launch.agent?.tier, launch.agent?.model]);
    expect(launches).toEqual(Array(runsEveryKind ? 3 : 1).fill([tier, model]));
    const launched = lastModel();
    expect(`${launched?.provider}/${launched?.modelId}`).toBe(model);
  }
}, 60_000);
test("a wave declared with an own orchestrator tier and model launches its orchestrator on them, whatever the repository's settings say later", async () => {
  const overrides: WaveOverrides = { roles: { orchestrator: "small" }, models: { small: "test/wave-orchestrator" } };
  const { id, repo } = await orchestrateableWave("Change src/app/", [], undefined, undefined, undefined, "plan/w1", ["src/app"], overrides);
  commitSettings(repo, { roles: { orchestrator: "big" } });
  await orchestrate(id, repo);
  expect((await launchesOf(id)).map(({ agent }) => [agent?.tier, agent?.model])).toEqual([["small", "test/wave-orchestrator"]]);
}, 30_000);
test("a wave declared with way pi whose orchestrator ran on Pi continues in a thread that got the brief", async () => {
  // As an earlier release left it: the declared way, a Pi session file and the last orchestrating turn's brief.
  const { id } = await orchestrateableWave("GOAL", [], undefined, undefined, undefined, undefined, [], {}, { way: "pi" });
  const { dir, sessionId } = orchestratorHome(id);
  mkdirSync(dir, { recursive: true });
  const entries = [{ type: "session", version: 3, id: sessionId, cwd: caseDir }, { type: "message", message: { role: "assistant", content: [] } }];
  writeFileSync(join(dir, `2026-01-01T00-00-00-000Z_${sessionId}.jsonl`), entries.map((entry) => `${JSON.stringify(entry)}\n`).join(""));
  writeFileSync(join(dir, "brief.md"), "EARLIER-BRIEF");

  await relay(id, "WHY-WOKEN");

  expect(lastPrompt()).toContain("EARLIER-BRIEF");
  expect(lastPrompt()).toContain("WHY-WOKEN");
});

/** A model the fake Pi harness offers. */
const FAKE_PI_MODEL_ID = "fake/echo";

test("plan_complete of a closing reaches the orchestrated event, from an orchestrating turn and from a relay turn", async () => {
  const { id } = await orchestrateableWave("GOAL", []);
  const lastPlanComplete = async () => (await readWave(id)).events.flatMap((event) => (event.kind === "orchestrated" ? [event.plan_complete] : [])).at(-1);
  process.env.FAKE_ORCHESTRATION = JSON.stringify({ summary: "s", plan_complete: true });
  await runWave(id);
  expect(await lastPlanComplete()).toBe(true);

  await appendWaveEvent(id, { kind: "stage", stage: "building", reason: null });
  process.env.FAKE_ORCHESTRATION = JSON.stringify({ summary: "s", plan_complete: false });
  await relay(id);
  expect(await lastPlanComplete()).toBe(false);
}, 30_000);

test("a relay without a closing settles and leaves the earlier closing standing", async () => {
  const { id } = await orchestrateableWave("GOAL", [{ kind: "stage", stage: "building", reason: null }]);
  await relay(id);
  delete process.env.FAKE_ORCHESTRATION;

  expect(await relay(id)).toBe(true);

  expect((await closingsOf(id)).map(({ summary }) => summary)).toEqual(["orchestrated"]);
}, 30_000);

const closingsOf = async (id: string) => (await readWave(id)).events.filter((event): event is Extract<WaveEvent, { kind: "orchestrated" }> => event.kind === "orchestrated");

/** A building wave whose orchestrator thread had its first turn and was started by a release without the hand-over tools; its later turns play `closings`. */
async function waveOfOlderRelease(...closings: (object | null)[]) {
  const wave = await orchestrateableWave("GOAL", []);
  process.env.FAKE_ORCHESTRATION = JSON.stringify([{ summary: "started" }, ...closings]);
  await orchestrate(wave.id, wave.repo);
  const [thread] = await orchestratorThreads(wave.id);
  const { contracts, ...olderRecord } = (await readThreadRecord(thread!))!;
  expect(contracts?.map(({ name }) => name).sort()).toEqual(["orchestration_done", "rule_on_findings", "wave_changelog"]);
  writeFileSync(threadRecordPath(thread!), JSON.stringify(olderRecord));
  await appendWaveEvent(wave.id, { kind: "stage", stage: "building", reason: null });
  return { ...wave, thread };
}

test("an orchestrator thread started without the tools closes a relay, closes nothing and gives the changelog entry by text", async () => {
  const { id, thread } = await waveOfOlderRelease({ summary: "BY-TEXT", plan_complete: true }, null, { entry: "- ENTRY" });

  expect(await relay(id)).toBe(true);
  expect(lastPrompt()).toContain("orchestration_done is no tool");
  expect(await closingsOf(id)).toMatchObject([{ summary: "BY-TEXT", plan_complete: true }]);

  expect(await relay(id)).toBe(true);
  expect(await closingsOf(id)).toHaveLength(1);

  const { fold } = await readWave(id);
  expect(await writeChangelog({ ...fold, plan: fold.plan as string }, deps)).toEqual({ entry: "- ENTRY" });
  expect(await orchestratorThreads(id)).toEqual([thread!]);
}, 30_000);

test("a closing given as text that only the check can refuse is corrected in the same session and recorded once", async () => {
  const { id, thread } = await waveOfOlderRelease({ summary: "FAULTY", withdrawn: ["not-in-force"] }, { summary: "CORRECTED" });

  expect(await relay(id)).toBe(true);

  expect(lastPrompt()).toContain("not-in-force");
  expect((await closingsOf(id)).map(({ summary }) => summary)).toEqual(["CORRECTED"]);
  expect(await launchesOf(id)).toHaveLength(2);
  expect(await orchestratorThreads(id)).toEqual([thread!]);
}, 30_000);

test("a later closing adds, changes and withdraws decisions by key and keeps every one it does not mention", async () => {
  const { id } = await orchestrateableWave("GOAL", []);
  const { plan, tag } = (await readWave(id)).fold;
  const ids = { wave: id, plan: plan as string };
  const name = waveContractName(tag);
  const stored = async () => (await facts(ids.plan, `${CONTRACT_DIR}/${name}/decisions`)).map((fact) => fact.text);
  const contractChangeCount = async () => (await readWave(id)).events.filter((event) => event.kind === "contract").length;
  const decision = (key: string, text: string) => ({ key, decision: text, reason: "r" });
  const close = async (decisions: ReturnType<typeof decision>[], withdrawn?: string[]) => {
    const closing = { summary: "s", plan_complete: false, decisions, withdrawn };
    await checkOrchestration(closing, ids);
    await recordOrchestration(closing, ids);
  };
  // An earlier release added one fact per closing, without keys, each restating the ones before.
  for (const text of ["- OLD-1\n  Why: r", "- OLD-1\n  Why: r\n- OLD-2\n  Why: r"]) await writeWaveContract(id, ids.plan, name, { op: "add", path: "decisions", text });

  await close([decision("d2", "CHANGED-2"), decision("new-one", "NEW")]);
  expect(await stored()).toEqual([decisionsFactText([decision("d1", "OLD-1"), decision("d2", "CHANGED-2"), decision("new-one", "NEW")])]);

  await close([], ["d1"]);
  const kept = [decisionsFactText([decision("d2", "CHANGED-2"), decision("new-one", "NEW")])];
  expect(await stored()).toEqual(kept);

  const told = await contractChangeCount();
  await close([]);
  expect(await contractChangeCount()).toBe(told);

  const refused: [ReturnType<typeof decision>[], string[], string][] = [
    [[], ["d1"], "d2, new-one"],
    [[decision("twice", "A"), decision("twice", "B")], [], "twice"],
    [[decision("d2", "A")], ["d2"], "d2"],
    [[decision("No Key", "A")], [], "No Key"],
    [[], ["d2", "new-one"], "no decision"],
  ];
  for (const [decisions, withdrawn, named] of refused) await expect(close(decisions, withdrawn)).rejects.toThrow(named);
  expect(await stored()).toEqual(kept);
}, 30_000);

test("a first closing without decisions is refused", async () => {
  const { id } = await orchestrateableWave("GOAL", []);
  const { plan, tag } = (await readWave(id)).fold;

  await expect(recordOrchestration({ summary: "s", plan_complete: false, decisions: [] }, { wave: id, plan: plan as string })).rejects.toThrow("no decision");

  expect(await facts(plan as string, `${CONTRACT_DIR}/${waveContractName(tag)}/decisions`)).toEqual([]);
}, 30_000);

test("an orchestrating wave without a reachable engine ends blocked with that reason", async () => {
  const { id } = await orchestrateableWave("GOAL", []);
  // `isolated` too: without it the stand-in engine of this process answers.
  agents.isolated();
  agents.unreachable();

  await runWave(id);

  const { fold, events } = await readWave(id);
  expect([fold.stage, events.findLast((event) => event.kind === "stage")]).toMatchObject(["blocked", { reason: "infra", detail: expect.stringContaining("cannot be reached") }]);
});

test("a turn that throws the same error twice in a row blocks the wave with that error", async () => {
  const { id } = await orchestrateableWave("GOAL", []);
  const record = spyOn(orchestrationClosing, "recordOrchestration").mockRejectedValue(new Error("STORE-BROKEN"));
  // The runner looks again only after its poll: the pokes spare the test that wait.
  const pokes = setInterval(() => writeFileSync(wavePokePath(id), ""), 50);
  try {
    await runWave(id);

    const { fold, events } = await readWave(id);
    expect([fold.stage, events.findLast((event) => event.kind === "stage")]).toMatchObject(["blocked", { reason: "infra", detail: expect.stringContaining("STORE-BROKEN") }]);
    expect(record).toHaveBeenCalledTimes(2);
    expect((await turnFacts(id)).map(({ reason, outcome }) => [reason, outcome])).toEqual([["started", "failed"], ["orchestrated_again", "failed"]]);
  } finally {
    clearInterval(pokes);
    record.mockRestore();
  }
}, 30_000);

test("a report too long for a turn is cut in its middle, and the orchestrator reads it whole with its read tool", async () => {
  agents.isolated();
  const { id, repo } = await orchestrateableWave("GOAL", [], undefined, undefined, undefined, undefined, undefined, { models: { huge: FAKE_PI_MODEL_ID } });
  const reportFile = join(orchestratorHome(id).dir, "report-long-task.md");
  const closing = { summary: "READ", plan_complete: false, decisions: [{ key: "d", decision: "d", reason: "r" }] };
  await appendWaveEvent(id, { kind: "message", text: fakePiPrompt(readFileToolCall(reportFile), callServerTool("factory", "orchestration_done", closing)) });
  const report = `BEGINNING ${"x".repeat(8_000)} MIDDLE ${"x".repeat(8_000)} END`;
  await reportedTask(id, repo, "long-task", prose(report), "done");

  await orchestrate(id, repo);

  const { dir, sessionId } = orchestratorHome(id);
  const messages = (await agentSessionEntries({ dir, id: sessionId })).flatMap((entry) => (isRecord(entry.message) ? [entry.message] : []));
  const textOf = (role: string) => messages.filter((message) => message.role === role).map(messageText).join("\n");
  const prompt = textOf("user");
  for (const text of ["BEGINNING", "END", "[Cut here: ", `${reportFile}: read it with the read tool`]) expect(prompt).toContain(text);
  expect(prompt).not.toContain("MIDDLE");
  expect(textOf("toolResult")).toContain(report);
}, 120_000);

test("an orchestrating turn as a thread closes by orchestration_done, its decisions in the wave contract", async () => {
    agents.isolated();
    const closing = {
      summary: "THREAD-SUMMARY",
      plan_complete: true,
      decisions: [{ key: "thread", decision: "THREAD-DECISION", reason: "THREAD-REASON" }],
      limits: [{ text: "OWNER-LIMIT", audience: "owner" }],
      deviations: [{ text: "INTERNAL-DEVIATION", audience: "internal" }],
    };
    const heldBy = join(caseDir, "answer-released");
    // A supervisor's message reaches the turn's prompt, so it carries the fake harness's script.
    const script = { kind: "message" as const, text: fakePiPrompt(callServerTool("factory", "orchestration_done", closing), outsideReply(JSON.stringify({ entry: "- ASIDE-ENTRY" }), { heldBy })) };
    // "GOAL" names no path of the map, so the turn runs on huge.
    const { id, repo } = await orchestrateableWave("GOAL", [script], undefined, undefined, undefined, undefined, undefined, { models: { huge: FAKE_PI_MODEL_ID } });
    const { fold } = await readWave(id);
    const run = await orchestrate(id, repo);

    expect(run?.closing).toEqual({ summary: "THREAD-SUMMARY", plan_complete: true, deviations: ["INTERNAL-DEVIATION"], owner_changes: [], breaking: [], follow_ups: [], limits: ["OWNER-LIMIT"], owner_notes: [{ section: "limits", text: "OWNER-LIMIT" }] });
    const decisions = await facts(fold.plan as string, `${CONTRACT_DIR}/${waveContractName(fold.tag)}/decisions`);
    expect(decisions.map((fact) => fact.text).join("\n")).toContain("THREAD-DECISION");

    const { fold: orchestrated } = await readWave(id);
    const planned = { ...orchestrated, plan: orchestrated.plan as string };
    const stop = new AbortController();
    const cutShort = writeChangelog(planned, { ...deps, signal: stop.signal });
    while (!existsSync(`${heldBy}.asked`)) await Bun.sleep(20);
    stop.abort();
    expect(await cutShort).toBeNull();
    expect((await turnFacts(id)).at(-1)).toMatchObject({ reason: "changelog", outcome: "cut_short", usage: null, acted: false });

    writeFileSync(heldBy, "");
    expect(await writeChangelog(planned, deps)).toEqual({ entry: "- ASIDE-ENTRY" });
    expect(await lastLaunchedTurn(id)).toBe("orchestrating");
    expect((await turnFacts(id)).at(-1)).toMatchObject({ reason: "changelog", outcome: "settled", acted: true });
}, 120_000);

const turnFacts = async (id: string) => (await readRunFacts({ wave: id })).orchestratorTurns;

test("each turn leaves a run fact of its own: whether it changed something, how it ended and its usage alone", async () => {
  agents.isolated();
  const { id } = await orchestrateableWave("GOAL", [], undefined, undefined, undefined, undefined, undefined, { models: { huge: FAKE_PI_MODEL_ID } });
  const factoryCall = (action: string, isError = false) => toolCall({ name: "mcp__factory__factory", input: { action }, output: "", isError });
  const relayPlaying = (...steps: string[]) => relay(id, fakePiPrompt(...steps, reply("passed on")));

  await relayPlaying(factoryCall("waves.add"));
  await relayPlaying(factoryCall("waves.get"));
  await relayPlaying(factoryCall("tasks.message", true));
  await relay(id, fakePiPrompt(failingTurn("provider down")));

  const recorded = await turnFacts(id);
  const { sessionId } = orchestratorHome(id);
  const { plan } = (await readWave(id)).fold;
  for (const fact of recorded) expect(fact).toMatchObject({ wave: id, plan, session: sessionId, reason: "pool_message" });
  expect(recorded.map(({ outcome, acted }) => [outcome, acted])).toEqual([["settled", true], ["settled", false], ["settled", false], ["failed", false]]);
  const [first, second] = recorded;
  // Both turns wrote the same; their input differs, as it grows with the conversation.
  expect(first!.usage!.output).toBeGreaterThan(0);
  expect(first!.usage!.cost).toBeGreaterThan(0);
  expect(second!.usage!.output).toBe(first!.usage!.output);
  expect(Date.parse(second!.at)).toBeGreaterThanOrEqual(Date.parse(first!.endedAt));
}, 120_000);

test("a turn whose agent never started leaves no run fact", async () => {
  const { id } = await orchestrateableWave("GOAL", []);
  process.env.FAKE_PI_EXIT = "1";
  expect(await relay(id)).toBe(false);
  expect(await turnFacts(id)).toEqual([]);
});

test("an orchestrating turn on a changed goal and each ruling record what woke them", async () => {
  const closing = { summary: "s", plan_complete: false, deviations: [], owner_changes: [], breaking: [], follow_ups: [], limits: [], owner_notes: [] };
  const { id } = await orchestrateableWave("GOAL", [{ kind: "orchestrated", ...closing, goal: "GOAL-BEFORE" }]);
  await runWave(id);
  const { fold } = await readWave(id);
  const planned = { ...fold, plan: fold.plan as string };
  await ruleOn(planned, { id: "task-1", key: "a" }, "blocked", deps);
  await ruleOn({ ...planned, reason: "rejected" }, null, "rejected", deps);
  await ruleOn({ ...planned, reason: "gates" }, null, "failed", deps);
  expect((await turnFacts(id)).map(({ reason }) => reason)).toEqual(["goal_changed", "task_blocked", "wave_rejected", "suites_failed"]);
}, 30_000);

describe("a finding of a task's review its coder rejected and its reviewer keeps open", () => {
  const OPEN: Finding = { id: "f1", file: "x.txt", line: 1, severity: "high", claim: "x is wrong", failing_scenario: "reading x fails", fix: "correct x" };
  const ANSWER = { finding: OPEN.id, answer: "rejected" as const, reason: "CODER-REASON" };

  /** A building wave whose task `a` was rejected in round 1 for `OPEN`, rests `reviewing` in round 2 and has a reviewer that settles nothing. */
  async function disputedWave() {
    const { id, repo } = await orchestrateableWave("GOAL", [{ kind: "stage", stage: "building", reason: null }]);
    git(repo, "checkout", "--quiet", "-b", "task-a", "main-plan-w1");
    writeFileSync(join(repo, "a-task.txt"), "a\n");
    git(repo, "add", "-A");
    git(repo, "commit", "--quiet", "-m", "a");
    git(repo, "checkout", "--quiet", "main");
    const taskId = crypto.randomUUID();
    const record = { id: taskId, repo, branch: "task-a", title: "feat: a", sessionId: `session-${taskId}`, sessionDir: join(caseDir, "sessions"), createdAt: new Date().toISOString(), tag: "plan/w1", plan: null, wave: id, origin: null, start: "" };
    await writeTask(record);
    const resting = (round: number) => ({ type: "custom", customType: "factory-state", timestamp: new Date().toISOString(), data: { state: "reviewing", round, reason: null } });
    const session = writeSession(record, [TASK_ENTRY, handOverEntry({ findings: [ANSWER] }), resting(2)]);
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ key: "a", title: record.title, request: "r", after: [], review: true, id: taskId }] });
    await appendWaveEvent(id, { kind: "task", key: "a", taskId, sessionId: record.sessionId });
    await appendWaveEvent(id, { kind: "task_review", key: "a", taskId, round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: null, agent: REVIEWER, verdict: "rejected", status: "ok", findings: [OPEN], usage: NO_USAGE, wallMs: 0 });
    process.env.FAKE_VERDICT_a = "keep";
    return { id, restAgain: (round: number) => appendFileSync(session, `${JSON.stringify(resting(round))}\n`) };
  }

  const disputePrompts = () => noted<{ prompt: string; role: string }>("reviewed").filter(({ prompt, role }) => role === "orchestrator" && prompt.includes("is in dispute")).map(({ prompt }) => prompt);
  const handedReviews = () => prompts().filter((prompt) => prompt.startsWith("/factory reviewed ")).map((prompt) => (JSON.parse(prompt.slice("/factory reviewed ".length)) as { review: RecordedReview }).review);
  const lastTaskReview = async (id: string) => (await readWave(id)).fold.taskReviews.at(-1);

  test("waived in the orchestrator's one turn: the task goes on as approved, the recorded verdict stays", async () => {
    const { id } = await disputedWave();
    process.env.FAKE_RULING = "waive";

    await runWave(id);

    const [prompt, ...further] = disputePrompts();
    expect(further).toEqual([]);
    for (const text of [OPEN.claim, OPEN.failing_scenario!, OPEN.fix!, ANSWER.reason, "x is still wrong"]) expect(prompt).toContain(text);
    expect(handedReviews()).toMatchObject([{ round: 2, approved: true, findings: [] }]);
    expect(await lastTaskReview(id)).toMatchObject({ verdict: "rejected", findings: [OPEN] });
    expect((await turnFacts(id)).filter(({ reason }) => reason === "finding_disputed")).toMatchObject([{ outcome: "settled" }]);
  }, 30_000);

  test("upheld: its coder gets the finding with the ruling, and kept open again it is no second dispute", async () => {
    const { id, restAgain } = await disputedWave();
    process.env.FAKE_RULING = "uphold";
    await runWave(id);
    restAgain(3);

    await runWave(id);

    expect(disputePrompts()).toHaveLength(1);
    expect(handedReviews()).toMatchObject([2, 3].map((round) => ({ round, approved: false, findings: [OPEN] })));
    for (const { round, findings, earlier, rulings } of handedReviews()) expect(reviewFeedback(round, findings as Finding[], earlier, rulings)).toContain("RULING-REASON");
    const reviewerPrompt = noted<{ prompt: string; key: string }>("reviewed").findLast(({ key }) => key === "a")!.prompt;
    expect(reviewerPrompt).toContain("RULING-REASON");
  }, 30_000);

  test("a ruling accepted before its runner died is taken without asking again", async () => {
    const { id } = await disputedWave();
    const taskId = (await readWave(id)).fold.tasks[0]!.id;
    await appendWaveEvent(id, { kind: "task_review", key: "a", taskId, round: 2, tree: "t", base: "b", change: "c", contracts: null, sessionId: null, agent: REVIEWER, verdict: "rejected", status: "ok", findings: [OPEN], answers: [ANSWER], earlier: [{ finding: OPEN.id, is_settled: false, reason: "x is still wrong" }], usage: NO_USAGE, wallMs: 0 });
    await appendWaveEvent(id, { kind: "orchestrator_launch", agent: REVIEWER, turn: "ruling" });
    const { dir, sessionId } = orchestratorHome(id);
    const session = { dir, id: sessionId };
    await openHandOver(session, { contract: RULE_ON_FINDINGS, expect: "required", given: { findings: [OPEN.id] } });
    await takeHandOver(session, RULE_ON_FINDINGS, { rulings: [{ finding: OPEN.id, must_fix: false, reason: "it is meant so" }] }, () => {});

    await runWave(id);

    expect(disputePrompts()).toEqual([]);
    expect(handedReviews()).toMatchObject([{ round: 2, approved: true, findings: [] }]);
  }, 30_000);

  test("a turn without a ruling leaves the rejection standing and is not repeated for that review", async () => {
    const { id } = await disputedWave();

    await runWave(id);

    expect(disputePrompts()).toHaveLength(1);
    expect(handedReviews()).toMatchObject([{ round: 2, approved: false, findings: [OPEN] }]);
  }, 30_000);
});

test("the factory actions that count as acting are the changing ones among those the orchestrator may call", () => {
  const { actions } = ROLES.orchestrator.tools;
  const acting = actions.filter((action) => isActingCall({ name: "factory", arguments: { action } }));
  expect(acting).toEqual(actions.filter((action) => ACTIONS[action].mutates));
  for (const name of ["intercom", "factory_message"]) {
    const isMessageActing = (action: string) => isActingCall({ name, arguments: { action } });
    expect(["send", "ask", "reply", "list", "read"].filter(isMessageActing)).toEqual(["send", "ask", "reply"]);
  }
  expect(isActingCall({ name: "contract_write", arguments: {} })).toBe(true);
});
