/**
 * Plays the wave's read-only agents inside the test process, as threads: a real engine and its tool server cost seconds
 * per test, for a test that only looks at what an agent is told or what the wave does with its answer.
 * - Stood in: the engine (`connectPi`) and the tool server's grants; the reading folder, prompts, launch and thread
 *   records and the handoff stay the factory's own
 * - Plays a reviewer (it approves unless a verdict knob says otherwise, through the real `submit_verdict` tool) and an orchestrator (below), and notes for `noted` (of `rpc`: `set_model` and `set_thinking_level`, once per thread), and these of its knobs: `FAKE_REVIEW_GATE`,
 *   `FAKE_ORCHESTRATION`, `FAKE_RULING`, `FAKE_ORCHESTRATOR_REPLY`, `FAKE_PI_EXIT`, `FAKE_RATE_LIMIT`, `FAKE_VERDICT_<key>`, `FAKE_REPORT_<key>`,
 *   `FAKE_REVIEW_WRITE` (its `reviewed` note holds the `diff` and `base` too). Its verdicts settle every earlier finding
 *   but `keep`, which finds nothing new and leaves them open. It refuses every other role but the
 *   architect and the planner
 * - Plays its architect too, noting `architecting`: with `$FAKE_ARCHITECT` it writes the contracts through the real
 *   effect of `contract_write`, applies its `changes` with `graph.apply` as its thread's record names it, and hands over
 *   `done` through the real `architect_done` tool; a list gives the calls of one turn, noting each refusal as
 *   `architect_refused`. A call without its own `commit` hands over a played one. Without `done` it calls nothing, also when it is asked for it
 * - Plays a planner, noting `planning`: it applies the `changes` of `$FAKE_PLANNER` as the architect does and hands over
 *   `done` through the real `planner_done` tool; without `done` it calls nothing, also when it is asked for it
 * - An orchestrator hands over `$FAKE_ORCHESTRATION`, a summary or JSON, through the real tools.
 *   Its closing holds one decision and an incomplete plan unless the knob names its own; a JSON list gives
 *   one per turn (the last repeats), null for none. A changelog turn hands over the knob's `entry`, none by default,
 *   with its `commit` or a played one, also without the knob
 * - A turn on disputed findings rules on each as `$FAKE_RULING` says, `waive` or `uphold`, and hands over nothing without it
 * - Trap: reaches only the test process. A detached runner has no stand-in: without `isolated` it fails to start its agent
 * - The message pools are held in the test process, with the factory's real kinds over a store per test (`useInProcessPools`);
 *   nobody pokes a wave for a message there, as the tool server does
 * - `isolated` gives a test a fake Pi engine of its own with its tool server; its turns play what their prompt scripts.
 *   It answers that engine, for a test that reads its folders.
 *   Its end stops the runners, then the tool server they start
 * - Trap: a process pins its engine connection, so each test's end closes it
 * - `unreachable` gives a test an engine no process can reach: a detached runner cannot start its agent
 * - `useFakePiModels` puts every tier of a repository on the isolated engine's model, `FAKE_PI_MODEL_ID`
 */
import { afterAll, afterEach, beforeEach, spyOn } from "bun:test";
import { randomUUID } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { ORCHESTRATION_DONE, RULE_ON_FINDINGS, WAVE_CHANGELOG } from "agent-definitions/contracts";
import { EngineError, type Engine, type HarnessId, type Json, type McpServer, type ModelId, type ModelRequest, type SessionId, type TranscriptItem, type TurnId, type TurnResult } from "harness-bridge";
import * as harnessPi from "harness-bridge/pi";
import type { ToolServer } from "harness-bridge/tools";
import { HAND_OVER_TOOLS } from "../actions/hand-over-tool.ts";
import { pointClientAt } from "../agents/message-client.ts";
import { openMessageHost, type MessageHost } from "../agents/message-host.ts";
import * as toolServer from "../agents/tool-server.ts";
import { MESSAGE_KINDS } from "../plan/message-kinds.ts";
import { TIERS, type StoredSettings } from "../answers.ts";
import { callAction } from "../core.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";
import { writePlanContract } from "./contracts.ts";
import { closeEngine } from "../base/engine.ts";
import * as settings from "../base/settings.ts";
import { commitSettings, fakePiEngine, noted, type FakePiEngine } from "../base/base-test-kit.ts";
import { playedSettlements, stopAllRunners, stopToolServer } from "../task/core-test-kit.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

const GATE_POLL_MS = 10;
const USAGE = { inputTokens: 100, outputTokens: 10, cacheReadTokens: 5, cacheWriteTokens: 1, costUsd: 0.5 };
const VERDICT_FINDINGS: Record<string, Json[]> = {
  approve: [],
  keep: [],
  reject: [
    { file: "x.txt", line: 1, severity: "high", claim: "x is wrong", failing_scenario: "reading x fails", fix: "correct x" },
    { file: "x.txt", line: null, severity: "medium", claim: "style", fix: "restyle x" },
  ],
};
/** The model the engine `isolated` gives offers. */
export const FAKE_PI_MODEL_ID = "fake/echo";
const CLOSING_LISTS = ["deviations", "owner_changes", "follow_ups", "limits"];
const NO_OUTPUT = "the played agent gave no structured output";
const PLAYED_COMMIT = { title: "feat(played): land what the agents built", body: "The repository lacked the change. The agents built it." };

type Values = Record<string, string | undefined>;

export interface InProcessAgents {
  /** Until the test ends, agents run as threads of a fake Pi engine: the answered one. */
  isolated(): FakePiEngine;
  /** Until the test ends, a detached process finds no engine it can reach. */
  unreachable(): void;
}

/** Registers the hooks that hold each test's pool messages in the test process, opened at the first request. */
export function useInProcessPools(): void {
  let endLast = async () => {};
  beforeEach(async () => {
    await endLast();
    let opened: Promise<MessageHost> | null = null;
    const stateDir = mkdtempSync(join(tmpdir(), "message-pools-"));
    // The pools call their engine for sessions only, and every address of the factory is a post.
    const host = () => (opened ??= openMessageHost({ kinds: MESSAGE_KINDS, engine: {} as Engine, stateDir }));
    pointClientAt({ answer: async (request) => (await host()).answer(request) } as MessageHost);
    endLast = async () => {
      await (await opened)?.close();
      rmSync(stateDir, { recursive: true, force: true });
    };
  });
  afterAll(async () => {
    pointClientAt(null);
    await endLast();
  });
}

/**
 * Registers the hooks; call it BEFORE `useInProcessRunners`: a test's end stops the agents still held at their gate, else
 * the runners that wait for them never end. The stand-ins stay until the file's end, for what those runners still start.
 */
export function useInProcessAgents(): InProcessAgents {
  const { connectPi } = harnessPi;
  const { toolServerFor, revokeThread } = toolServer;
  let isolatedEngine: FakePiEngine | null = null;
  let testEnd = new AbortController();
  const standIn = standInEngine(() => testEnd.signal);
  const spies: { mockRestore(): void }[] = [];
  useInProcessPools();
  beforeEach(async () => {
    // A runner the last test waited out may have connected after that test closed the engine.
    await closeEngine();
    isolatedEngine = null;
    testEnd = new AbortController();
    spies.push(
      spyOn(harnessPi, "connectPi").mockImplementation(async (options) => (isolatedEngine ? connectPi(options) : standIn)),
      spyOn(toolServer, "toolServerFor").mockImplementation(async (grant) => (isolatedEngine ? toolServerFor(grant) : standInToolServer())),
      spyOn(toolServer, "revokeThread").mockImplementation(async (thread) => (isolatedEngine ? revokeThread(thread) : rmSync(toolServer.threadRecordPath(thread), { force: true }))),
    );
  });
  afterEach(async () => {
    testEnd.abort();
    await closeEngine();
    if (isolatedEngine === null) return;
    // A runner still at work would start the tool server again while it stops.
    await stopAllRunners();
    await stopToolServer();
    await isolatedEngine.stop();
  });
  afterAll(() => spies.forEach((spy) => spy.mockRestore()));
  return {
    unreachable: () => {
      const notADirectory = join(dirname(process.env.FAKE_PI_LOG as string), "engine-state");
      writeFileSync(notADirectory, "");
      mkdirSync(dirname(settings.agentConfigPath()), { recursive: true });
      writeFileSync(settings.agentConfigPath(), Bun.YAML.stringify({ engine: { stateDir: notADirectory } }));
    },
    isolated: () => {
      pointClientAt(null);
      // The folder of the case, in either fixture.
      isolatedEngine = fakePiEngine(dirname(process.env.FAKE_PI_LOG as string));
      mkdirSync(dirname(settings.agentConfigPath()), { recursive: true });
      writeFileSync(settings.agentConfigPath(), isolatedEngine.agentsYaml());
      return isolatedEngine;
    },
  };
}

/** A grant that reaches no server: the played agents call no tool. */
function standInToolServer(): ToolServer {
  const grant = { mcpServer: {} as McpServer, bind: async () => {}, revoke: async () => {} };
  return { name: toolServer.TOOL_SERVER_NAME, issue: () => grant } as Partial<ToolServer> as ToolServer;
}

interface Thread {
  model: ModelId;
  items: TranscriptItem[];
  requests: ModelRequest[];
  isRunning: boolean;
  stop: AbortController;
  lastTurn: Promise<TurnResult> | null;
}

/** What the played agent answers a turn with. */
type Answer = { result: TurnResult; text?: string };

const note = (kind: string, value: unknown) => appendFileSync(process.env.FAKE_PI_LOG as string, `${kind} ${JSON.stringify(value)}\n`);

/** The part of the engine a read-only role child and the views of its thread call. */
function standInEngine(testEnd: () => AbortSignal): Engine {
  const threads = new Map<SessionId, Thread>();
  const turns = new Map<TurnId, Promise<TurnResult>>();
  const threadOf = (id: SessionId): Thread => {
    const thread = threads.get(id);
    if (thread === undefined) throw new EngineError("not_found", `no thread ${id}`);
    return thread;
  };
  const engine: Partial<Engine> = {
    harnesses: async () => [{ id: "pi-bare" as HarnessId, label: "stand-in", capabilities: new Set(["structuredOutput" as const]), models: [] }],
    createSession: async ({ model, thinking }) => {
      const id = randomUUID() as SessionId;
      threads.set(id, { model, items: [], requests: [], isRunning: false, stop: new AbortController(), lastTurn: null });
      const [provider, ...modelId] = model.split("/");
      note("rpc", { type: "set_model", provider, modelId: modelId.join("/") });
      if (thinking !== undefined) note("rpc", { type: "set_thinking_level", level: thinking });
      return { id } as Awaited<ReturnType<Engine["createSession"]>>;
    },
    send: async (id, { message }) => {
      const thread = threadOf(id);
      const prompt = message.map((part) => (part.type === "text" ? part.text : "")).join("");
      const record = await toolServer.readThreadRecord(id);
      if (record === null) throw new Error(`the thread ${id} was sent a turn without its record`);
      const values: Values = { ...process.env, ...record.values };
      refuseUnplayed(record.role, values);

      const turn = randomUUID() as TurnId;
      const startedAt = new Date().toISOString();
      thread.items.push({ id: randomUUID(), turn, at: startedAt, type: "user", content: [{ type: "text", text: prompt }] });
      thread.stop = new AbortController();
      thread.isRunning = true;
      const stop = AbortSignal.any([thread.stop.signal, testEnd()]);
      const answered = play(id, record, prompt, values, stop).then((answer) => {
        addAnswer(thread, turn, startedAt, answer);
        return answer.result;
      });
      turns.set(turn, answered);
      thread.lastTurn = answered;
      return turn;
    },
    awaitTurn: (turn) => turns.get(turn)!,
    interrupt: async (id) => {
      const thread = threadOf(id);
      thread.stop.abort();
      await thread.lastTurn;
    },
    getSession: async (id) => {
      const { model, isRunning } = threadOf(id);
      return { id, model, status: isRunning ? "running" : "idle" } as Awaited<ReturnType<Engine["getSession"]>>;
    },
    transcript: async (id, options) => ({ items: threadOf(id).items.slice(options?.skip ?? 0), nextCursor: null }),
    modelRequests: async (id, options) => ({ items: threadOf(id).requests.slice(options?.skip ?? 0), nextCursor: null }),
    events: () => ({ [Symbol.asyncIterator]: () => ({ next: async () => ({ done: true as const, value: undefined }) }) }),
    attachHooks: async () => {},
    pendingMessages: async () => [],
    pendingDialogs: async () => [],
    contextUsage: async () => ({ usedTokens: 0, windowTokens: null }),
    resourceUsage: async () => null,
    handoff: async () => ({ status: "failed", reason: "output_missing", message: NO_OUTPUT, usage: null }),
    close: async () => {},
  };
  return engine as Engine;
}

function refuseUnplayed(role: string, values: Values): void {
  if (values.FAKE_PI_EXIT === "1") throw new EngineError("unavailable", "the played agent exits at once");
  const isPlayed = ["reviewer", "orchestrator", "architect", "planner"].includes(role);
  if (!isPlayed) throw new Error(`no ${role} is played in the test process`);
}

/** Puts the turn's one model request into the thread; an interrupted turn made none. */
function addAnswer(thread: Thread, turn: TurnId, startedAt: string, { result, text }: Answer): void {
  thread.isRunning = false;
  if (result.status === "interrupted") return;
  const endedAt = new Date().toISOString();
  if (text !== undefined) thread.items.push({ id: randomUUID(), turn, at: endedAt, type: "assistant", text });
  const isProviderError = result.status === "failed" && result.reason === "error";
  const failure = isProviderError ? { outcome: "failed" as const, error: result.message } : { outcome: "answered" as const };
  thread.requests.push({ turn, model: thread.model, startedAt, endedAt, usage: USAGE, costsUsd: null, callIds: [], ...failure });
}

async function play(thread: SessionId, record: toolServer.ThreadRecord, prompt: string, values: Values, stop: AbortSignal): Promise<Answer> {
  const { role, workspace } = record;
  const limitedCalls = noted<{ role: string }>("rate_limited").filter((call) => call.role === role).length;
  if (limitedCalls < Number(values.FAKE_RATE_LIMIT ?? 0)) {
    note("rate_limited", { sessionId: thread, role });
    return { result: { status: "failed", reason: "error", message: "429 rate_limit_error" } };
  }
  if (role === "architect") return playArchitect(thread, workspace, prompt, values);
  if (role === "planner") return playPlanner(thread, workspace, prompt, values);
  const key = /Review task (\S+)/.exec(prompt)?.[1] ?? "wave";
  note("reviewing", key);
  const gate = values.FAKE_REVIEW_GATE;
  while (gate !== undefined && !existsSync(gate) && !stop.aborted) await Bun.sleep(GATE_POLL_MS);
  if (stop.aborted) return { result: { status: "interrupted" } };

  if (values.FAKE_REVIEW_WRITE !== undefined) writeFileSync(resolve(workspace, values.FAKE_REVIEW_WRITE), "edited by the reviewer\n");
  // Read before this review is noted: the note counts it.
  const verdict = role === "reviewer" ? playedVerdict(key, values) : "approve";
  const diff = values.FACTORY_REVIEW_DIFF === undefined ? null : readFileSync(values.FACTORY_REVIEW_DIFF, "utf8");
  note("reviewed", { key, prompt, role, diff, base: values[AGENT_VALUE.base] });
  if (role === "orchestrator" && prompt.includes(RULE_ON_FINDINGS.name)) return playRuling(thread, workspace, prompt, values);
  if (role === "orchestrator") return handOverAsOrchestrator(thread, workspace, prompt, values);
  const report = values[`FAKE_REPORT_${key}`];
  const earlier = playedSettlements(prompt, verdict !== "keep");
  await callHandOverTool("submit_verdict", thread, workspace, { findings: VERDICT_FINDINGS[verdict]!, earlier, ...(report === undefined ? {} : { report }) });
  return { result: { status: "completed", usage: USAGE }, text: "done" };
}

/** The orchestrator's turn on disputed findings; see the header. */
async function playRuling(thread: SessionId, workspace: string, prompt: string, values: Values): Promise<Answer> {
  const ids = [...prompt.matchAll(/\(finding (\S+)\): /g)].map((match) => match[1]!);
  const rulings = ids.map((finding) => ({ finding, must_fix: values.FAKE_RULING === "uphold", reason: `${values.FAKE_RULING}: RULING-REASON` }));
  if (values.FAKE_RULING !== undefined) await callHandOverTool(RULE_ON_FINDINGS.name, thread, workspace, { rulings });
  return { result: { status: "completed", usage: USAGE }, text: "done" };
}

/** The architect's turn: its contracts written, then the turn's handoff; see the header. */
async function playArchitect(thread: SessionId, workspace: string, prompt: string, values: Values): Promise<Answer> {
  note("architecting", { prompt });
  const { contracts = [], changes, done = [] } = JSON.parse(values.FAKE_ARCHITECT ?? "{}") as { contracts?: { name: string; op: unknown }[]; changes?: Json[]; done?: Json };
  for (const { name, op } of contracts) await writePlanContract(values[AGENT_VALUE.architectPlan]!, name, op);
  if (changes !== undefined) await applyGraphAs(thread, changes);
  for (const call of [done].flat()) {
    const answer = await callHandOverTool("architect_done", thread, workspace, { commit: PLAYED_COMMIT, ...(call as Record<string, Json>) });
    if (answer.isError) note("architect_refused", answer.text);
  }
  return { result: { status: "completed", usage: USAGE }, text: "done" };
}

/** `graph.apply` as the agent of `thread`: its values are read from the thread's record. */
async function applyGraphAs(thread: SessionId, changes: Json[]): Promise<void> {
  const assignment = process.env[ASSIGNMENT_ENV];
  process.env[ASSIGNMENT_ENV] = toolServer.threadRecordPath(thread);
  try {
    const { revision } = (await callAction("graph.get", {}, {})) as { revision: string };
    await callAction("graph.apply", { revision, changes }, {});
  } finally {
    if (assignment === undefined) delete process.env[ASSIGNMENT_ENV];
    else process.env[ASSIGNMENT_ENV] = assignment;
  }
}

/** The planner's turn: its changes of the graph in the first one, then its hand-over; see the header. */
async function playPlanner(thread: SessionId, workspace: string, prompt: string, values: Values): Promise<Answer> {
  const isFirstTurn = noted<{ thread: SessionId }>("planning").every((turn) => turn.thread !== thread);
  note("planning", { thread, prompt });
  const { changes = [], done } = JSON.parse(values.FAKE_PLANNER ?? "{}") as { changes?: Json[]; done?: Json };
  if (isFirstTurn && changes.length > 0) await applyGraphAs(thread, changes);
  if (done !== undefined) await callHandOverTool("planner_done", thread, workspace, done);
  return { result: { status: "completed", usage: USAGE }, text: "done" };
}

/** Calls the hand-over tool `name` as the agent of `thread` does. */
export async function callHandOverTool(name: string, thread: SessionId, workspace: string, params: Json) {
  const tool = HAND_OVER_TOOLS.find((each) => each.name === name)!;
  return await tool.execute(params as Record<string, unknown>, { cwd: workspace, sessionId: thread, signal: new AbortController().signal });
}

/** The next verdict in `$FAKE_VERDICT_<key>`, the last one repeating. */
function playedVerdict(key: string, values: Values): string {
  const verdicts = (values[`FAKE_VERDICT_${key}`] ?? "approve").split(" ");
  const reviewedCount = noted<{ key: string }>("reviewed").filter((call) => call.key === key).length;
  const verdict = verdicts[Math.min(reviewedCount, verdicts.length - 1)]!;
  if (!(verdict in VERDICT_FINDINGS)) throw new Error(`an agent in the test process does not play the verdict ${verdict}`);
  return verdict;
}

/** Commits to `repo` that every tier is the model of the engine `isolated` gives, beside its other settings `extra`. */
export function useFakePiModels(repo: string, extra: StoredSettings = {}): void {
  const modelsPath = join(dirname(settings.agentConfigPath()), "models.yaml");
  // Only one of the two fixtures writes the file.
  const models = existsSync(modelsPath) ? (Bun.YAML.parse(readFileSync(modelsPath, "utf8")) as string[]) : Object.values(settings.loadDefaults().models);
  writeFileSync(modelsPath, Bun.YAML.stringify([...models, FAKE_PI_MODEL_ID]));
  commitSettings(repo, { models: Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID])), ...extra });
}

/** How the orchestrator ends its turn: by its tool. */
async function handOverAsOrchestrator(thread: SessionId, workspace: string, prompt: string, values: Values): Promise<Answer> {
  const text = values.FAKE_ORCHESTRATOR_REPLY;
  const contract = prompt.includes(`end the turn with ${WAVE_CHANGELOG.name}`) ? WAVE_CHANGELOG : ORCHESTRATION_DONE;
  const params = orchestratorParams(contract.name, values.FAKE_ORCHESTRATION);
  if (params !== undefined) await callHandOverTool(contract.name, thread, workspace, params);
  return { result: { status: "completed", usage: USAGE }, text };
}

/** What the knob `orchestration` has this turn hand over by the contract `name`; undefined for nothing. */
function orchestratorParams(name: string, orchestration: string | undefined): Json | undefined {
  const isChangelog = name === WAVE_CHANGELOG.name;
  if (orchestration === undefined) return isChangelog ? { entry: "", commit: PLAYED_COMMIT } : undefined;
  const played = /^[[{]/.test(orchestration) ? (JSON.parse(orchestration) as Json) : { summary: orchestration };
  const turnIndex = noted<{ role: string }>("reviewed").filter(({ role }) => role === "orchestrator").length - 1;
  const given = (Array.isArray(played) ? played[Math.min(turnIndex, played.length - 1)] : played) as Record<string, Json> | null;
  if (given === null) return undefined;
  if (isChangelog) return { entry: given.entry ?? "", commit: given.commit ?? PLAYED_COMMIT };
  return closingParams(given);
}

/** `orchestration_done`'s params: `given`, its plain strings as internal entries, with a decision and an incomplete plan by default. */
function closingParams(given: Record<string, Json>): Json {
  const entry = (value: Json) => (typeof value === "string" ? { text: value, audience: "internal" } : value);
  const lists = Object.fromEntries(CLOSING_LISTS.map((name) => [name, ((given[name] ?? []) as Json[]).map(entry)]));
  return { plan_complete: false, decisions: [{ key: "played", decision: "played", reason: "played" }], ...given, ...lists };
}
